    // ---- formal properties of the block mass unit (see formal/PROOF.md) ----
    reg f_past = 1'b0;
    always @(posedge clk) f_past <= 1'b1;
    initial assume (!rst_n);

    // one token position, chosen freely by the solver: what holds for it holds for all
    (* anyconst *) reg [3:0] f_i;
    reg signed [SW-1:0] f_score;                  // the score that arrived at that position
    reg [3:0]           f_top;                    // position that holds the largest score
    always @(posedge clk) if (take) begin
        if (count[3:0] == f_i) f_score <= in_score;
        if (count == 5'd0 || in_score > largest) f_top <= count[3:0];
    end

    wire signed [SW:0] f_d  = {f_score[SW-1], f_score} - {largest[SW-1], largest};
    wire signed [SW-1:0] f_cur = scores[got[3:0]];
    wire signed [SW:0] f_dc = {f_cur[SW-1], f_cur} - {largest[SW-1], largest};
    wire [12:0] f_cur_lo, f_cur_up;
    wire [12:0] f_n4, f_n5;
    wire [5:0]  f_n6, f_n7;
    exp_ref u_f_cur (.d(f_dc), .lo_entry(f_n4), .lo_shift(f_n6), .up_entry(f_n5), .up_shift(f_n7),
                     .lo_term(f_cur_lo), .up_term(f_cur_up));

    // The stored term of the chosen position, shown in two steps (a single step is the
    // same fact but very slow for the solver):
    //   A. in the cycle position f_i is added, the term equals the reference applied to
    //      (score at that position - largest)              -> term_lo == f_cur_lo below
    //   B. what is stored, and the difference it was computed from, never change after
    reg [12:0]        f_stored;
    reg signed [SW:0] f_stored_d;
    always @(posedge clk) if (e_valid && got[3:0] == f_i) begin
        f_stored   <= term_lo;
        f_stored_d <= f_dc;
    end

    // the totals, added up again from the reference
    reg [LW-1:0] f_sum_lo, f_sum_up;
    always @(posedge clk) begin
        if (state == LOAD) begin
            f_sum_lo <= {LW{1'b0}};
            f_sum_up <= {LW{1'b0}};
        end else if (e_valid) begin
            f_sum_lo <= f_sum_lo + {{(LW-13){1'b0}}, f_cur_lo};
            f_sum_up <= f_sum_up + {{(LW-13){1'b0}}, f_cur_up};
        end
    end

    wire [31:0] f_got_max   = {27'd0, got}   << 12;     // got   * 1.0
    wire [31:0] f_count_max = {27'd0, count} << 12;     // count * 1.0

    integer f_k;
    always @(posedge clk) if (f_past && rst_n) begin
        assert (state == LOAD || state == CALC || state == DONE);
        assert (count <= 5'd16);
        if (state == LOAD) assert (count <= 5'd15);
        if (state != LOAD) assert (count >= 5'd1);
        if (state != CALC) assert (!e_valid);

        if (count != 5'd0) begin                          // largest really is the largest
            assert ({1'b0, f_top} < count);
            assert (scores[f_top] == largest);
        end
        for (f_k = 0; f_k < 16; f_k = f_k + 1)
            if (f_k < count) assert ($signed(scores[f_k]) <= largest);
        if ({1'b0, f_i} < count) assert (scores[f_i] == f_score);

        if (state == CALC) begin
            assert (got < count);
            assert (issued <= count);
            assert (issued == got + {4'd0, e_valid});
            assert (sum_lo == f_sum_lo && sum_up == f_sum_up);
            assert ({14'd0, sum_lo} <= f_got_max && {14'd0, sum_up} <= f_got_max);
            assert (sum_lo <= sum_up);
            if ({1'b0, f_i} < got)                         // step B
                assert (terms[f_i] == f_stored && f_stored_d == f_d);
            if (e_valid) begin                            // the term being added now
                assert (term_lo == f_cur_lo && term_up == f_cur_up);   // step A
                assert (term_lo <= term_up && term_up <= 13'd4096);
            end
        end

        if (state == DONE) begin                          // what the budget gate receives
            assert (got == count);
            assert (sum_lo == f_sum_lo && sum_up == f_sum_up);
            assert (out_lo <= out_up);
            assert ({14'd0, out_up} <= f_count_max);      // so never above 16 * 1.0 = 65536
            if ({1'b0, f_i} < count) assert (terms[f_i] == f_stored && f_stored_d == f_d);
            if (rd_idx == f_i && {1'b0, f_i} < count) assert (rd_term == f_stored);
        end
    end

    always @(posedge clk) if (f_past && rst_n && $past(rst_n && out_valid && !out_ready)) begin
        assert (out_valid);
        assert ($stable(out_max) && $stable(out_lo) && $stable(out_up) && $stable(out_count));
    end

    // nothing is counted twice or left out: one token per accepted score, one term per position
    always @(posedge clk) if (f_past && rst_n && $past(rst_n)) begin
        if ($past(state) == LOAD)
            assert (count == $past(count) + {4'd0, $past(take)});
        if (state == CALC && $past(state) == LOAD)
            assert (got == 5'd0 && sum_lo == {LW{1'b0}} && sum_up == {LW{1'b0}});
        if (state != LOAD && $past(state) == CALC)
            assert (got == $past(got) + {4'd0, $past(e_valid)} && count == $past(count));
        if (state == DONE && $past(state) == DONE)
            assert ($stable(got) && $stable(count) && $stable(sum_lo) && $stable(sum_up));
    end

    reg f_second = 1'b0;
    always @(posedge clk) if (state == DONE && out_ready) f_second <= 1'b1;
    always @(posedge clk) cover (rst_n && out_valid && out_count == 5'd16 && out_lo != out_up);
    always @(posedge clk) cover (rst_n && out_valid && f_second && out_count == 5'd3);
