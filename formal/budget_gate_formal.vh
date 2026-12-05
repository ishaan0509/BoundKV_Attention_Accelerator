    // ---- formal properties of the budget gate (see formal/PROOF.md) ----
    reg f_past = 1'b0;
    always @(posedge clk) f_past <= 1'b1;
    initial assume (!rst_n);

    wire f_take = rst_n && state == IDLE && in_valid;

    // what came in with the current block, and the registers just before it
    reg                 f_have;                   // a query has been started since reset
    reg                 f_first, f_forced;
    reg signed [SW-1:0] f_max;
    reg [LW-1:0]        f_lo, f_up;
    reg [15:0]          f_eps;
    reg signed [EW-1:0] p_e;
    reg [MW-1:0]        p_s, p_z, p_w;
    reg [8:0]           p_blocks, p_skipped;
    always @(posedge clk) begin
        if (!rst_n)
            f_have <= 1'b0;
        else if (f_take && in_first)
            f_have <= 1'b1;
        if (f_take) begin
            f_first <= in_first;  f_forced <= in_forced;
            f_max   <= in_max;    f_lo     <= in_lo;      f_up <= in_up;
            if (in_first) f_eps <= eps_q;
            p_e <= out_e;  p_s <= out_s;  p_z <= out_z;  p_w <= out_w;
            p_blocks <= out_blocks;  p_skipped <= out_skipped;
        end
    end

    // ---- the proof is done in four stages, to keep each solver question small ----
    // A stage ASSERTS its own group, ASSUMES the groups of earlier stages (already
    // proved by their own task) and leaves later groups out.  The order is
    //   core -> range -> contrib -> guarantee        (no circular assumptions)
    // `K core   `R range   `C contrib   `G guarantee
`ifdef STAGE_CORE
  `define PK(x) assert (x)
  `define PR(x)
  `define PC(x)
  `define PG(x)
`elsif STAGE_RANGE
  `define PK(x) assume (x)
  `define PR(x) assert (x)
  `define PC(x)
  `define PG(x)
`elsif STAGE_CONTRIB
  `define PK(x) assume (x)
  `define PR(x) assume (x)
  `define PC(x) assert (x)
  `define PG(x)
`else
  `define PK(x) assume (x)
  `define PR(x) assume (x)
  `define PC(x) assume (x)
  `define PG(x) assert (x)
`endif

    // ---- assumptions about the surroundings ----
    always @* if (f_take) begin
        assume (in_lo <= in_up);
        assume (in_up <= 18'd65536);                       // proved for block_mass
        if (!in_first) assume (f_have && out_blocks < 9'd256);   // at most 4096 tokens
    end

    // ---- the reference E and the raise, from their definitions ----
    wire signed [32:0] f_wide_need = ($signed({f_max[SW-1], f_max}) + 33'sd65535) >>> 16;
    wire signed [EW-1:0] f_need = f_wide_need[EW-1:0];                      // ceil(max / 2**16)
    wire               f_rise = !f_first && f_need > p_e;
    wire signed [EW-1:0] f_E  = (f_first || f_need > p_e) ? f_need : p_e;
    wire signed [32:0] f_gap  = $signed(f_E) - $signed(p_e);
    wire [5:0]         f_rs   = !f_rise ? 6'd0 : (f_gap > 33'sd63 ? 6'd63 : f_gap[5:0]);
    wire [95:0]        f_s_up = ({67'd0, p_s} + ((96'd1 << f_rs) - 96'd1)) >> f_rs;
    wire [MW-1:0]      f_s_r  = f_first ? {MW{1'b0}} : f_s_up[MW-1:0];      // rounded up
    wire [MW-1:0]      f_z_r  = f_first ? {MW{1'b0}} : p_z >> f_rs;         // rounded down
    wire [MW-1:0]      f_w_r  = f_first ? {MW{1'b0}} : p_w >> f_rs;
    wire [8:0]         f_blocks  = f_first ? 9'd0 : p_blocks;
    wire [8:0]         f_skipped = f_first ? 9'd0 : p_skipped;

    wire signed [SW:0] f_d = $signed({f_max[SW-1], f_max}) - $signed({f_E, 16'd0});
    wire [12:0] f_lo_entry, f_up_entry, f_unused_lo, f_unused_up;
    wire [5:0]  f_lo_shift, f_up_shift;
    exp_ref u_f_ref (.d(f_d), .lo_entry(f_lo_entry), .lo_shift(f_lo_shift),
                     .up_entry(f_up_entry), .up_shift(f_up_shift),
                     .lo_term(f_unused_lo), .up_term(f_unused_up));

    // ---- the products, as they come out of the multiplier ----
    reg [PW-1:0] f_p_lo, f_p_up, f_p_eps;
    reg [MW-1:0] f_op_z;
    reg [15:0]   f_op_eps;
    always @(posedge clk) begin
        if (state == MUL_UP)  f_p_lo <= prod;
        if (state == MUL_EPS) begin f_p_up <= prod; f_op_z <= mul_a; f_op_eps <= mul_b; end
        if (state == DECIDE)  f_p_eps <= prod;
    end
    wire [95:0] f_lo_full = {{(96-PW){1'b0}}, f_p_lo} >> ({1'b0, f_lo_shift} + 7'd8);
    wire [95:0] f_up_full = ({{(96-PW){1'b0}}, f_p_up} + ((96'd1 << ({1'b0, f_up_shift} + 7'd8)) - 96'd1))
                            >> ({1'b0, f_up_shift} + 7'd8);
    wire [95:0] f_now_lo = {{(96-PW){1'b0}}, prod} >> sh_lo;
    wire [95:0] f_now_up = ({{(96-PW){1'b0}}, prod} + ((96'd1 << sh_up) - 96'd1)) >> sh_up;
    localparam [95:0] F_ONE = 96'd1048576;       // largest possible block contribution, 2**20

    wire [31:0] f_p_max = {23'd0, p_blocks} << 20;
    // E is always the ceiling of some 32-bit score, so it stays in this range
    wire f_e_ok   = $signed(out_e) >= -17'sd32768 && $signed(out_e) <= 17'sd32768;
    wire f_pe_ok  = $signed(p_e)   >= -17'sd32768 && $signed(p_e)   <= 17'sd32768;
    wire [31:0] f_max_now = {23'd0, out_blocks} << 20;
    wire [MW:0] f_s_sum = {1'b0, f_s_r} + {1'b0, e_up};
    wire [MW:0] f_z_sum = {1'b0, f_z_r} + {1'b0, e_lo};
    wire [MW:0] f_w_sum = {1'b0, f_w_r} + {1'b0, e_lo};

    always @(posedge clk) if (f_past && rst_n) begin
        if (state == IDLE && f_have) begin
            `PK(eps == f_eps);
            `PK(f_e_ok);
            `PK(out_blocks >= 9'd1 && out_blocks <= 9'd256);
            `PK(out_skipped <= out_blocks);
            `PR({3'd0, out_s} <= f_max_now && {3'd0, out_z} <= f_max_now);
            `PR(out_w <= out_z);
        end
        if (state != IDLE) begin
            `PK(f_have);
            `PK(first == f_first && forced == f_forced && largest == f_max);
            `PK(lo == f_lo && up == f_up && eps == f_eps);
            `PK(f_lo <= f_up && f_up <= 18'd65536);
            if (!f_first) begin
                `PK(f_pe_ok);
                `PK(p_blocks >= 9'd1 && p_blocks <= 9'd255);
                `PK(p_skipped <= p_blocks);
                `PR({3'd0, p_s} <= f_p_max && {3'd0, p_z} <= f_p_max);
                `PR(p_w <= p_z);
            end
        end
        if (state == REF) begin
            `PK(out_e == p_e && out_s == p_s && out_z == p_z && out_w == p_w);
            `PK(out_blocks == p_blocks && out_skipped == p_skipped);
        end
        if (state == EXP || state == MUL_LO || state == MUL_UP || state == MUL_EPS ||
            state == DECIDE || state == DONE) begin
            // P1, P2: the reference is the smallest integer covering every score seen
            `PK(out_e == f_E);
            `PK(f_e_ok);
            `PK(out_raise == f_rs);
            `PK(f_d <= 0);                              // the exponent unit's precondition
            `PR(f_w_r <= f_z_r);
        end
        if (state == EXP || state == MUL_LO || state == MUL_UP || state == MUL_EPS || state == DECIDE) begin
            `PK(out_s == f_s_r && out_w == f_w_r);      // P3: S rounded up, W down
            `PK(out_blocks == f_blocks && out_skipped == f_skipped);
        end
        if (state == EXP || state == MUL_LO || state == MUL_UP)
            `PK(out_z == f_z_r);                        // P3: Z rounded down
        if (state == MUL_LO) `PK(e_valid);
        if (state == MUL_LO || state == MUL_UP || state == MUL_EPS || state == DECIDE || state == DONE) begin
            `PK(lo_entry == f_lo_entry && lo_shift == f_lo_shift);
            `PK(up_entry == f_up_entry && up_shift == f_up_shift);
            `PK(lo_shift != 6'd0 || lo_entry <= 13'd4096);
            `PK(up_shift != 6'd0 || up_entry <= 13'd4096);
        end
        // P4: the multiplier is given the right numbers
        if (state == MUL_LO)  `PK(mul_a == {{(MW-LW){1'b0}}, f_lo} && mul_b == {3'd0, f_lo_entry});
        if (state == MUL_UP)  `PK(mul_a == {{(MW-LW){1'b0}}, f_up} && mul_b == {3'd0, f_up_entry});
        if (state == MUL_EPS) `PK(mul_a == out_z && mul_b == f_eps);
        // P5: block contributions are the products rounded down / up, nothing cut off
        if (state == MUL_UP)  `PR(f_now_lo <= F_ONE);
        if (state == MUL_EPS) `PR(f_now_up <= F_ONE);
        if (state == MUL_EPS || state == DECIDE || state == DONE) begin
            `PR(f_lo_full <= F_ONE);
            `PC({{(96-MW){1'b0}}, e_lo} == f_lo_full);
        end
        if (state == DECIDE || state == DONE) begin
            `PR(f_up_full <= F_ONE);
            `PC({{(96-MW){1'b0}}, e_up} == f_up_full);
            `PC(f_op_z == out_z && f_op_eps == f_eps);  // the third product is Z * eps
        end
        // P6: Z grows by the rounded-down contribution
        if (state == MUL_EPS || state == DECIDE || state == DONE)
            `PC({1'b0, out_z} == f_z_sum);
        if (state == DONE) begin
            `PC(prod == f_p_eps);
            `PK(out_first == f_first);
            `PK(out_blocks == f_blocks + 9'd1);
            if (out_skip) begin
                // P7: THE GUARANTEE. A block is skipped only if it is not forced and the
                // skipped mass, including it, stays within eps of the total mass.
                `PG(!f_forced);
                `PG({f_s_sum, 16'd0} <= {1'b0, f_p_eps});
                `PG({1'b0, out_s} == f_s_sum && out_w == f_w_r);
                `PG(out_skipped == f_skipped + 9'd1);
            end else begin
                // P8: otherwise it counts as read; it is skipped whenever the test allows
                `PG(f_forced || {f_s_sum, 16'd0} > {1'b0, f_p_eps});
                `PG(out_s == f_s_r && {1'b0, out_w} == f_w_sum);
                `PG(out_skipped == f_skipped);
            end
            // P9: no register ever overflows
            `PK(out_blocks <= 9'd256 && out_skipped <= out_blocks);
            `PR({3'd0, out_s} <= f_max_now && {3'd0, out_z} <= f_max_now);
            `PR(out_w <= out_z);
        end
    end

    // between blocks the totals carry over untouched
    always @(posedge clk) if (f_past && rst_n && $past(rst_n) && state == IDLE &&
                              ($past(state) == IDLE || $past(state) == DONE)) begin
        `PK($stable(out_e) && $stable(out_s) && $stable(out_z) && $stable(out_w));
        `PK($stable(out_blocks) && $stable(out_skipped));
    end

    // results are held until they are taken
    always @(posedge clk) if (f_past && rst_n && $past(rst_n && out_valid && !out_ready)) begin
        `PK(out_valid);
        `PK($stable(out_skip) && $stable(out_s) && $stable(out_z) && $stable(out_w));
        `PK($stable(out_e) && $stable(out_raise) && $stable(out_entry) && $stable(out_shift));
    end

    // the interesting situations can really happen under the assumptions
    always @(posedge clk) if (f_past && rst_n && state == DONE) begin
        cover (out_skip && out_blocks == 9'd2);
        cover (out_skip && out_raise != 6'd0);             // a skipped block raises E
        cover (!out_skip && !f_forced && out_blocks == 9'd2);
        cover (out_skipped == 9'd2);
    end
