    // ---- formal properties of the exponent unit (see formal/PROOF.md) ----
    reg f_past = 1'b0;
    always @(posedge clk) f_past <= 1'b1;
    initial assume (!rst_n);

    wire [12:0] f_lo_entry, f_up_entry, f_lo_term, f_up_term;
    wire [5:0]  f_lo_shift, f_up_shift;
    exp_ref u_ref (.d(in_d), .lo_entry(f_lo_entry), .lo_shift(f_lo_shift),
                   .up_entry(f_up_entry), .up_shift(f_up_shift),
                   .lo_term(f_lo_term), .up_term(f_up_term));

    always @* if (en && in_valid) assume (in_d <= 0);      // callers must respect this

    always @(posedge clk) if (f_past && $past(rst_n && en && in_valid) && rst_n) begin
        assert (out_valid);
        assert (out_lo_entry == $past(f_lo_entry));
        assert (out_lo_shift == $past(f_lo_shift));
        assert (out_up_entry == $past(f_up_entry));
        assert (out_up_shift == $past(f_up_shift));
        // a weight is never above 1.0, and the lower version never exceeds the upper one
        assert (out_lo_shift != 6'd0 || out_lo_entry <= 13'd4096);
        assert (out_up_shift != 6'd0 || out_up_entry <= 13'd4096);
        assert ($past(f_lo_term) <= $past(f_up_term));
        assert ($past(f_up_term) <= 13'd4096);
    end

    always @(posedge clk) cover (out_valid && out_lo_shift == 6'd63);
    always @(posedge clk) cover (out_valid && out_lo_shift == 6'd5 && out_lo_entry != out_up_entry);
