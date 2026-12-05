// Reference for the exponent unit, used only by the formal proofs.
// Written from the definition: round the score difference down / up to a table step
// (1/64 of an octave), then split it into a table entry and a right shift.
module exp_ref (
    input  wire signed [32:0] d,              // score difference, <= 0
    output wire [12:0]        lo_entry,
    output wire [5:0]         lo_shift,
    output wire [12:0]        up_entry,
    output wire [5:0]         up_shift,
    output wire [12:0]        lo_term,        // floor(lo_entry / 2**lo_shift)
    output wire [12:0]        up_term         // ceil (up_entry / 2**up_shift)
);
    wire signed [32:0] x_lo = d >>> 10;                       // floor(d / 1024)
    wire signed [32:0] x_up = (d + 33'sd1023) >>> 10;         // ceil (d / 1024)
    wire signed [32:0] n_lo = 33'sd0 - (x_lo >>> 6);
    wire signed [32:0] n_up = 33'sd0 - (x_up >>> 6);
    assign lo_shift = (n_lo > 33'sd63) ? 6'd63 : n_lo[5:0];
    assign up_shift = (n_up > 33'sd63) ? 6'd63 : n_up[5:0];

    // formal/check_table.py proves with exact integers that the ROM holds
    // floor(2**(f/64) * 4096) and that the ceiling is one more except at f = 0
    wire [12:0] rom_up;
    exp_rom u_lo (.f(x_lo[5:0]), .value(lo_entry));
    exp_rom u_up (.f(x_up[5:0]), .value(rom_up));
    assign up_entry = rom_up + ((x_up[5:0] == 6'd0) ? 13'd0 : 13'd1);

    assign lo_term = lo_entry >> lo_shift;
    wire [76:0] raised = {64'd0, up_entry} + ((77'd1 << up_shift) - 77'd1);
    wire [76:0] down   = raised >> up_shift;
    assign up_term = down[12:0];
endmodule
