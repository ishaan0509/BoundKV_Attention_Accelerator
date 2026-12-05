// Exponent unit: 2**(d / 2**16) for a score difference d <= 0.
//
// The result is returned as (entry, right shift), with 2**(d/2**16) * 4096 close to
// entry >> shift, in two versions: one that never exceeds the true value (lo) and
// one that is never below it (up). The table has 64 steps per octave, so the lower
// version rounds d down to a step and the upper version rounds d up to a step.
//
// Shifts saturate at 63. That is safe because every user of a saturated result
// shifts a product narrower than 2**37 by at least 63, which floors it to 0 (or -1)
// and rounds it up to 1, exactly as the unsaturated shift would.
//
// One register stage; en = 0 holds everything.
module exp_weight #(
    parameter DW = 33                          // width of d: difference of two 32-bit scores
) (
    input  wire                 clk,
    input  wire                 rst_n,         // synchronous, active low
    input  wire                 en,

    input  wire                 in_valid,
    input  wire signed [DW-1:0] in_d,          // must be <= 0

    output reg                  out_valid,
    output reg  [12:0]          out_lo_entry,
    output reg  [5:0]           out_lo_shift,
    output reg  [12:0]          out_up_entry,
    output reg  [5:0]           out_up_shift
);
    localparam XW = DW - 10;                   // d counted in table steps (1/64)
    localparam NW = XW - 6;                    // whole octaves

    wire [XW-1:0] x_lo = in_d[DW-1:10];                              // rounded down
    wire [XW-1:0] x_up = x_lo + {{(XW-1){1'b0}}, |in_d[9:0]};        // rounded up

    // d <= 0, so the number of octaves is the negation of the upper bits
    wire [NW-1:0] n_lo = {NW{1'b0}} - x_lo[XW-1:6];
    wire [NW-1:0] n_up = {NW{1'b0}} - x_up[XW-1:6];

    wire [5:0] shift_lo = (|n_lo[NW-1:6]) ? 6'd63 : n_lo[5:0];
    wire [5:0] shift_up = (|n_up[NW-1:6]) ? 6'd63 : n_up[5:0];

    wire [12:0] rom_lo, rom_up;
    exp_rom u_rom_lo (.f(x_lo[5:0]), .value(rom_lo));
    exp_rom u_rom_up (.f(x_up[5:0]), .value(rom_up));

    // ceil(entry) = floor(entry) + 1 everywhere except the exact point f = 0
    wire [12:0] entry_up = rom_up + {12'd0, |x_up[5:0]};

    always @(posedge clk) begin
        if (!rst_n)
            out_valid <= 1'b0;
        else if (en)
            out_valid <= in_valid;
    end

    always @(posedge clk) begin
        if (en && in_valid) begin
            out_lo_entry <= rom_lo;
            out_lo_shift <= shift_lo;
            out_up_entry <= entry_up;
            out_up_shift <= shift_up;
        end
    end
`ifdef FORMAL_EXP
`include "exp_weight_formal.vh"
`endif
endmodule
