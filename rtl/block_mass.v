// Block mass unit: first pass over one block of up to 16 scores.
//
//   LOAD  take the scores one at a time and remember the largest
//   CALC  for each score, weight = 2**((score - largest) / 2**16), 12 fraction bits;
//         add up one total that never exceeds the true mass and one never below it
//   DONE  hold the result until it is taken
//
// A block ends with in_last, or by itself at the 16th score. While DONE, the
// rounded-down weight of any token can be read through rd_idx for the value
// accumulator; positions beyond the block read as zero.
module block_mass #(
    parameter SW = 32,                        // score width
    parameter LW = 18                         // local total width (16 weights of at most 1.0)
) (
    input  wire                 clk,
    input  wire                 rst_n,        // synchronous, active low

    input  wire                 in_valid,
    output wire                 in_ready,
    input  wire                 in_last,
    input  wire signed [SW-1:0] in_score,

    output wire                 out_valid,
    input  wire                 out_ready,
    output wire signed [SW-1:0] out_max,
    output wire [LW-1:0]        out_lo,       // rounded down
    output wire [LW-1:0]        out_up,       // rounded up
    output wire [4:0]           out_count,    // 1..16

    input  wire [3:0]           rd_idx,
    output wire [12:0]          rd_term
);
    localparam [1:0] LOAD = 2'd0, CALC = 2'd1, DONE = 2'd2;

    reg [1:0]           state;
    reg signed [SW-1:0] scores [0:15];
    reg [12:0]          terms  [0:15];
    reg signed [SW-1:0] largest;
    reg [4:0]           count;                // scores in this block
    reg [4:0]           issued;               // sent to the exponent unit
    reg [4:0]           got;                  // results received
    reg [LW-1:0]        sum_lo, sum_up;

    assign in_ready  = rst_n && state == LOAD;
    assign out_valid = state == DONE;
    assign out_max   = largest;
    assign out_lo    = sum_lo;
    assign out_up    = sum_up;
    assign out_count = count;
    assign rd_term   = ({1'b0, rd_idx} < count) ? terms[rd_idx] : 13'd0;

    wire take    = in_valid && in_ready;
    wire closing = in_last || count == 5'd15;

    // second pass: one score per cycle through the exponent unit
    wire                 issue = state == CALC && issued != count;
    wire signed [SW-1:0] sel   = scores[issued[3:0]];
    wire signed [SW:0]   diff  = {sel[SW-1], sel} - {largest[SW-1], largest};   // <= 0

    wire        e_valid;
    wire [12:0] lo_entry, up_entry;
    wire [5:0]  lo_shift, up_shift;

    exp_weight #(.DW(SW + 1)) u_exp (
        .clk(clk), .rst_n(rst_n), .en(1'b1),
        .in_valid(issue), .in_d(diff),
        .out_valid(e_valid),
        .out_lo_entry(lo_entry), .out_lo_shift(lo_shift),
        .out_up_entry(up_entry), .out_up_shift(up_shift)
    );

    wire [12:0] term_lo  = lo_entry >> lo_shift;                  // floor
    wire [12:0] up_floor = up_entry >> up_shift;
    wire        up_lost  = (up_floor << up_shift) != up_entry;    // any bit shifted out
    wire [12:0] term_up  = up_floor + {12'd0, up_lost};           // ceiling

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= LOAD;
            count <= 5'd0;
        end else begin
            case (state)
                LOAD: if (take) begin
                    count <= count + 5'd1;
                    if (closing)
                        state <= CALC;
                end
                CALC: if (e_valid && got == count - 5'd1)
                    state <= DONE;
                default: if (out_ready) begin         // DONE
                    state <= LOAD;
                    count <= 5'd0;
                end
            endcase
        end
    end

    always @(posedge clk) begin
        if (take) begin
            scores[count[3:0]] <= in_score;
            if (count == 5'd0 || in_score > largest)
                largest <= in_score;
        end
        if (state == LOAD) begin
            issued <= 5'd0;
            got    <= 5'd0;
            if (take && closing) begin
                sum_lo <= {LW{1'b0}};
                sum_up <= {LW{1'b0}};
            end
        end else begin
            if (issue)
                issued <= issued + 5'd1;
            if (e_valid) begin
                terms[got[3:0]] <= term_lo;
                got             <= got + 5'd1;
                sum_lo          <= sum_lo + {{(LW-13){1'b0}}, term_lo};
                sum_up          <= sum_up + {{(LW-13){1'b0}}, term_up};
            end
        end
    end
`ifdef FORMAL_MASS
`include "block_mass_formal.vh"
`endif
endmodule
