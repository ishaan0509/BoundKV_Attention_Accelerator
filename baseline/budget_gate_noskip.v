// Budget gate: decides, block by block, whether a block's values must be read.
//
// Blocks of one query arrive newest first. For each, the block mass unit supplies
// the largest score and the block totals rounded down (in_lo) and up (in_up).
//
//   E  running reference: the smallest integer >= every largest score seen.
//      Raising it is a right shift of the totals.
//   S  skipped mass, rounded UP        Z  total seen mass, rounded DOWN
//   W  mass of the blocks that are read (the divisor for the output)
//
// An older block is skipped only if (S + e_up) * 2**16 <= eps_q * (Z + e_lo),
// so at the moment of every skip the true skipped mass is at most eps times the
// true total mass. Later blocks only add to the total, so this stays true to the
// end of the query. (The registers S and Z themselves may drift past that ratio
// when E is raised, because they round in opposite directions; that only makes
// further skips harder.)
//
// A query must not exceed 4096 tokens (256 blocks). One multiplier is shared by
// the two alignments and the comparison; a result follows 6 cycles after a block
// is accepted.
module budget_gate #(
    parameter SW = 32,                          // score width
    parameter LW = 18,                          // block total width
    parameter MW = 29                           // running total width
) (
    input  wire                 clk,
    input  wire                 rst_n,          // synchronous, active low
    input  wire [15:0]          eps_q,          // limit * 2**16, sampled with the first block

    input  wire                 in_valid,
    output wire                 in_ready,
    input  wire                 in_first,       // first block of a query
    input  wire                 in_forced,      // must be read (newest blocks)
    input  wire signed [SW-1:0] in_max,
    input  wire [LW-1:0]        in_lo,
    input  wire [LW-1:0]        in_up,

    output wire                 out_valid,
    input  wire                 out_ready,
    output reg                  out_skip,
    output wire                 out_first,
    output reg  [5:0]           out_raise,      // value accumulator: shift right by this first,
    output wire [12:0]          out_entry,      // then add (block sum * out_entry)
    output wire [6:0]           out_shift,      // shifted right by out_shift
    output reg  signed [SW-16:0] out_e,
    output reg  [MW-1:0]        out_s,
    output reg  [MW-1:0]        out_z,
    output reg  [MW-1:0]        out_w,
    output reg  [8:0]           out_blocks,     // blocks seen in this query
    output reg  [8:0]           out_skipped     // blocks skipped in this query
);
    localparam EW = SW - 15;                    // width of E (signed)
    localparam PW = MW + 16;                    // product width
    localparam [6:0] ALIGN = 7'd8;              // table fraction bits (12) - guard bits (4)

    localparam [2:0] IDLE = 3'd0, REF = 3'd1, EXP = 3'd2, MUL_LO = 3'd3,
                     MUL_UP = 3'd4, MUL_EPS = 3'd5, DECIDE = 3'd6, DONE = 3'd7;

    reg [2:0]           state;
    reg                 first, forced;
    reg signed [SW-1:0] largest;
    reg [LW-1:0]        lo, up;
    reg [15:0]          eps;
    reg [MW-1:0]        e_lo, e_up;
    reg [PW-1:0]        prod;

    assign in_ready  = rst_n && state == IDLE;
    assign out_valid = state == DONE;
    assign out_first = first;

    // ---- reference: ceil(largest / 2**16) and how far E has to rise ----
    wire signed [EW-1:0] need = $signed({largest[SW-1], largest[SW-1:16]})
                              + $signed({{(EW-1){1'b0}}, |largest[15:0]});
    wire                 rise = need > out_e;
    wire signed [EW:0]   gap  = $signed({need[EW-1], need}) - $signed({out_e[EW-1], out_e});
    wire [5:0]           rs   = (|gap[EW:6]) ? 6'd63 : gap[5:0];          // used only if rise
    wire [MW-1:0]        s_floor = out_s >> rs;
    wire                 s_lost  = (s_floor << rs) != out_s;

    // ---- exponent unit: weight of (largest - E) ----
    wire signed [SW:0] diff = $signed({largest[SW-1], largest}) - $signed({out_e, 16'd0});
    wire        e_valid;
    wire [12:0] lo_entry, up_entry;
    wire [5:0]  lo_shift, up_shift;

    exp_weight #(.DW(SW + 1)) u_exp (
        .clk(clk), .rst_n(rst_n), .en(1'b1),
        .in_valid(state == EXP), .in_d(diff),
        .out_valid(e_valid),
        .out_lo_entry(lo_entry), .out_lo_shift(lo_shift),
        .out_up_entry(up_entry), .out_up_shift(up_shift)
    );

    wire [6:0] sh_lo = {1'b0, lo_shift} + ALIGN;
    wire [6:0] sh_up = {1'b0, up_shift} + ALIGN;
    assign out_entry = lo_entry;
    assign out_shift = sh_lo;

    // ---- the shared multiplier ----
    reg [MW-1:0] mul_a;
    reg [15:0]   mul_b;
    always @* begin
        case (state)
            MUL_LO:  begin mul_a = {{(MW-LW){1'b0}}, lo}; mul_b = {3'd0, lo_entry}; end
            MUL_UP:  begin mul_a = {{(MW-LW){1'b0}}, up}; mul_b = {3'd0, up_entry}; end
            default: begin mul_a = out_z;                 mul_b = eps;              end
        endcase
    end

    // alignment of the registered product: floor for the lower bound, ceiling for the upper.
    // The aligned results always fit in MW bits, so the upper bits are not used.
    /* verilator lint_off UNUSEDSIGNAL */
    wire [PW-1:0] p_lo = prod >> sh_lo;
    wire [PW-1:0] p_up = prod >> sh_up;
    /* verilator lint_on UNUSEDSIGNAL */
    wire          p_lost = (p_up << sh_up) != prod;
    wire [MW-1:0] new_lo = p_lo[MW-1:0];
    wire [MW-1:0] new_up = p_up[MW-1:0] + {{(MW-1){1'b0}}, p_lost};

    // ---- the decision ----
    wire [MW:0] s_next = {1'b0, out_s} + {1'b0, e_up};
    wire        fits   = {s_next, 16'd0} <= {1'b0, prod};
    wire        skip   = 1'b0;   // BASELINE: skipping disabled

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
        end else begin
            case (state)
                IDLE:    if (in_valid)  state <= REF;
                REF:                    state <= EXP;
                EXP:                    state <= MUL_LO;
                MUL_LO:  if (e_valid)   state <= MUL_UP;
                MUL_UP:                 state <= MUL_EPS;
                MUL_EPS:                state <= DECIDE;
                DECIDE:                 state <= DONE;
                default: if (out_ready) state <= IDLE;       // DONE
            endcase
        end
    end

    always @(posedge clk) begin
        case (state)
            IDLE: if (in_valid) begin
                first   <= in_first;
                forced  <= in_forced;
                largest <= in_max;
                lo      <= in_lo;
                up      <= in_up;
                if (in_first)
                    eps <= eps_q;
            end
            REF: begin
                if (first) begin
                    out_e       <= need;
                    out_s       <= {MW{1'b0}};
                    out_z       <= {MW{1'b0}};
                    out_w       <= {MW{1'b0}};
                    out_raise   <= 6'd0;
                    out_blocks  <= 9'd0;
                    out_skipped <= 9'd0;
                end else if (rise) begin
                    out_e     <= need;
                    out_s     <= s_floor + {{(MW-1){1'b0}}, s_lost};     // up
                    out_z     <= out_z >> rs;                            // down
                    out_w     <= out_w >> rs;
                    out_raise <= rs;
                end else begin
                    out_raise <= 6'd0;
                end
            end
            MUL_LO: prod <= mul_a * mul_b;
            MUL_UP: begin
                e_lo  <= new_lo;
                out_z <= out_z + new_lo;
                prod  <= mul_a * mul_b;
            end
            MUL_EPS: begin
                e_up <= new_up;
                prod <= mul_a * mul_b;
            end
            DECIDE: begin
                out_skip   <= skip;
                out_blocks <= out_blocks + 9'd1;
                if (skip) begin
                    out_s       <= s_next[MW-1:0];
                    out_skipped <= out_skipped + 9'd1;
                end else begin
                    out_w <= out_w + e_lo;
                end
            end
            default: ;
        endcase
    end
`ifdef FORMAL_GATE
`include "budget_gate_formal.vh"
`endif
endmodule
