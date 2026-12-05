// Value accumulator: A[j] = sum over the blocks that are read of weight * value[j].
//
// One command per block, taken from the budget gate:
//   read block     sums[j] = sum over its tokens of term * value[j]   (values streamed in)
//                  A[j]    = (A[j] >>> raise) + ((sums[j] * entry) >>> shift)
//   skipped block  A[j]    = A[j] >>> raise                           (no values are read)
// cmd_first starts a new query (the old A is discarded).
//
// Values arrive token by token, 8 elements per beat, 8 beats per token (head size 64).
// The token's weight is read from the block mass unit through term_idx / term.
// Eight multipliers serve both steps. cmd_ready high means A is up to date.
module value_acc #(
    parameter AW = 37                              // accumulator width
) (
    input  wire                 clk,
    input  wire                 rst_n,             // synchronous, active low

    input  wire                 cmd_valid,
    output wire                 cmd_ready,
    input  wire                 cmd_first,
    input  wire                 cmd_skip,
    input  wire [4:0]           cmd_count,         // tokens in the block, 1..16
    input  wire [5:0]           cmd_raise,
    input  wire [12:0]          cmd_entry,
    input  wire [6:0]           cmd_shift,

    output wire [3:0]           term_idx,
    input  wire [12:0]          term,

    input  wire                 v_valid,
    output wire                 v_ready,
    input  wire [63:0]          v_data,            // element 0 in bits [7:0]

    input  wire [5:0]           rd_idx,
    output wire signed [AW-1:0] rd_a
);
    localparam [1:0] IDLE = 2'd0, ACC = 2'd1, MERGE = 2'd2, DRAIN = 2'd3;
    localparam SUMW = 25, PW = SUMW + 14;

    reg [1:0]  state;
    reg        first, skip;
    reg [4:0]  count;
    reg [5:0]  raise;
    reg [12:0] entry;
    reg [6:0]  shift;
    reg [4:0]  token;
    reg [2:0]  row;

    reg signed [SUMW-1:0] sums [0:63];
    reg signed [AW-1:0]   acc  [0:63];

    // second pipeline stage
    reg                  p_acc, p_merge, p_first_token;
    reg [2:0]            p_row;
    reg signed [PW-1:0]  prod [0:7];

    assign cmd_ready = rst_n && state == IDLE && !p_merge;
    assign v_ready   = rst_n && state == ACC;
    assign term_idx  = token[3:0];
    assign rd_a      = acc[rd_idx];

    wire beat       = v_valid && v_ready;
    wire block_done = beat && row == 3'd7 && token == count - 5'd1;

    always @(posedge clk) begin
        if (!rst_n) begin
            state   <= IDLE;
            p_acc   <= 1'b0;
            p_merge <= 1'b0;
        end else begin
            p_acc   <= beat;
            p_merge <= state == MERGE;
            case (state)
                IDLE: if (cmd_valid && cmd_ready) begin
                    if (!cmd_skip)
                        state <= ACC;
                    else if (cmd_first || cmd_raise != 6'd0)
                        state <= MERGE;
                end
                ACC:     if (block_done) state <= DRAIN;
                DRAIN:   state <= MERGE;                    // last sum is being written
                default: if (row == 3'd7) state <= IDLE;    // MERGE
            endcase
        end
    end

    always @(posedge clk) begin
        if (state == IDLE) begin
            if (cmd_valid && cmd_ready) begin
                first <= cmd_first;
                skip  <= cmd_skip;
                count <= cmd_count;
                raise <= cmd_raise;
                entry <= cmd_entry;
                shift <= cmd_shift;
            end
            token <= 5'd0;
            row   <= 3'd0;
        end else if (beat) begin
            row <= row + 3'd1;
            if (row == 3'd7)
                token <= token + 5'd1;
        end else if (state == MERGE) begin
            row <= row + 3'd1;
        end else if (state == DRAIN) begin
            row <= 3'd0;
        end
        p_row         <= row;
        p_first_token <= token == 5'd0;
    end

    genvar l;
    generate
        for (l = 0; l < 8; l = l + 1) begin : lane
            localparam [2:0] L = l;
            wire signed [7:0]      v = v_data[8*l +: 8];
            wire signed [SUMW-1:0] mul_a = (state == ACC) ? $signed({{(SUMW-13){1'b0}}, term})
                                                          : sums[{row, L}];
            wire signed [13:0]     mul_b = (state == ACC) ? $signed({{6{v[7]}}, v})
                                                          : $signed({1'b0, entry});
            // aligned contribution of this block; it always fits in AW bits
            /* verilator lint_off UNUSEDSIGNAL */
            wire signed [PW-1:0]   aligned = prod[l] >>> shift;
            /* verilator lint_on UNUSEDSIGNAL */
            // shift in its own wire: inside a ?: with an unsigned arm, >>> would stop being signed
            wire signed [AW-1:0]   lowered = acc[{p_row, L}] >>> raise;
            wire signed [AW-1:0]   kept = first ? {AW{1'b0}} : lowered;
            wire signed [AW-1:0]   add  = skip ? {AW{1'b0}} : aligned[AW-1:0];

            always @(posedge clk) begin
                if (beat || state == MERGE)
                    prod[l] <= mul_a * mul_b;
                if (p_acc)
                    sums[{p_row, L}] <= (p_first_token ? {SUMW{1'b0}} : sums[{p_row, L}])
                                        + prod[l][SUMW-1:0];
                if (p_merge)
                    acc[{p_row, L}] <= kept + add;
            end
        end
    endgenerate
endmodule
