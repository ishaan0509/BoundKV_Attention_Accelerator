// Score scaling: turns an integer dot product into the score L used by the attention
// unit, L = (dot * m) >> ps, rounded towards minus infinity.
// m and ps are constants of the attention head, prepared by software, and must stay
// unchanged while scores are in flight. A result outside 32 bits is clipped and
// flagged in out_sat (it cannot happen for ps >= 8).
// Two pipeline stages: multiply, then shift. The pipeline stalls while a result waits.
module score_scale #(
    parameter DW = 24,                            // dot product width (signed)
    parameter SW = 32                             // score width (signed)
) (
    input  wire                 clk,
    input  wire                 rst_n,            // synchronous, active low
    input  wire [15:0]          m,
    input  wire [5:0]           ps,

    input  wire                 in_valid,
    output wire                 in_ready,
    input  wire signed [DW-1:0] in_dot,

    output reg                  out_valid,
    input  wire                 out_ready,
    output reg  signed [SW-1:0] out_score,
    output reg                  out_sat
);
    localparam PW = DW + 17;                      // signed dot times unsigned 16-bit m

    wire advance = !out_valid || out_ready;
    assign in_ready = rst_n && advance;

    reg                 s1_valid;
    reg signed [PW-1:0] prod;

    wire signed [PW-1:0] a = {{(PW-DW){in_dot[DW-1]}}, in_dot};
    wire signed [PW-1:0] b = $signed({{(PW-16){1'b0}}, m});
    wire signed [PW-1:0] shifted = prod >>> ps;

    // it fits if every bit from the score's sign bit upwards is the same
    wire fits = shifted[PW-1:SW-1] == {(PW-SW+1){shifted[PW-1]}};
    wire signed [SW-1:0] clipped = shifted[PW-1] ? $signed({1'b1, {(SW-1){1'b0}}})
                                                 : $signed({1'b0, {(SW-1){1'b1}}});

    always @(posedge clk) begin
        if (!rst_n) begin
            s1_valid  <= 1'b0;
            out_valid <= 1'b0;
        end else if (advance) begin
            s1_valid  <= in_valid;
            out_valid <= s1_valid;
        end
    end

    always @(posedge clk) begin
        if (advance && in_valid)
            prod <= a * b;
        if (advance && s1_valid) begin
            out_score <= fits ? shifted[SW-1:0] : clipped;
            out_sat   <= !fits;
        end
    end
endmodule
