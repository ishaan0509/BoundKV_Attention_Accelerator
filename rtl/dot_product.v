// Streaming signed int8 dot product with valid/ready handshake.
// A vector is sent as one or more beats of LANES element pairs; in_last marks
// the final beat. Pipeline: (1) multiply, (2) add the lanes and accumulate.
// ACC_W = 24 cannot overflow for vectors of up to 511 elements.
// The whole pipeline stalls while a finished score is waiting to be taken.
module dot_product #(
    parameter LANES = 8,
    parameter ACC_W = 24
) (
    input  wire                      clk,
    input  wire                      rst_n,      // synchronous, active low

    input  wire                      in_valid,
    output wire                      in_ready,
    input  wire                      in_last,
    input  wire [8*LANES-1:0]        in_q,       // lane 0 in bits [7:0]
    input  wire [8*LANES-1:0]        in_k,

    output reg                       out_valid,
    input  wire                      out_ready,
    output reg  signed [ACC_W-1:0]   out_score
);
    wire advance = !out_valid || out_ready;
    assign in_ready = advance;

    // Stage 1: one multiplier per lane
    reg signed [15:0] prod [0:LANES-1];
    reg               s1_valid;
    reg               s1_last;
    integer           i;

    always @(posedge clk) begin
        if (!rst_n) begin
            s1_valid <= 1'b0;
            s1_last  <= 1'b0;
        end else if (advance) begin
            s1_valid <= in_valid;
            s1_last  <= in_valid && in_last;
        end
    end

    always @(posedge clk) begin
        if (advance && in_valid) begin
            for (i = 0; i < LANES; i = i + 1)
                prod[i] <= $signed(in_q[8*i +: 8]) * $signed(in_k[8*i +: 8]);
        end
    end

    // Stage 2: add the lanes, accumulate over beats
    reg signed [ACC_W-1:0] beat_sum;
    integer                j;

    always @* begin
        beat_sum = {ACC_W{1'b0}};
        for (j = 0; j < LANES; j = j + 1)
            beat_sum = beat_sum + {{(ACC_W-16){prod[j][15]}}, prod[j]};
    end

    reg  signed [ACC_W-1:0] acc;
    wire signed [ACC_W-1:0] total = acc + beat_sum;

    always @(posedge clk) begin
        if (!rst_n) begin
            acc       <= {ACC_W{1'b0}};
            out_valid <= 1'b0;
            out_score <= {ACC_W{1'b0}};
        end else if (advance) begin
            out_valid <= s1_valid && s1_last;
            if (s1_valid) begin
                if (s1_last) begin
                    out_score <= total;
                    acc       <= {ACC_W{1'b0}};
                end else begin
                    acc <= total;
                end
            end
        end
    end
endmodule
