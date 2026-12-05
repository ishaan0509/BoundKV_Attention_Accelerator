// Serial signed divider for the output: q = floor(a * 256 / w), rounded towards
// minus infinity, as in the golden model. 16 quotient bits, one per cycle.
// out_error is set (and q is 0) if w = 0 or the quotient would not fit.
module divider #(
    parameter AW = 37,                              // dividend width (signed)
    parameter MW = 29                               // divisor width
) (
    input  wire                 clk,
    input  wire                 rst_n,              // synchronous, active low

    input  wire                 in_valid,
    output wire                 in_ready,
    input  wire signed [AW-1:0] in_a,
    input  wire [MW-1:0]        in_w,

    output wire                 out_valid,
    input  wire                 out_ready,
    output wire signed [16:0]   out_q,
    output reg                  out_error
);
    localparam NW = AW + 8;                         // dividend after multiplying by 256
    localparam [1:0] IDLE = 2'd0, RUN = 2'd1, DONE = 2'd2;

    reg [1:0]    state;
    reg          negative;
    reg [MW-1:0] w, rem;
    reg [15:0]   low;                               // dividend bits still to bring down
    reg [15:0]   quo;
    reg [3:0]    step;

    assign in_ready  = rst_n && state == IDLE;
    assign out_valid = state == DONE;

    wire [NW-1:0] scaled    = {in_a, 8'd0};
    wire [NW-1:0] magnitude = in_a[AW-1] ? {NW{1'b0}} - scaled : scaled;
    wire [NW-17:0] high     = magnitude[NW-1:16];
    wire          too_big   = high >= {{(NW-16-MW){1'b0}}, in_w};     // also true for w = 0

    wire [MW:0] trial = {rem, low[15]};
    wire        fits  = trial >= {1'b0, w};
    /* verilator lint_off UNUSEDSIGNAL */
    wire [MW:0] diff  = trial - {1'b0, w};          // below w when fits, so the top bit is 0
    /* verilator lint_on UNUSEDSIGNAL */

    wire [16:0] up_mag = {1'b0, quo} + {16'd0, rem != {MW{1'b0}}};
    assign out_q = out_error ? 17'sd0
                 : negative  ? $signed(17'd0 - up_mag)
                 :             $signed({1'b0, quo});

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
        end else begin
            case (state)
                IDLE:    if (in_valid)     state <= too_big ? DONE : RUN;
                RUN:     if (step == 4'd15) state <= DONE;
                default: if (out_ready)    state <= IDLE;
            endcase
        end
    end

    always @(posedge clk) begin
        if (state == IDLE && in_valid) begin
            negative  <= in_a[AW-1];
            w         <= in_w;
            rem       <= high[MW-1:0];
            low       <= magnitude[15:0];
            quo       <= 16'd0;
            step      <= 4'd0;
            out_error <= too_big;
        end else if (state == RUN) begin
            rem  <= fits ? diff[MW-1:0] : trial[MW-1:0];
            quo  <= {quo[14:0], fits};
            low  <= {low[14:0], 1'b0};
            step <= step + 4'd1;
        end
    end
endmodule
