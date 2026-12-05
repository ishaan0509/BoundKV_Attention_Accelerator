// BoundKV accelerator: one query of one attention head.
//
//   command  number of cached tokens, limit eps, score scale (m, ps), read_first
//   query    64 int8 elements, 8 beats
//   memory   one request per block for its keys; a second one for its values only
//            if the budget gate says the block has to be read
//   output   64 results, signed, in 1/256 of a value step
//
// Path of a block:  keys -> dot product -> score scaling -> block mass -> budget gate
//                   values -> value accumulator            (only for blocks that are read)
// and after the last block:  value accumulator / read mass -> divider -> output
//
// Blocks of 16 tokens are visited newest first. With cmd_read_first the oldest block
// (block 0) is visited, and read, directly after the blocks that must always be read.
module boundkv_top (
    input  wire               clk,
    input  wire               rst_n,              // synchronous, active low

    input  wire               cmd_valid,
    output wire               cmd_ready,
    input  wire [12:0]        cmd_tokens,         // 1..4096
    input  wire [15:0]        cmd_eps_q,          // limit * 2**16; above 32768 (0.5) is clipped
    input  wire [15:0]        cmd_scale_m,
    input  wire [5:0]         cmd_scale_ps,
    input  wire               cmd_read_first,

    input  wire               q_valid,
    output wire               q_ready,
    input  wire [63:0]        q_data,             // element 0 in bits [7:0]

    output wire               mem_req_valid,
    input  wire               mem_req_ready,
    output wire               mem_req_value,      // 0: keys, 1: values
    output wire [7:0]         mem_req_block,
    output wire [4:0]         mem_req_tokens,     // reply: 8 * tokens beats, token by token

    input  wire               mem_rsp_valid,
    output wire               mem_rsp_ready,
    input  wire [63:0]        mem_rsp_data,

    output wire               out_valid,
    input  wire               out_ready,
    output wire               out_last,
    output wire signed [16:0] out_data,

    output wire               busy,
    output reg                done,               // one cycle, after the query is finished
    output reg  [2:0]         error,              // [0] bad token count  [1] score clipped
                                                  // [2] divide failed
    output reg  [31:0]        stat_cycles,
    output reg  [15:0]        stat_key_beats,
    output reg  [15:0]        stat_value_beats,
    output wire [8:0]         stat_blocks,        // valid after a query without error[0]
    output wire [8:0]         stat_skipped
);
    localparam [15:0] EPS_MAX = 16'd32768;

    localparam [3:0] IDLE  = 4'd0, QUERY = 4'd1, KREQ  = 4'd2,  KEYS  = 4'd3,
                     GATE  = 4'd4, WAITG = 4'd5, CMD   = 4'd6,  VREQ  = 4'd7,
                     VALS  = 4'd8, SETTLE= 4'd9, DIVIN = 4'd10, DIVOUT= 4'd11,
                     BAD   = 4'd12;

    reg [3:0]  state;
    reg [12:0] tokens;
    reg [15:0] eps_q, scale_m;
    reg [5:0]  scale_ps;
    reg        read_first;

    reg [63:0] query [0:7];
    reg [2:0]  qidx;

    reg [7:0]  blk;                               // block being processed
    reg        first_blk;                         // it is the first one of this query
    reg [7:0]  beat;                              // beats of the current reply taken
    reg [4:0]  scored;                            // scores handed to the block mass unit
    reg [5:0]  col;                               // output element

    assign cmd_ready = rst_n && state == IDLE;
    assign busy      = state != IDLE;
    assign q_ready   = state == QUERY;

    wire cmd_take = cmd_valid && cmd_ready;
    wire cmd_bad  = cmd_tokens == 13'd0 || cmd_tokens > 13'd4096;

    // ---- which blocks exist and in which order ----
    /* verilator lint_off UNUSEDSIGNAL */
    wire [12:0] tokens_m1 = tokens - 13'd1;       // below 4096, so the top bit is 0
    /* verilator lint_on UNUSEDSIGNAL */
    wire [7:0]  last_block = tokens_m1[11:4];     // newest block
    wire [4:0]  last_count = {1'b0, tokens_m1[3:0]} + 5'd1;
    wire [8:0]  full       = tokens[12:4];        // complete blocks
    wire [4:0]  blk_tokens = blk == last_block ? last_count : 5'd16;
    wire [7:0]  beats      = {blk_tokens, 3'd0};

    // blocks from (full - 1) upwards hold the newest 16..31 tokens
    wire        newest_zone = {1'b0, blk} + 9'd1 >= full;
    wire        forced      = newest_zone || (read_first && blk == 8'd0);

    wire        reorder  = read_first && full >= 9'd2;
    wire [7:0]  boundary = full[7:0] - 8'd1;      // oldest always-read block (if reorder)
    wire        final_blk = reorder ? ((blk == 8'd0 && boundary == 8'd1) ||
                                       (blk == 8'd1 && boundary != 8'd1))
                                    : blk == 8'd0;
    wire [7:0]  next_blk  = (reorder && blk == boundary) ? 8'd0
                          : (reorder && blk == 8'd0)     ? boundary - 8'd1
                          :                                blk - 8'd1;

    // ---- keys: dot product, score scaling, block mass ----
    wire               dp_in_ready, dp_out_valid, dp_out_ready;
    wire signed [23:0] dp_score;
    wire               key_open  = state == KEYS && beat != beats;
    wire               key_beat  = key_open && mem_rsp_valid && dp_in_ready;

    dot_product #(.LANES(8), .ACC_W(24)) u_dot (
        .clk(clk), .rst_n(rst_n),
        .in_valid(key_open && mem_rsp_valid), .in_ready(dp_in_ready),
        .in_last(beat[2:0] == 3'd7), .in_q(query[beat[2:0]]), .in_k(mem_rsp_data),
        .out_valid(dp_out_valid), .out_ready(dp_out_ready), .out_score(dp_score)
    );

    wire               sc_valid, sc_ready, sc_sat;
    wire signed [31:0] sc_score;

    score_scale u_scale (
        .clk(clk), .rst_n(rst_n), .m(scale_m), .ps(scale_ps),
        .in_valid(dp_out_valid), .in_ready(dp_out_ready), .in_dot(dp_score),
        .out_valid(sc_valid), .out_ready(sc_ready), .out_score(sc_score), .out_sat(sc_sat)
    );

    wire               bm_valid, bm_release;
    wire signed [31:0] bm_max;
    wire [17:0]        bm_lo, bm_up;
    wire [4:0]         bm_count;
    wire [3:0]         term_idx;
    wire [12:0]        term;

    block_mass u_mass (
        .clk(clk), .rst_n(rst_n),
        .in_valid(sc_valid), .in_ready(sc_ready),
        .in_last(scored == blk_tokens - 5'd1), .in_score(sc_score),
        .out_valid(bm_valid), .out_ready(bm_release),
        .out_max(bm_max), .out_lo(bm_lo), .out_up(bm_up), .out_count(bm_count),
        .rd_idx(term_idx), .rd_term(term)
    );

    // ---- the decision ----
    wire        g_in_ready, g_valid, g_skip, g_first, g_take;
    wire [5:0]  g_raise;
    wire [12:0] g_entry;
    wire [6:0]  g_shift;
    wire [28:0] g_w;
    /* verilator lint_off UNUSEDSIGNAL */
    wire signed [16:0] g_e;                       // kept for debugging in waveforms
    wire [28:0]        g_s, g_z;
    /* verilator lint_on UNUSEDSIGNAL */

    budget_gate u_gate (
        .clk(clk), .rst_n(rst_n), .eps_q(eps_q),
        .in_valid(state == GATE), .in_ready(g_in_ready),
        .in_first(first_blk), .in_forced(forced),
        .in_max(bm_max), .in_lo(bm_lo), .in_up(bm_up),
        .out_valid(g_valid), .out_ready(g_take),
        .out_skip(g_skip), .out_first(g_first), .out_raise(g_raise),
        .out_entry(g_entry), .out_shift(g_shift),
        .out_e(g_e), .out_s(g_s), .out_z(g_z), .out_w(g_w),
        .out_blocks(stat_blocks), .out_skipped(stat_skipped)
    );

    // ---- values ----
    wire               va_cmd_ready, va_v_ready;
    wire signed [36:0] va_a;
    wire               val_beat = state == VALS && mem_rsp_valid && va_v_ready;

    value_acc u_acc (
        .clk(clk), .rst_n(rst_n),
        .cmd_valid(state == CMD), .cmd_ready(va_cmd_ready),
        .cmd_first(g_first), .cmd_skip(g_skip), .cmd_count(bm_count),
        .cmd_raise(g_raise), .cmd_entry(g_entry), .cmd_shift(g_shift),
        .term_idx(term_idx), .term(term),
        .v_valid(state == VALS && mem_rsp_valid), .v_ready(va_v_ready), .v_data(mem_rsp_data),
        .rd_idx(col), .rd_a(va_a)
    );

    assign g_take     = state == CMD && va_cmd_ready;
    assign bm_release = state == SETTLE && va_cmd_ready;     // its weights are no longer needed

    // ---- output ----
    wire div_in_ready, div_valid, div_error;

    divider u_div (
        .clk(clk), .rst_n(rst_n),
        .in_valid(state == DIVIN), .in_ready(div_in_ready), .in_a(va_a), .in_w(g_w),
        .out_valid(div_valid), .out_ready(out_valid && out_ready),
        .out_q(out_data), .out_error(div_error)
    );

    assign out_valid = state == DIVOUT && div_valid;
    assign out_last  = col == 6'd63;

    // ---- memory port ----
    assign mem_req_valid  = state == KREQ || state == VREQ;
    assign mem_req_value  = state == VREQ;
    assign mem_req_block  = blk;
    assign mem_req_tokens = blk_tokens;
    assign mem_rsp_ready  = (key_open && dp_in_ready) || (state == VALS && va_v_ready);

    // ---- controller ----
    wire finished = (state == DIVOUT && out_valid && out_ready && out_last) || state == BAD;

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
            done  <= 1'b0;
        end else begin
            done <= finished;
            case (state)
                IDLE:    if (cmd_take) state <= cmd_bad ? BAD : QUERY;
                QUERY:   if (q_valid && qidx == 3'd7) state <= KREQ;
                KREQ:    if (mem_req_ready) state <= KEYS;
                KEYS:    if (bm_valid)      state <= GATE;
                GATE:    if (g_in_ready)    state <= WAITG;
                WAITG:   if (g_valid)       state <= CMD;
                CMD:     if (va_cmd_ready)  state <= g_skip ? SETTLE : VREQ;
                VREQ:    if (mem_req_ready) state <= VALS;
                VALS:    if (val_beat && beat == beats - 8'd1) state <= SETTLE;
                SETTLE:  if (va_cmd_ready)  state <= final_blk ? DIVIN : KREQ;
                DIVIN:   if (div_in_ready)  state <= DIVOUT;
                DIVOUT:  if (out_valid && out_ready) state <= out_last ? IDLE : DIVIN;
                default: state <= IDLE;                          // BAD
            endcase
        end
    end

    always @(posedge clk) begin
        if (cmd_take) begin
            tokens     <= cmd_tokens;
            eps_q      <= cmd_eps_q > EPS_MAX ? EPS_MAX : cmd_eps_q;
            scale_m    <= cmd_scale_m;
            scale_ps   <= cmd_scale_ps;
            read_first <= cmd_read_first;
        end

        if (state == IDLE)
            qidx <= 3'd0;
        else if (q_valid && q_ready) begin
            query[qidx] <= q_data;
            qidx        <= qidx + 3'd1;
        end

        if (state == QUERY) begin
            blk       <= last_block;
            first_blk <= 1'b1;
        end else if (bm_release) begin
            first_blk <= 1'b0;
            if (!final_blk)
                blk <= next_blk;
        end

        if (state == KREQ || state == VREQ)
            beat <= 8'd0;
        else if (key_beat || val_beat)
            beat <= beat + 8'd1;

        if (state == KREQ)
            scored <= 5'd0;
        else if (sc_valid && sc_ready)
            scored <= scored + 5'd1;

        if (state == SETTLE)
            col <= 6'd0;
        else if (out_valid && out_ready)
            col <= col + 6'd1;
    end

    // ---- error flags and counters (cleared by the next command) ----
    always @(posedge clk) begin
        if (!rst_n) begin
            error            <= 3'd0;
            stat_cycles      <= 32'd0;
            stat_key_beats   <= 16'd0;
            stat_value_beats <= 16'd0;
        end else if (cmd_take) begin
            error            <= {2'b00, cmd_bad};
            stat_cycles      <= 32'd0;
            stat_key_beats   <= 16'd0;
            stat_value_beats <= 16'd0;
        end else begin
            if (sc_valid && sc_ready && sc_sat)
                error[1] <= 1'b1;
            if (out_valid && out_ready && div_error)
                error[2] <= 1'b1;
            if (busy)
                stat_cycles <= stat_cycles + 32'd1;
            if (key_beat)
                stat_key_beats <= stat_key_beats + 16'd1;
            if (val_beat)
                stat_value_beats <= stat_value_beats + 16'd1;
        end
    end
endmodule
