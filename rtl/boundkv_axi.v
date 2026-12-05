// BoundKV with standard buses around it.
//
//   AXI4-Lite slave   software writes the settings, starts a query, reads status,
//                     counters and the 64 results
//   AXI4 read master  the accelerator fetches the query vector, the key blocks and the
//                     value blocks it decides to read from memory
//   irq               high while a query is finished and the interrupt is enabled
//
// Memory layout: keys and values are two arrays of 64-byte rows, one row per token, each
// starting on a 1024-byte boundary. The query is 64 bytes on a 64-byte boundary.
// Every burst therefore stays inside a 4 KB page. One read is outstanding at a time.
//
// Register map (32-bit, byte addresses). "locked": writing while busy returns SLVERR.
//   0x000 ID          r     0x424B5631
//   0x004 VERSION     r     0x00010000
//   0x008 CTRL        w     bit 0: start                                       locked
//   0x00C STATUS      r/w1c bit 0 busy, bit 1 done (write 1 to clear), bit 2 irq
//   0x010 IRQ_EN      r/w   bit 0
//   0x014 ERROR       r     [0] bad token count  [1] score clipped  [2] divide
//                           [3] memory error response  [4] wrong rlast
//   0x018 TOKENS      r/w   1..4096                                            locked
//   0x01C EPS_Q       r/w   limit * 2**16, above 0.5 is clipped                locked
//   0x020 SCALE_M     r/w   [15:0]                                             locked
//   0x024 SCALE_PS    r/w   [5:0]                                              locked
//   0x028 OPTIONS     r/w   bit 0: read the oldest block early                 locked
//   0x02C QUERY_ADDR  r/w   [31:6]                                             locked
//   0x030 KEY_BASE    r/w   [31:10]                                            locked
//   0x034 VALUE_BASE  r/w   [31:10]                                            locked
//   0x040 CYCLES      r     0x044 KEY_BEATS    0x048 VALUE_BEATS
//   0x04C BLOCKS      r     0x050 SKIPPED       (0 until a query has finished)
//   0x100..0x1FC      r     result 0..63, signed, 1/256 of a value step (valid when done)
module boundkv_axi (
    input  wire        clk,
    input  wire        rst_n,                 // synchronous, active low

    input  wire        s_axil_awvalid,
    output wire        s_axil_awready,
    input  wire [11:0] s_axil_awaddr,
    input  wire        s_axil_wvalid,
    output wire        s_axil_wready,
    input  wire [31:0] s_axil_wdata,
    input  wire [3:0]  s_axil_wstrb,
    output reg         s_axil_bvalid,
    input  wire        s_axil_bready,
    output reg  [1:0]  s_axil_bresp,
    input  wire        s_axil_arvalid,
    output wire        s_axil_arready,
    input  wire [11:0] s_axil_araddr,
    output reg         s_axil_rvalid,
    input  wire        s_axil_rready,
    output reg  [31:0] s_axil_rdata,
    output reg  [1:0]  s_axil_rresp,

    output wire        m_axi_arvalid,
    input  wire        m_axi_arready,
    output wire [31:0] m_axi_araddr,
    output wire [7:0]  m_axi_arlen,
    output wire [2:0]  m_axi_arsize,
    output wire [1:0]  m_axi_arburst,
    input  wire        m_axi_rvalid,
    output wire        m_axi_rready,
    input  wire [63:0] m_axi_rdata,
    input  wire [1:0]  m_axi_rresp,
    input  wire        m_axi_rlast,

    output wire        irq
);
    localparam [31:0] ID = 32'h424B5631, VERSION = 32'h00010000;
    localparam [1:0]  OKAY = 2'b00, SLVERR = 2'b10;
    // word addresses (byte address / 4)
    localparam [9:0] A_ID    = 10'h000, A_VER   = 10'h001, A_CTRL  = 10'h002, A_STAT  = 10'h003,
                     A_IRQEN = 10'h004, A_ERR   = 10'h005, A_TOK   = 10'h006, A_EPS   = 10'h007,
                     A_M     = 10'h008, A_PS    = 10'h009, A_OPT   = 10'h00A, A_QADDR = 10'h00B,
                     A_KBASE = 10'h00C, A_VBASE = 10'h00D, A_CYC   = 10'h010, A_KBEAT = 10'h011,
                     A_VBEAT = 10'h012, A_BLK   = 10'h013, A_SKIP  = 10'h014;

    // ---- settings ----
    reg [31:0] r_tokens, r_eps;
    reg [15:0] r_m;
    reg [5:0]  r_ps;
    reg        r_read_first, r_irq_en;
    reg [25:0] r_qaddr;                        // address bits [31:6]
    reg [21:0] r_kbase, r_vbase;               // address bits [31:10]

    // ---- state of the current query ----
    reg        running, done_flag;
    reg        stats_ok;                       // BLOCKS and SKIPPED belong to a finished query
    reg        cmd_pending, qar_pending;       // command / query read still to be issued
    reg        bus_error, last_error;
    reg [7:0]  beats_left;                     // beats still to come after the next one
    reg [5:0]  ridx;
    reg signed [16:0] result [0:63];

    // ---- the accelerator ----
    wire               core_cmd_ready, core_q_ready;
    wire               core_req_valid, core_req_value, core_rsp_ready;
    wire [7:0]         core_req_block;
    wire [4:0]         core_req_tokens;
    wire               core_out_valid, core_done;
    wire signed [16:0] core_out;
    wire [2:0]         core_error;
    wire [31:0]        core_cycles;
    wire [15:0]        core_key_beats, core_value_beats;
    wire [8:0]         core_blocks, core_skipped;
    /* verilator lint_off UNUSEDSIGNAL */
    wire               core_busy, core_out_last;
    /* verilator lint_on UNUSEDSIGNAL */

    wire query_phase = core_q_ready;           // the accelerator is waiting for its query
    wire query_data  = query_phase && !qar_pending;

    // a token count that does not fit is passed on as 0, which the accelerator rejects
    wire [12:0] cmd_tokens = (|r_tokens[31:13]) ? 13'd0 : r_tokens[12:0];
    wire [15:0] cmd_eps    = (|r_eps[31:16])    ? 16'hFFFF : r_eps[15:0];

    boundkv_top u_core (
        .clk(clk), .rst_n(rst_n),
        .cmd_valid(cmd_pending), .cmd_ready(core_cmd_ready), .cmd_tokens(cmd_tokens),
        .cmd_eps_q(cmd_eps), .cmd_scale_m(r_m), .cmd_scale_ps(r_ps), .cmd_read_first(r_read_first),
        .q_valid(query_data && m_axi_rvalid), .q_ready(core_q_ready), .q_data(m_axi_rdata),
        .mem_req_valid(core_req_valid), .mem_req_ready(m_axi_arready),
        .mem_req_value(core_req_value), .mem_req_block(core_req_block),
        .mem_req_tokens(core_req_tokens),
        .mem_rsp_valid(m_axi_rvalid && !query_phase), .mem_rsp_ready(core_rsp_ready),
        .mem_rsp_data(m_axi_rdata),
        .out_valid(core_out_valid), .out_ready(1'b1), .out_last(core_out_last), .out_data(core_out),
        .busy(core_busy), .done(core_done), .error(core_error),
        .stat_cycles(core_cycles), .stat_key_beats(core_key_beats),
        .stat_value_beats(core_value_beats), .stat_blocks(core_blocks), .stat_skipped(core_skipped)
    );

    // ---- AXI read master: the query first, then whatever the accelerator asks for ----
    wire        query_ar = query_phase && qar_pending;
    wire [21:0] base     = core_req_value ? r_vbase : r_kbase;
    wire [21:0] block_kb = base + {14'd0, core_req_block};      // blocks are 1 KB apart

    assign m_axi_arvalid = query_ar || core_req_valid;
    assign m_axi_araddr  = query_ar ? {r_qaddr, 6'd0} : {block_kb, 10'd0};
    assign m_axi_arlen   = query_ar ? 8'd7 : {core_req_tokens, 3'd0} - 8'd1;
    assign m_axi_arsize  = 3'd3;               // 8 bytes
    assign m_axi_arburst = 2'b01;              // incrementing
    assign m_axi_rready  = query_phase ? !qar_pending : core_rsp_ready;

    wire ar_take = m_axi_arvalid && m_axi_arready;
    wire r_take  = m_axi_rvalid && m_axi_rready;

    // ---- AXI4-Lite writes: address and data may arrive in either order ----
    reg        aw_got, w_got;
    reg [9:0]  aw_word;
    reg [31:0] w_data;
    reg [3:0]  w_strb;

    assign s_axil_awready = rst_n && !aw_got && !s_axil_bvalid;
    assign s_axil_wready  = rst_n && !w_got  && !s_axil_bvalid;

    wire do_write = aw_got && w_got && !s_axil_bvalid;
    wire [31:0] w_mask = {{8{w_strb[3]}}, {8{w_strb[2]}}, {8{w_strb[1]}}, {8{w_strb[0]}}};

    wire is_locked = aw_word == A_TOK || aw_word == A_EPS || aw_word == A_M || aw_word == A_PS ||
                     aw_word == A_OPT || aw_word == A_QADDR || aw_word == A_KBASE ||
                     aw_word == A_VBASE;
    wire wants_start = aw_word == A_CTRL && w_strb[0] && w_data[0];
    wire refused = (is_locked && running) || (wants_start && running) ||
                   !(is_locked || aw_word == A_CTRL || aw_word == A_STAT || aw_word == A_IRQEN);
    wire do_start = do_write && wants_start && !running;
    wire set_reg  = do_write && !refused;
    wire clear_done = set_reg && aw_word == A_STAT && w_strb[0] && w_data[1];

    function [31:0] merged(input [31:0] old, input [31:0] data, input [31:0] mask);
        merged = (old & ~mask) | (data & mask);
    endfunction

    /* verilator lint_off UNUSEDSIGNAL */
    wire [31:0] new_m     = merged({16'd0, r_m}, w_data, w_mask);
    wire [31:0] new_ps    = merged({26'd0, r_ps}, w_data, w_mask);
    wire [31:0] new_opt   = merged({31'd0, r_read_first}, w_data, w_mask);
    wire [31:0] new_irqen = merged({31'd0, r_irq_en}, w_data, w_mask);
    wire [31:0] new_qaddr = merged({r_qaddr, 6'd0}, w_data, w_mask);
    wire [31:0] new_kbase = merged({r_kbase, 10'd0}, w_data, w_mask);
    wire [31:0] new_vbase = merged({r_vbase, 10'd0}, w_data, w_mask);
    /* verilator lint_on UNUSEDSIGNAL */

    always @(posedge clk) begin
        if (!rst_n) begin
            aw_got        <= 1'b0;
            w_got         <= 1'b0;
            s_axil_bvalid <= 1'b0;
            s_axil_bresp  <= OKAY;
            r_tokens      <= 32'd0;
            r_eps         <= 32'd0;
            r_m           <= 16'd0;
            r_ps          <= 6'd0;
            r_read_first  <= 1'b0;
            r_irq_en      <= 1'b0;
            r_qaddr       <= 26'd0;
            r_kbase       <= 22'd0;
            r_vbase       <= 22'd0;
        end else begin
            if (s_axil_awvalid && s_axil_awready) begin
                aw_got  <= 1'b1;
                aw_word <= s_axil_awaddr[11:2];
            end
            if (s_axil_wvalid && s_axil_wready) begin
                w_got  <= 1'b1;
                w_data <= s_axil_wdata;
                w_strb <= s_axil_wstrb;
            end
            if (do_write) begin
                aw_got        <= 1'b0;
                w_got         <= 1'b0;
                s_axil_bvalid <= 1'b1;
                s_axil_bresp  <= refused ? SLVERR : OKAY;
            end else if (s_axil_bready) begin
                s_axil_bvalid <= 1'b0;
            end
            if (set_reg) begin
                case (aw_word)
                    A_IRQEN: r_irq_en     <= new_irqen[0];
                    A_TOK:   r_tokens     <= merged(r_tokens, w_data, w_mask);
                    A_EPS:   r_eps        <= merged(r_eps, w_data, w_mask);
                    A_M:     r_m          <= new_m[15:0];
                    A_PS:    r_ps         <= new_ps[5:0];
                    A_OPT:   r_read_first <= new_opt[0];
                    A_QADDR: r_qaddr      <= new_qaddr[31:6];
                    A_KBASE: r_kbase      <= new_kbase[31:10];
                    A_VBASE: r_vbase      <= new_vbase[31:10];
                    default: ;
                endcase
            end
        end
    end

    // ---- running a query ----
    always @(posedge clk) begin
        if (!rst_n) begin
            running     <= 1'b0;
            done_flag   <= 1'b0;
            stats_ok    <= 1'b0;
            cmd_pending <= 1'b0;
            qar_pending <= 1'b0;
            bus_error   <= 1'b0;
            last_error  <= 1'b0;
        end else begin
            if (cmd_pending && core_cmd_ready)
                cmd_pending <= 1'b0;
            if (query_ar && m_axi_arready)
                qar_pending <= 1'b0;
            if (r_take && m_axi_rresp != OKAY)
                bus_error <= 1'b1;
            if (r_take && m_axi_rlast != (beats_left == 8'd0))
                last_error <= 1'b1;
            if (clear_done)
                done_flag <= 1'b0;
            if (core_done && running) begin
                running     <= 1'b0;
                done_flag   <= 1'b1;
                stats_ok    <= !core_error[0];
                qar_pending <= 1'b0;           // stays set if the command was rejected
            end
            if (do_start) begin
                running     <= 1'b1;
                done_flag   <= 1'b0;
                stats_ok    <= 1'b0;
                cmd_pending <= 1'b1;
                qar_pending <= 1'b1;
                bus_error   <= 1'b0;
                last_error  <= 1'b0;
            end
        end

        if (ar_take)
            beats_left <= m_axi_arlen;
        else if (r_take)
            beats_left <= beats_left - 8'd1;

        if (do_start)
            ridx <= 6'd0;
        else if (core_out_valid)
            ridx <= ridx + 6'd1;
        if (core_out_valid)
            result[ridx] <= core_out;
    end

    assign irq = done_flag && r_irq_en;

    // ---- AXI4-Lite reads ----
    assign s_axil_arready = rst_n && !s_axil_rvalid;

    wire [9:0] rd_word = s_axil_araddr[11:2];
    wire       rd_is_result = rd_word[9:6] == 4'h1;             // 0x100..0x1FC
    wire signed [16:0] rd_res = result[rd_word[5:0]];

    reg [31:0] rd_value;
    reg        rd_known;
    always @* begin
        rd_known = 1'b1;
        case (rd_word)
            A_ID:    rd_value = ID;
            A_VER:   rd_value = VERSION;
            A_CTRL:  rd_value = 32'd0;
            A_STAT:  rd_value = {29'd0, irq, done_flag, running};
            A_IRQEN: rd_value = {31'd0, r_irq_en};
            A_ERR:   rd_value = {27'd0, last_error, bus_error, core_error};
            A_TOK:   rd_value = r_tokens;
            A_EPS:   rd_value = r_eps;
            A_M:     rd_value = {16'd0, r_m};
            A_PS:    rd_value = {26'd0, r_ps};
            A_OPT:   rd_value = {31'd0, r_read_first};
            A_QADDR: rd_value = {r_qaddr, 6'd0};
            A_KBASE: rd_value = {r_kbase, 10'd0};
            A_VBASE: rd_value = {r_vbase, 10'd0};
            A_CYC:   rd_value = core_cycles;
            A_KBEAT: rd_value = {16'd0, core_key_beats};
            A_VBEAT: rd_value = {16'd0, core_value_beats};
            A_BLK:   rd_value = stats_ok ? {23'd0, core_blocks} : 32'd0;
            A_SKIP:  rd_value = stats_ok ? {23'd0, core_skipped} : 32'd0;
            default: begin
                rd_value = rd_is_result ? {{15{rd_res[16]}}, rd_res} : 32'd0;
                rd_known = rd_is_result;
            end
        endcase
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            s_axil_rvalid <= 1'b0;
            s_axil_rresp  <= OKAY;
            s_axil_rdata  <= 32'd0;
        end else if (s_axil_arvalid && s_axil_arready) begin
            s_axil_rvalid <= 1'b1;
            s_axil_rdata  <= rd_value;
            s_axil_rresp  <= rd_known ? OKAY : SLVERR;
        end else if (s_axil_rready) begin
            s_axil_rvalid <= 1'b0;
        end
    end

    /* verilator lint_off UNUSEDSIGNAL */
    wire [3:0] unused_low = {s_axil_awaddr[1:0], s_axil_araddr[1:0]};
    /* verilator lint_on UNUSEDSIGNAL */
endmodule
