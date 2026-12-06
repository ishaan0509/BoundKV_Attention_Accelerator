`timescale 1ns/1ps
// Gate-level check of boundkv_axi.  Uses only the chip's ports (no peeking inside),
// so the same file runs on the RTL and on the laid-out netlist.
// For each random query it prints cycles, memory beats, skipped blocks and all 64 results.
// Run on RTL and on the netlist, then compare the two text files.
module gls_tb;
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg rst_n = 1'b0;

    reg         awvalid = 0, wvalid = 0, bready = 0, arvalid = 0, rready = 0;
    reg  [11:0] awaddr = 0, araddr = 0;
    reg  [31:0] wdata = 0;
    wire        awready, wready, bvalid, arready, rvalid, irq;
    wire [1:0]  bresp, rresp;
    wire [31:0] rdata;

    wire        m_arvalid, m_rready;
    wire [31:0] m_araddr;
    wire [7:0]  m_arlen;
    wire [2:0]  m_arsize;
    wire [1:0]  m_arburst;
    reg         m_rvalid = 0, m_rlast = 0;
    reg  [63:0] m_rdata = 0;
    reg         mem_busy = 0;
    wire        m_arready = rst_n && !mem_busy;

    boundkv_axi dut (
        .clk(clk), .rst_n(rst_n),
        .s_axil_awvalid(awvalid), .s_axil_awready(awready), .s_axil_awaddr(awaddr),
        .s_axil_wvalid(wvalid), .s_axil_wready(wready), .s_axil_wdata(wdata), .s_axil_wstrb(4'hF),
        .s_axil_bvalid(bvalid), .s_axil_bready(bready), .s_axil_bresp(bresp),
        .s_axil_arvalid(arvalid), .s_axil_arready(arready), .s_axil_araddr(araddr),
        .s_axil_rvalid(rvalid), .s_axil_rready(rready), .s_axil_rdata(rdata), .s_axil_rresp(rresp),
        .m_axi_arvalid(m_arvalid), .m_axi_arready(m_arready), .m_axi_araddr(m_araddr),
        .m_axi_arlen(m_arlen), .m_axi_arsize(m_arsize), .m_axi_arburst(m_arburst),
        .m_axi_rvalid(m_rvalid), .m_axi_rready(m_rready), .m_axi_rdata(m_rdata),
        .m_axi_rresp(2'b00), .m_axi_rlast(m_rlast), .irq(irq)
    );

    // memory: query at 0x1000, keys at 0x2000, values at 0x4000
    reg [7:0] mem [0:32767];
    reg [31:0] addr;
    integer    left;
    function [63:0] word(input [31:0] a);
        integer b;
        for (b = 0; b < 8; b = b + 1) word[8*b +: 8] = mem[a + b];
    endfunction

    always @(posedge clk) begin
        if (!rst_n) begin
            mem_busy <= 0; m_rvalid <= 0; m_rlast <= 0;
        end else if (m_arvalid && m_arready) begin
            mem_busy <= 1; addr <= m_araddr; left <= m_arlen;
        end else if (mem_busy && !m_rvalid) begin
            m_rvalid <= 1; m_rdata <= word(addr); m_rlast <= left == 0;
        end else if (m_rvalid && m_rready) begin
            if (left == 0) begin
                m_rvalid <= 0; m_rlast <= 0; mem_busy <= 0;
            end else begin
                addr <= addr + 8; left <= left - 1;
                m_rdata <= word(addr + 8); m_rlast <= left == 1;
            end
        end
    end

    task write(input [11:0] a, input [31:0] d);
        begin
            @(negedge clk);
            awaddr = a; wdata = d; awvalid = 1; wvalid = 1; bready = 1;
            while (!(awready && wready)) @(negedge clk);
            @(negedge clk);
            awvalid = 0; wvalid = 0;
            while (!bvalid) @(negedge clk);
            @(negedge clk);
            bready = 0;
        end
    endtask

    reg [31:0] got;
    task read(input [11:0] a);
        begin
            @(negedge clk);
            araddr = a; arvalid = 1; rready = 1;
            while (!arready) @(negedge clk);
            @(negedge clk);
            arvalid = 0;
            while (!rvalid) @(negedge clk);
            got = rdata;
            @(negedge clk);
            rready = 0;
        end
    endtask

    // optional waveform of the chip for the first 3 microseconds:  vvp ... +VCD
    initial if ($test$plusargs("VCD")) begin
        $dumpfile("x.vcd");
        $dumpvars(0, dut);
        #3000 $dumpoff;
    end

    // watchdog: a chip that never answers must not hang the simulation
    integer wd;
    initial begin
        if (!$value$plusargs("N=%d", wd)) wd = 4;
        #(wd * 400000);
        $display("FAIL: watchdog timeout (the chip stopped answering)");
        $finish;
    end

    integer seed, nq, q, t, i, ntok, mag, eps, errors, bad_x;
    integer blockmag [0:7];
    initial begin
        if (!$value$plusargs("N=%d", nq)) nq = 4;
        seed = 12345; errors = 0; bad_x = 0;
        for (q = 0; q < nq; q = q + 1) begin
            // ---- random test case ----
            ntok = 16 * (2 + ($random(seed) & 32'h7fffffff) % 5);          // 32 .. 96 tokens
            case (q % 3) 0: eps = 655; 1: eps = 66; default: eps = 3277; endcase  // 1 %, 0.1 %, 5 %
            for (i = 0; i < 32768; i = i + 1) mem[i] = 8'd0;
            for (i = 0; i < 64; i = i + 1)                                  // query: a few small entries
                mem['h1000 + i] = (($random(seed) & 7) == 0) ? ($random(seed) % 3) : 8'd0;
            for (t = 0; t < 8; t = t + 1)
                blockmag[t] = 1 + (($random(seed) & 32'h7fffffff) % 3) * 3;  // key size per block: 1, 4 or 7
            for (t = 0; t < ntok; t = t + 1) begin
                mag = blockmag[t / 16];
                for (i = 0; i < 64; i = i + 1) begin
                    mem['h2000 + 64*t + i] = ($random(seed) % (mag + 1)) - ((t / 16) % 2 ? mag / 2 : 0);
                    mem['h4000 + 64*t + i] = $random(seed);
                end
            end
            // ---- reset, configure, run ----
            rst_n = 0; repeat (4) @(negedge clk);
            rst_n = 1;
            write('h010, 1);
            write('h018, ntok);
            write('h01C, eps);
            write('h020, 32768);
            write('h024, 0);
            write('h02C, 'h1000);
            write('h030, 'h2000);
            write('h034, 'h4000);
            write('h008, 1);
            begin : waitirq
                integer guard; guard = 0;
                while (!irq && guard < 400000) begin @(negedge clk); guard = guard + 1; end
                if (!irq) begin $display("FAIL: timeout in query %0d", q); errors = errors + 1; end
            end
            $write("Q%0d tokens=%0d eps=%0d :", q, ntok, eps);
            read('h014); $write(" status=%0d", got);
            read('h040); $write(" cycles=%0d", got);
            read('h044); $write(" kbeats=%0d", got);
            read('h048); $write(" vbeats=%0d", got);
            read('h050); $write(" skipped=%0d\n", got);
            for (i = 0; i < 64; i = i + 1) begin
                read(12'h100 + 4*i);
                if ((^got) === 1'bx) bad_x = bad_x + 1;
                $write("%0d ", $signed(got));
            end
            $write("\n");
        end
        if (bad_x != 0) $display("WARNING: %0d result words contain X", bad_x);
        $display("DONE %0d queries, errors=%0d, x_words=%0d", nq, errors, bad_x);
        $finish;
    end
endmodule
