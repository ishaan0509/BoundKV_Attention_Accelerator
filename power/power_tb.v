`timescale 1ns/1ps
// Runs ONE real query through boundkv_axi (RTL or gate-level netlist) and records every net's
// activity in a VCD file, for the power report.  Uses only the chip's ports.
//
//   +IMG=file.hex     memory image (query 0x0000, keys 0x0400, values 0x8400)
//   +N=  +M=  +PS=  +EPS=  +FIRST=    tokens, score scale, limit*65536, read-oldest-early
//   +VCD=file.vcd     activity file (omit for a plain run)
//   +HALF=30          half clock period in ns (30 = the 60 ns clock the layout was built for)
//   +MAXCYC=n         stop after n cycles even if the query is not finished (size test); 0 = run to the end
module power_tb;
    reg clk = 1'b0;
    integer half;
    initial begin
        if (!$value$plusargs("HALF=%d", half)) half = 30;
        forever #(half) clk = ~clk;
    end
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

    // memory: same behaviour as the gate-level check, bigger (68 KB) for 512-token contexts
    reg [7:0] mem [0:69631];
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

    reg [8*256-1:0] img, vcdname;
    integer ntok, m, ps, eps, first, maxcyc, cyc, i, have_vcd;
    reg [31:0] c_cycles, c_kb, c_vb, c_blocks, c_skip, c_err;
    time t_end;
    initial begin
        if (!$value$plusargs("IMG=%s", img))  begin $display("FAIL: +IMG missing"); $finish; end
        if (!$value$plusargs("N=%d", ntok))   begin $display("FAIL: +N missing"); $finish; end
        if (!$value$plusargs("M=%d", m))      begin $display("FAIL: +M missing"); $finish; end
        if (!$value$plusargs("PS=%d", ps))    begin $display("FAIL: +PS missing"); $finish; end
        if (!$value$plusargs("EPS=%d", eps))  begin $display("FAIL: +EPS missing"); $finish; end
        if (!$value$plusargs("FIRST=%d", first)) first = 0;
        if (!$value$plusargs("MAXCYC=%d", maxcyc)) maxcyc = 0;
        for (i = 0; i < 69632; i = i + 1) mem[i] = 8'd0;
        $readmemh(img, mem);
        have_vcd = $value$plusargs("VCD=%s", vcdname);
        if (have_vcd) begin $dumpfile(vcdname); $dumpvars(0, dut); end

        rst_n = 0; repeat (4) @(negedge clk);
        rst_n = 1;
        write('h010, 1);
        write('h018, ntok);
        write('h01C, eps);
        write('h020, m);
        write('h024, ps);
        write('h028, first);
        write('h02C, 'h0000);
        write('h030, 'h0400);
        write('h034, 'h8400);
        write('h008, 1);
        cyc = 0;
        while (!irq && !(maxcyc != 0 && cyc >= maxcyc) && cyc < 400000) begin @(negedge clk); cyc = cyc + 1; end
        t_end = $time;
        if (have_vcd) $dumpoff;                        // stop recording; the counters below are read after
        if (!irq) begin
            $display("STOPPED after %0d cycles (query not finished) window_ns=%0d half_ns=%0d", cyc, t_end, half);
        end else begin
            read('h014); c_err = got;
            read('h040); c_cycles = got;
            read('h044); c_kb = got;
            read('h048); c_vb = got;
            read('h04C); c_blocks = got;
            read('h050); c_skip = got;
            $display("RESULT tokens=%0d eps=%0d first=%0d cycles=%0d kbeats=%0d vbeats=%0d blocks=%0d skipped=%0d error=%0d window_ns=%0d half_ns=%0d",
                     ntok, eps, first, c_cycles, c_kb, c_vb, c_blocks, c_skip, c_err, t_end, half);
        end
        $finish;
    end
endmodule
