// A simulated chip: the Verilog accelerator (compiled by Verilator) with a memory on its
// AXI read port. Software talks to it over a pipe (see sim_bus.py).
//
//   'W' u32 offset, u32 value        -> u8 response           AXI4-Lite write
//   'R' u32 offset                   -> u32 value, u8 response AXI4-Lite read
//   'M' u32 address, u32 n, n bytes  -> u8 0                  fill memory
//   'I' u32 max_cycles               -> u8 irq, u32 cycles    run until the interrupt
//   'L' u32 latency, u32 gap%, u32 seed -> u8 0               memory timing
//   'V'                              -> u32 protocol violations seen on the memory port
//   'Q'                                 quit
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>

#include "Vboundkv_axi.h"
#include "verilated.h"

static Vboundkv_axi *top;

static void die(const char *what) {
    std::fprintf(stderr, "sim_device: %s\n", what);
    std::exit(1);
}

// ---- memory: 4 KB pages, created when written ----
static std::map<uint32_t, std::vector<uint8_t>> pages;
static uint8_t *page(uint32_t addr, bool create) {
    auto it = pages.find(addr >> 12);
    if (it == pages.end()) {
        if (!create) return nullptr;
        it = pages.emplace(addr >> 12, std::vector<uint8_t>(4096, 0)).first;
    }
    return it->second.data();
}

static uint32_t latency = 0, gap = 0, violations = 0, rnd = 1;
static bool chance(uint32_t percent) {
    rnd ^= rnd << 13; rnd ^= rnd >> 17; rnd ^= rnd << 5;
    return rnd % 100 < percent;
}

static uint32_t burst_addr, beats = 0, waiting = 0;
static bool offering = false, held = false;
static uint32_t held_addr, held_len;

// one clock cycle, with the memory answering on the read port
static void tick() {
    bool ready = beats == 0 && !chance(gap);
    top->m_axi_arready = ready;
    if (!offering) offering = beats > 0 && waiting == 0 && !chance(gap);
    if (waiting) --waiting;
    top->m_axi_rvalid = offering;
    top->m_axi_rresp = 0;
    top->m_axi_rlast = offering && beats == 1;
    uint64_t word = 0;
    if (offering) {
        uint8_t *p = page(burst_addr, false);
        if (!p) { ++violations; top->m_axi_rresp = 2; }
        else for (int i = 7; i >= 0; --i) word = word << 8 | p[(burst_addr & 4095) + i];
    }
    top->m_axi_rdata = word;
    top->eval();

    bool ar = top->m_axi_arvalid && ready;
    bool r = offering && top->m_axi_rready;
    if (held && (!top->m_axi_arvalid || top->m_axi_araddr != held_addr || top->m_axi_arlen != held_len))
        ++violations;
    held = top->m_axi_arvalid && !ready;
    held_addr = top->m_axi_araddr; held_len = top->m_axi_arlen;
    uint32_t addr = top->m_axi_araddr, n = top->m_axi_arlen + 1u;

    top->clk = 1; top->eval();
    top->clk = 0; top->eval();

    if (r) { burst_addr += 8; --beats; offering = false; }
    if (ar) {
        if (top->m_axi_arsize != 3 || top->m_axi_arburst != 1 || addr % 8 ||
            addr / 4096 != (addr + 8 * n - 1) / 4096)
            ++violations;
        burst_addr = addr; beats = n; waiting = latency;
    }
}

static void reset() {
    top->clk = 0; top->rst_n = 0;
    top->s_axil_awvalid = top->s_axil_wvalid = top->s_axil_arvalid = 0;
    top->s_axil_bready = top->s_axil_rready = 0;
    beats = waiting = 0; offering = held = false;
    for (int i = 0; i < 3; ++i) tick();
    top->rst_n = 1;
}

static uint8_t lite_write(uint32_t offset, uint32_t value) {
    bool aw = true, w = true;
    for (int i = 0; i < 1000; ++i) {
        top->s_axil_awvalid = aw; top->s_axil_awaddr = offset;
        top->s_axil_wvalid = w;   top->s_axil_wdata = value; top->s_axil_wstrb = 0xF;
        top->s_axil_bready = 1;
        top->eval();
        bool aw_hit = aw && top->s_axil_awready, w_hit = w && top->s_axil_wready;
        bool b_hit = top->s_axil_bvalid;
        uint8_t resp = top->s_axil_bresp;
        tick();
        if (aw_hit) aw = false;
        if (w_hit) w = false;
        if (b_hit) { top->s_axil_bready = 0; return resp; }
    }
    die("write not answered");
    return 0;
}

static uint32_t lite_read(uint32_t offset, uint8_t *resp) {
    bool ar = true;
    for (int i = 0; i < 1000; ++i) {
        top->s_axil_arvalid = ar; top->s_axil_araddr = offset; top->s_axil_rready = 1;
        top->eval();
        bool ar_hit = ar && top->s_axil_arready, r_hit = !ar && top->s_axil_rvalid;
        uint32_t data = top->s_axil_rdata;
        *resp = top->s_axil_rresp;
        tick();
        if (ar_hit) ar = false;
        if (r_hit) { top->s_axil_rready = 0; return data; }
    }
    die("read not answered");
    return 0;
}

static uint32_t get32() {
    uint32_t v;
    if (std::fread(&v, 4, 1, stdin) != 1) die("pipe closed");
    return v;
}
static void put32(uint32_t v) { std::fwrite(&v, 4, 1, stdout); }
static void put8(uint8_t v) { std::fwrite(&v, 1, 1, stdout); }

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    top = new Vboundkv_axi;
    reset();
    for (int c; (c = std::getchar()) != EOF && c != 'Q';) {
        if (c == 'W') {
            uint32_t offset = get32(), value = get32();
            put8(lite_write(offset, value));
        } else if (c == 'R') {
            uint8_t resp = 0;
            uint32_t value = lite_read(get32(), &resp);
            put32(value); put8(resp);
        } else if (c == 'M') {
            uint32_t addr = get32(), n = get32();
            for (uint32_t i = 0; i < n; ++i) {
                int byte = std::getchar();
                if (byte == EOF) die("pipe closed");
                page(addr + i, true)[(addr + i) & 4095] = static_cast<uint8_t>(byte);
            }
            put8(0);
        } else if (c == 'I') {
            uint32_t limit = get32(), n = 0;
            top->eval();
            while (!top->irq && n < limit) { tick(); ++n; }
            put8(top->irq); put32(n);
        } else if (c == 'L') {
            latency = get32(); gap = get32(); rnd = get32() | 1;
            if (gap > 90) die("gap too large");
            put8(0);
        } else if (c == 'V') {
            put32(violations);
        } else {
            die("unknown command");
        }
        std::fflush(stdout);
    }
    top->final();
    delete top;
    return 0;
}
