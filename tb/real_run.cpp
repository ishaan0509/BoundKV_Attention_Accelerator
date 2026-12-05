// Fast C++ driver for boundkv_top, used to run large numbers of real queries.
// Memory always accepts a request and returns data from the next cycle on, without gaps.
//
//   real_run in.bin out.bin
//   in:  repeated { int32 n, m, ps, nsettings; int8 q[64], keys[n][64], values[n][64];
//                   int32 {eps_q, read_first} [nsettings] }
//   out: per run  { int32 cycles, key_beats, value_beats, blocks, skipped, error, nreq,
//                   request[nreq] (value<<16 | block<<8 | tokens), result[64] }
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "Vboundkv_top.h"
#include "verilated.h"

static Vboundkv_top *top;

static void die(const char *what) {
    std::fprintf(stderr, "real_run: %s\n", what);
    std::exit(1);
}

static void tick() {
    top->clk = 1; top->eval();
    top->clk = 0; top->eval();
}

static uint64_t word(const int8_t *p) {          // element 0 in bits [7:0] (little-endian host)
    uint64_t w;
    std::memcpy(&w, p, 8);
    return w;
}

static void run(int n, int m, int ps, const int8_t *q, const int8_t *keys, const int8_t *values,
                int eps_q, int read_first, FILE *out) {
    std::vector<int32_t> requests, results;
    const int8_t *pending = nullptr;
    long left = 0;
    int qsent = 0, cycles = 0, key_beats = 0, value_beats = 0;
    bool taken = false, is_value = false, finished = false;

    for (long step = 0; step < 1000000 && !finished; ++step) {
        top->cmd_valid = !taken;
        top->cmd_tokens = n;
        top->cmd_eps_q = eps_q;
        top->cmd_scale_m = m;
        top->cmd_scale_ps = ps;
        top->cmd_read_first = read_first;
        bool qv = taken && qsent < 8;
        top->q_valid = qv;
        top->q_data = qv ? word(q + 8 * qsent) : 0;
        top->mem_req_ready = 1;
        bool rv = left > 0;
        top->mem_rsp_valid = rv;
        top->mem_rsp_data = rv ? word(pending) : 0;
        top->out_ready = 1;
        top->eval();

        if (taken && top->done) {
            finished = true;
        } else {
            if (taken) ++cycles;
            if (!taken && top->cmd_ready) taken = true;
            if (qv && top->q_ready) ++qsent;
            if (rv && top->mem_rsp_ready) {
                pending += 8;
                --left;
                if (is_value) ++value_beats; else ++key_beats;
            }
            if (top->mem_req_valid) {
                if (left) die("new request before the last reply was finished");
                int value = top->mem_req_value, block = top->mem_req_block, count = top->mem_req_tokens;
                if (count < 1 || count > 16 || 16 * block + count > n) die("request outside the cache");
                requests.push_back(value << 16 | block << 8 | count);
                is_value = value;
                pending = (value ? values : keys) + 16L * block * 64;
                left = 8L * count;
            }
            if (top->out_valid) {
                int32_t raw = static_cast<int32_t>(static_cast<uint32_t>(top->out_data) << 15) >> 15;
                results.push_back(raw);
            }
        }
        tick();
    }
    if (!finished) die("query did not finish");
    if (left || results.size() != 64) die("wrong number of beats or results");
    if (static_cast<int>(top->stat_cycles) != cycles) die("cycle counter disagrees");

    int32_t head[7] = {cycles, key_beats, value_beats, static_cast<int32_t>(top->stat_blocks),
                       static_cast<int32_t>(top->stat_skipped), static_cast<int32_t>(top->error),
                       static_cast<int32_t>(requests.size())};
    std::fwrite(head, 4, 7, out);
    std::fwrite(requests.data(), 4, requests.size(), out);
    std::fwrite(results.data(), 4, results.size(), out);
}

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    if (argc != 3) die("usage: real_run in.bin out.bin");
    FILE *in = std::fopen(argv[1], "rb"), *out = std::fopen(argv[2], "wb");
    if (!in || !out) die("cannot open files");

    top = new Vboundkv_top;
    top->clk = 0; top->rst_n = 0; top->cmd_valid = 0; top->q_valid = 0;
    top->mem_req_ready = 0; top->mem_rsp_valid = 0; top->out_ready = 0;
    top->eval();
    for (int i = 0; i < 3; ++i) tick();
    top->rst_n = 1;

    int32_t head[4];
    std::vector<int8_t> q(64), keys, values;
    std::vector<int32_t> settings;
    while (std::fread(head, 4, 4, in) == 4) {
        int n = head[0], count = head[3];
        keys.resize(64L * n); values.resize(64L * n); settings.resize(2L * count);
        if (std::fread(q.data(), 1, 64, in) != 64 ||
            std::fread(keys.data(), 1, keys.size(), in) != keys.size() ||
            std::fread(values.data(), 1, values.size(), in) != values.size() ||
            std::fread(settings.data(), 4, settings.size(), in) != settings.size())
            die("input file is cut off");
        for (int s = 0; s < count; ++s)
            run(n, head[1], head[2], q.data(), keys.data(), values.data(),
                settings[2 * s], settings[2 * s + 1], out);
    }
    top->final();
    delete top;
    if (std::fclose(out)) die("cannot write results");
    std::fclose(in);
    return 0;
}
