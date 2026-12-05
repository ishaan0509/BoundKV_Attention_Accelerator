"""Tests of the bus wrapper. Everything goes through the two AXI interfaces: software
accesses use AXI4-Lite, and a memory model answers the AXI4 read bursts and checks the
protocol. Results, counters and the exact bursts are compared with model/golden.py."""
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge, Timer

from golden import eps_to_q
from test_boundkv_top import expected, make_case

ID, VERSION, CTRL, STATUS, IRQ_EN, ERROR = 0x000, 0x004, 0x008, 0x00C, 0x010, 0x014
TOKENS, EPS_Q, SCALE_M, SCALE_PS, OPTIONS = 0x018, 0x01C, 0x020, 0x024, 0x028
QUERY_ADDR, KEY_BASE, VALUE_BASE = 0x02C, 0x030, 0x034
CYCLES, KEY_BEATS, VALUE_BEATS, BLOCKS, SKIPPED, RESULT = 0x040, 0x044, 0x048, 0x04C, 0x050, 0x100
WRITABLE = {IRQ_EN: 1, TOKENS: 0xFFFFFFFF, EPS_Q: 0xFFFFFFFF, SCALE_M: 0xFFFF, SCALE_PS: 0x3F,
            OPTIONS: 1, QUERY_ADDR: 0xFFFFFFC0, KEY_BASE: 0xFFFFFC00, VALUE_BASE: 0xFFFFFC00}
LOCKED = [a for a in WRITABLE if a != IRQ_EN]
OKAY, SLVERR = 0, 2


class Memory:
    """AXI4 read slave. p: chance of being ready / having data in a cycle."""

    def __init__(self, dut, rng):
        self.dut, self.rng = dut, rng
        self.data = {}
        self.p, self.latency = 1.0, 0
        self.bad_resp_at = self.bad_last_at = None      # beat number to corrupt
        self.clear()

    def clear(self):
        self.bursts, self.pending, self.wait, self.held, self.beat = [], [], 0, None, 0
        self.rvalid = False

    def load(self, addr, values):
        for i, v in enumerate(values):
            self.data[addr + i] = v & 255

    async def serve(self):
        d = self.dut
        while True:
            await FallingEdge(d.clk)
            if not int(d.rst_n.value):
                self.clear()
                d.m_axi_arready.value = 0
                d.m_axi_rvalid.value = 0
                continue
            ready = not self.pending and self.rng.random() < self.p
            d.m_axi_arready.value = int(ready)
            if not self.rvalid:
                self.rvalid = bool(self.pending) and self.wait == 0 and self.rng.random() < self.p
            if self.wait:
                self.wait -= 1
            d.m_axi_rvalid.value = int(self.rvalid)
            if self.rvalid:
                word, last = self.pending[0]
                d.m_axi_rdata.value = word
                d.m_axi_rresp.value = 2 if self.beat == self.bad_resp_at else 0
                d.m_axi_rlast.value = int(last != (self.beat == self.bad_last_at))
            else:                                       # nothing valid: drive noise
                d.m_axi_rdata.value = self.rng.getrandbits(64)
                d.m_axi_rresp.value = self.rng.randrange(4)
                d.m_axi_rlast.value = self.rng.getrandbits(1)
            await Timer(1, "ns")
            if int(d.m_axi_arvalid.value):
                req = (int(d.m_axi_araddr.value), int(d.m_axi_arlen.value) + 1)
                assert self.held is None or self.held == req, "read address changed while waiting"
                if ready:
                    addr, n = req
                    assert int(d.m_axi_arsize.value) == 3 and int(d.m_axi_arburst.value) == 1
                    assert addr % 8 == 0 and addr // 4096 == (addr + 8 * n - 1) // 4096, "crosses 4 KB"
                    assert all(addr + i in self.data for i in range(8 * n)), f"read outside data {req}"
                    self.bursts.append(req)
                    self.pending = [(sum(self.data[addr + 8 * b + i] << (8 * i) for i in range(8)),
                                     b == n - 1) for b in range(n)]
                    self.wait, self.held = self.latency, None
                else:
                    self.held = req
            else:
                assert self.held is None, "read address withdrawn"
            if self.rvalid and int(d.m_axi_rready.value):
                self.pending.pop(0)
                self.rvalid = False
                self.beat += 1


class Cpu:
    """AXI4-Lite master."""

    def __init__(self, dut, rng):
        self.dut, self.rng, self.p = dut, rng, 1.0

    async def write(self, addr, value, strb=0xF):
        d, rng = self.dut, self.rng
        need_a = need_w = True
        delay_a, delay_w = (0, 0) if self.p == 1 else (rng.randrange(4), rng.randrange(4))
        held = None
        for step in range(200):
            await FallingEdge(d.clk)
            a = need_a and step >= delay_a
            w = need_w and step >= delay_w
            d.s_axil_awvalid.value = int(a)
            d.s_axil_awaddr.value = addr if a else rng.randrange(4096)
            d.s_axil_wvalid.value = int(w)
            d.s_axil_wdata.value = value if w else rng.getrandbits(32)
            d.s_axil_wstrb.value = strb if w else rng.randrange(16)
            bready = rng.random() < self.p
            d.s_axil_bready.value = int(bready)
            await Timer(1, "ns")
            if a and int(d.s_axil_awready.value):
                need_a = False
            if w and int(d.s_axil_wready.value):
                need_w = False
            if int(d.s_axil_bvalid.value):
                resp = int(d.s_axil_bresp.value)
                assert not need_a and not need_w, "response before address and data"
                assert held is None or held == resp
                held = resp
                if bready:
                    await RisingEdge(d.clk)
                    await FallingEdge(d.clk)
                    d.s_axil_bready.value = 0
                    await Timer(1, "ns")
                    assert not int(d.s_axil_bvalid.value), "second response"
                    return resp
            else:
                assert held is None, "response withdrawn"
        raise AssertionError(f"write {addr:#x} not answered")

    async def read(self, addr):
        d, rng = self.dut, self.rng
        need = True
        held = None
        for _ in range(200):
            await FallingEdge(d.clk)
            d.s_axil_arvalid.value = int(need)
            d.s_axil_araddr.value = addr if need else rng.randrange(4096)
            rready = rng.random() < self.p
            d.s_axil_rready.value = int(rready)
            await Timer(1, "ns")
            if need and int(d.s_axil_arready.value):
                need = False
                continue
            if int(d.s_axil_rvalid.value):
                now = (int(d.s_axil_rdata.value), int(d.s_axil_rresp.value))
                assert held is None or held == now, "read data changed while waiting"
                held = now
                if rready:
                    await RisingEdge(d.clk)
                    await FallingEdge(d.clk)
                    d.s_axil_rready.value = 0
                    return now
            else:
                assert held is None, "read data withdrawn"
        raise AssertionError(f"read {addr:#x} not answered")

    async def get(self, addr):
        value, resp = await self.read(addr)
        assert resp == OKAY, f"read {addr:#x} returned an error"
        return value

    async def put(self, addr, value):
        assert await self.write(addr, value) == OKAY, f"write {addr:#x} refused"


async def reset(dut):
    await FallingEdge(dut.clk)
    dut.rst_n.value = 0
    for s in ("awvalid", "wvalid", "bready", "arvalid", "rready", "awaddr", "wdata", "wstrb", "araddr"):
        getattr(dut, "s_axil_" + s).value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    await Timer(1, "ns")
    assert not int(dut.s_axil_bvalid.value) and not int(dut.s_axil_rvalid.value)
    assert not int(dut.m_axi_arvalid.value) and not int(dut.irq.value)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1


async def start(dut, seed):
    rng = random.Random(seed)
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    mem, cpu = Memory(dut, random.Random(seed + 100)), Cpu(dut, random.Random(seed + 200))
    dut.m_axi_arready.value = 0
    dut.m_axi_rvalid.value = 0
    await reset(dut)
    cocotb.start_soon(mem.serve())
    return rng, mem, cpu


def place(rng, mem, case):
    """Puts a case into memory at random aligned addresses."""
    q = 0x40 * rng.randrange(1, 1000)
    k = 0x100000 + 0x400 * rng.randrange(1000)
    v = 0x80000000 + 0x400 * rng.randrange(1000)
    mem.data.clear()
    mem.load(q, case["q"])
    mem.load(k, [x for row in case["keys"] for x in row])
    mem.load(v, [x for row in case["values"] for x in row])
    return q, k, v


async def configure(cpu, case, where, tokens=None):
    q, k, v = where
    for addr, value in ((TOKENS, len(case["keys"]) if tokens is None else tokens), (EPS_Q, case["eps_q"]),
                        (SCALE_M, case["m"]), (SCALE_PS, case["ps"]), (OPTIONS, int(case["read_first"])),
                        (QUERY_ADDR, q), (KEY_BASE, k), (VALUE_BASE, v)):
        await cpu.put(addr, value)


async def wait_done(cpu, limit=20000):
    for _ in range(limit):
        status = await cpu.get(STATUS)
        if status & 2:
            assert not status & 1
            return status
        await Timer(200, "ns")
    raise AssertionError("query never finished")


async def check_result(cpu, mem, case, where):
    gold = expected(case)
    q, k, v = where
    bursts = [(q, 8)] + [((v if kind else k) + 1024 * b, 8 * count) for kind, b, count in gold["requests"]]
    assert mem.bursts == bursts, f"bursts {mem.bursts[:6]}\nexpected {bursts[:6]}"
    out = [await cpu.get(RESULT + 4 * i) for i in range(64)]
    out = [x - (1 << 32) if x >> 31 else x for x in out]
    assert out == gold["out"], "results differ"
    assert await cpu.get(ERROR) == (2 if gold["clipped"] else 0)
    assert await cpu.get(BLOCKS) == len(gold["trace"])
    assert await cpu.get(SKIPPED) == len(gold["skipped"])
    assert await cpu.get(KEY_BEATS) == 8 * len(case["keys"])
    assert await cpu.get(VALUE_BEATS) == sum(n for _, n in bursts[1:]) - 8 * len(case["keys"])
    return gold


async def query(cpu, mem, rng, case):
    where = place(rng, mem, case)
    await configure(cpu, case, where)
    mem.bursts, mem.beat = [], 0
    await cpu.put(CTRL, 1)
    await wait_done(cpu)
    return await check_result(cpu, mem, case, where)


# ---------------------------------------------------------------- tests
@cocotb.test()
async def reset_values_and_refused_accesses(dut):
    rng, mem, cpu = await start(dut, 1)
    assert await cpu.get(ID) == 0x424B5631 and await cpu.get(VERSION) == 0x00010000
    for addr in [CTRL, STATUS, ERROR, CYCLES, KEY_BEATS, VALUE_BEATS, BLOCKS, SKIPPED] + list(WRITABLE):
        assert await cpu.get(addr) == 0, f"{addr:#x} not zero after reset"
    for addr in (0x038, 0x03C, 0x054, 0x080, 0x0FC, 0x200, 0xFFC):
        assert (await cpu.read(addr)) == (0, SLVERR), f"{addr:#x}"
    for addr in (ID, VERSION, ERROR, CYCLES, BLOCKS, RESULT, RESULT + 252, 0x038, 0x400):
        assert await cpu.write(addr, 0xFFFFFFFF) == SLVERR, f"{addr:#x}"
    assert await cpu.get(ID) == 0x424B5631
    assert not mem.bursts


@cocotb.test()
async def registers_and_byte_strobes(dut):
    rng, mem, cpu = await start(dut, 2)
    mirror = dict.fromkeys(WRITABLE, 0)
    cpu.p = 0.5
    for _ in range(250):
        addr = rng.choice(list(WRITABLE))
        value, strb = rng.getrandbits(32), rng.randrange(16)
        assert await cpu.write(addr, value, strb) == OKAY
        mask = sum(255 << (8 * i) for i in range(4) if strb >> i & 1)
        mirror[addr] = (mirror[addr] & ~mask | value & mask) & WRITABLE[addr]
        other = rng.choice(list(WRITABLE))
        assert await cpu.get(addr) == mirror[addr], f"{addr:#x}"
        assert await cpu.get(other) == mirror[other], f"{other:#x}"
    assert await cpu.write(CTRL, 1, strb=0xE) == OKAY        # start bit not selected
    assert await cpu.write(CTRL, 0xFFFFFFFE) == OKAY
    assert await cpu.get(STATUS) == 0 and not mem.bursts


@cocotb.test()
async def queries_match_golden(dut):
    rng, mem, cpu = await start(dut, 3)
    skipped = 0
    for i in range(30):
        n = rng.choice([1, 15, 16, 17, 33, rng.randint(1, 90), rng.randint(100, 260)])
        case = make_case(rng, n, kind=1, eps_q=eps_to_q(0.2)) if i % 2 else make_case(rng, n)
        gold = await query(cpu, mem, rng, case)
        skipped += len(gold["skipped"])
    assert skipped > 15, "skipping was hardly exercised"


@cocotb.test()
async def stalls_on_both_buses(dut):
    rng, mem, cpu = await start(dut, 4)
    for _ in range(14):
        mem.p, mem.latency = rng.choice([0.25, 0.6, 0.9]), rng.choice([0, 5, 40])
        cpu.p = rng.choice([0.3, 0.7])
        await query(cpu, mem, rng, make_case(rng, rng.randint(1, 110), kind=rng.choice([0, 1, 2]),
                                             eps_q=eps_to_q(0.05)))


@cocotb.test()
async def settings_locked_while_busy(dut):
    rng, mem, cpu = await start(dut, 5)
    for _ in range(4):
        case = make_case(rng, 200, kind=1, eps_q=eps_to_q(0.05))
        where = place(rng, mem, case)
        await configure(cpu, case, where)
        before = {a: await cpu.get(a) for a in LOCKED}
        mem.bursts, mem.beat, mem.latency = [], 0, 30
        await cpu.put(CTRL, 1)
        assert await cpu.get(STATUS) == 1
        for addr in rng.sample(LOCKED, len(LOCKED)):
            assert await cpu.write(addr, rng.getrandbits(32)) == SLVERR
        assert await cpu.write(CTRL, 1) == SLVERR                 # no restart while busy
        assert {a: await cpu.get(a) for a in LOCKED} == before
        assert await cpu.write(IRQ_EN, 0) == OKAY                 # these two stay open
        assert await cpu.write(STATUS, 2) == OKAY
        assert await cpu.get(STATUS) == 1, "the query must still be running"
        await wait_done(cpu)
        await check_result(cpu, mem, case, where)
        mem.latency = 0


@cocotb.test()
async def done_and_interrupt(dut):
    rng, mem, cpu = await start(dut, 6)
    case = make_case(rng, 50, kind=1)
    await query(cpu, mem, rng, case)
    assert await cpu.get(STATUS) == 2 and not int(dut.irq.value)      # interrupt disabled
    await cpu.put(IRQ_EN, 1)                                          # enabling late still tells
    assert await cpu.get(STATUS) == 6 and int(dut.irq.value)
    await cpu.put(STATUS, 1)                                          # wrong bit: no effect
    assert await cpu.write(STATUS, 2, strb=0xE) == OKAY               # byte not selected
    assert int(dut.irq.value)
    await cpu.put(STATUS, 2)
    assert await cpu.get(STATUS) == 0 and not int(dut.irq.value)
    for _ in range(3):                                                # wait on the wire only
        await cpu.put(CTRL, 1)
        assert not int(dut.irq.value), "start must clear done"
        for _ in range(4000):
            await FallingEdge(dut.clk)
            if int(dut.irq.value):
                break
        assert await cpu.get(STATUS) == 6


@cocotb.test()
async def cycle_counter(dut):
    """CYCLES is the number of clock cycles from accepting the command to the last result."""
    rng, mem, cpu = await start(dut, 7)
    await cpu.put(IRQ_EN, 1)
    for latency in (0, 25):
        case = make_case(rng, 70, kind=1, eps_q=eps_to_q(0.05))
        where = place(rng, mem, case)
        await configure(cpu, case, where)
        mem.latency = latency
        await cpu.put(CTRL, 1)
        waited = 0
        while not int(dut.irq.value):
            await FallingEdge(dut.clk)
            waited += 1
        counted = await cpu.get(CYCLES)
        assert abs(counted - waited) <= 4, (counted, waited)
        assert await cpu.get(CYCLES) == counted, "counter must stop"


@cocotb.test()
async def bad_token_counts(dut):
    rng, mem, cpu = await start(dut, 8)
    case = make_case(rng, 40, kind=1)
    await query(cpu, mem, rng, case)
    for tokens in (0, 4097, 8191, 8192 + 5, 0x80000010):
        where = place(rng, mem, case)
        await configure(cpu, case, where, tokens=tokens)
        mem.bursts = []
        await cpu.put(CTRL, 1)
        await wait_done(cpu)
        assert await cpu.get(ERROR) == 1, tokens
        assert not mem.bursts, "a rejected command must not touch memory"
        assert await cpu.get(BLOCKS) == 0 and await cpu.get(SKIPPED) == 0
        await query(cpu, mem, rng, make_case(rng, rng.randint(1, 60)))


@cocotb.test()
async def large_limit_values(dut):
    """Any EPS_Q above 0.5, also one that does not fit in 16 bits, acts as 0.5."""
    rng, mem, cpu = await start(dut, 9)
    for big in (32769, 65535, 65536, 0x00010001, 0xFFFF0000):
        case = make_case(rng, 150, kind=5, eps_q=32768, read_first=False)
        where = place(rng, mem, case)
        await configure(cpu, case, where)
        await cpu.put(EPS_Q, big)
        mem.bursts = []
        await cpu.put(CTRL, 1)
        await wait_done(cpu)
        gold = await check_result(cpu, mem, case, where)
        assert gold["skipped"], "case cannot tell"


@cocotb.test()
async def memory_errors_are_reported(dut):
    rng, mem, cpu = await start(dut, 10)
    for kind in ("resp", "resp", "last", "last", "resp_query", "last_query"):
        case = make_case(rng, rng.randint(40, 90), kind=1, eps_q=0)
        where = place(rng, mem, case)
        await configure(cpu, case, where)
        mem.bursts, mem.beat = [], 0
        beat = rng.randrange(8) if "query" in kind else rng.randrange(8, 300)
        mem.bad_resp_at = beat if kind.startswith("resp") else None
        mem.bad_last_at = (7 if kind == "last_query" else beat) if kind.startswith("last") else None
        await cpu.put(CTRL, 1)
        await wait_done(cpu)
        assert await cpu.get(ERROR) & 0x18 == (8 if kind.startswith("resp") else 16), kind
        mem.bad_resp_at = mem.bad_last_at = None
        await query(cpu, mem, rng, make_case(rng, 40))            # flags clear on the next start


@cocotb.test()
async def reset_in_the_middle(dut):
    rng, mem, cpu = await start(dut, 11)
    for delay in (1, 3, 9, 40, 140, 400, 900, 1500):
        case = make_case(rng, 90, kind=1, eps_q=eps_to_q(0.05))
        where = place(rng, mem, case)
        await configure(cpu, case, where)
        await cpu.put(IRQ_EN, 1)
        mem.latency = 6
        await cpu.put(CTRL, 1)
        for _ in range(delay):
            await RisingEdge(dut.clk)
        assert await cpu.get(STATUS) & 1, "query ended before the reset"
        await reset(dut)
        mem.latency = 0
        assert await cpu.get(STATUS) == 0 and await cpu.get(TOKENS) == 0
        await query(cpu, mem, rng, make_case(rng, rng.randint(1, 60)))


@cocotb.test()
async def longest_cache(dut):
    rng, mem, cpu = await start(dut, 12)
    await query(cpu, mem, rng, make_case(rng, 4096, kind=1, eps_q=eps_to_q(0.01), read_first=True))
