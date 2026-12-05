"""Self-checking cocotb tests for budget_gate. Whole queries are run block by block
and every register is compared with model/golden.py after every block."""
import math
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge, Timer

from golden import Config, Golden, eps_to_q

ONE = 1 << 16
LOW, HIGH = -(1 << 31), (1 << 31) - 1


def random_scores(rng, n):
    kind = rng.randrange(7)
    base = [rng.gauss(0, 1) for _ in range(n)]
    if kind == 0:
        x = [0.3 * v for v in base]
    elif kind == 1:
        x = [6 * v for v in base]
    elif kind == 2:                                    # one dominant old token
        x = [3 * v for v in base]
        x[min(3, n - 1)] = 25.0
    elif kind == 3:                                    # reference raised again and again
        x = [-(i / 7.0) + 0.5 * v for i, v in enumerate(base)]
    elif kind == 4:
        x = [(i / 7.0) + 0.5 * v for i, v in enumerate(base)]
    elif kind == 5:                                    # rises far beyond the shift limit
        x = [rng.choice([-2000.0, -30.0, 0.0, 700.0, 701.5]) for _ in range(n)]
    else:
        return [rng.choice([LOW, HIGH, 0, rng.randint(LOW, HIGH)]) for _ in range(n)]
    off = rng.uniform(-50, 50)
    return [int(round((v + off) * ONE)) for v in x]


async def reset(dut):
    await FallingEdge(dut.clk)
    dut.rst_n.value = 0
    dut.in_valid.value = 1                             # reset must win over a valid input
    dut.in_first.value = 1
    dut.in_forced.value = 0
    dut.in_max.value = 77
    dut.in_lo.value = 5
    dut.in_up.value = 6
    dut.eps_q.value = 123
    dut.out_ready.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    dut.in_valid.value = 0
    await Timer(1, "ns")
    assert not int(dut.out_valid.value) and int(dut.in_ready.value)


async def start(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    await reset(dut)


def observed(dut):
    return dict(skip=int(dut.out_skip.value), first=int(dut.out_first.value),
                raise_=int(dut.out_raise.value), entry=int(dut.out_entry.value),
                shift=int(dut.out_shift.value), E=dut.out_e.value.to_signed(),
                S=int(dut.out_s.value), Z=int(dut.out_z.value), W=int(dut.out_w.value),
                blocks=int(dut.out_blocks.value), skipped=int(dut.out_skipped.value))


async def one_block(dut, block, rng, eps_q, p_valid, hold):
    first = block["first"]
    while True:
        await FallingEdge(dut.clk)
        valid = rng.random() < p_valid
        dut.in_valid.value = int(valid)
        dut.in_first.value = int(first)
        dut.in_forced.value = int(block["forced"])
        dut.in_max.value = block["mx"]
        dut.in_lo.value = block["lo"]
        dut.in_up.value = block["up"]
        # the limit only counts with the first block; later changes must be ignored
        dut.eps_q.value = eps_q if first else rng.randrange(1 << 16)
        await Timer(1, "ns")
        if valid and int(dut.in_ready.value):
            break
    for waited in range(1, 30):
        await FallingEdge(dut.clk)
        dut.in_valid.value = 0
        dut.in_max.value = rng.randint(LOW, HIGH)
        dut.eps_q.value = rng.randrange(1 << 16)
        await Timer(1, "ns")
        if int(dut.out_valid.value):
            break
    else:
        raise AssertionError("no result")
    assert waited == 7, f"result after {waited} cycles"
    got = observed(dut)
    assert got == block["want"], f"got {got}\nexpected {block['want']}"
    for _ in range(hold):
        await FallingEdge(dut.clk)
        dut.in_valid.value = 1                         # must be refused while holding
        await Timer(1, "ns")
        assert not int(dut.in_ready.value)
        assert int(dut.out_valid.value) and observed(dut) == got, "result changed while held"
    dut.in_valid.value = 0
    dut.out_ready.value = 1
    await FallingEdge(dut.clk)
    dut.out_ready.value = 0
    await Timer(1, "ns")
    assert not int(dut.out_valid.value)
    return got["skip"]


def plan(scores, eps_q, read_first):
    """Per block: the gate's inputs and the register values the golden model expects."""
    gold = Golden(Config(read_first=read_first))
    result = gold.attend(scores, None, eps_q, trace=True)
    newest = len(scores) // 16 - 1
    blocks, previous, skipped = [], None, 0
    for i, step in enumerate(result["trace"]):
        b = step["block"]
        entry, n = gold.weight(step["mx"] - (step["E"] << 16), False)
        skipped += step["skip"]
        want = dict(skip=int(step["skip"]), first=int(i == 0),
                    raise_=0 if i == 0 else min(step["E"] - previous, 63),
                    entry=entry, shift=min(n, 63) + 8, E=step["E"], S=step["S"], Z=step["Z"],
                    W=step["W"], blocks=i + 1, skipped=skipped)
        previous = step["E"]
        blocks.append(dict(index=b, first=i == 0, mx=step["mx"], lo=step["local_lo"],
                           up=step["local_up"], want=want,
                           forced=b >= newest or (read_first and b == 0)))
    return blocks


async def one_query(dut, scores, eps_q, rng, read_first=False, p_valid=1.0, max_hold=0):
    gone = []
    for block in plan(scores, eps_q, read_first):
        if await one_block(dut, block, rng, eps_q, p_valid, rng.randint(0, max_hold)):
            gone.append(block["index"])
    # independent of the golden model: the skipped share of true attention is within the limit
    peak = max(scores)
    w = [2.0 ** ((s - peak) / ONE) for s in scores]
    share = math.fsum(math.fsum(w[b * 16:(b + 1) * 16]) for b in gone) / math.fsum(w)
    assert share <= eps_q / ONE * (1 + 1e-12), f"limit exceeded: {share}"
    return len(gone)


@cocotb.test()
async def random_queries(dut):
    await start(dut)
    rng = random.Random(1)
    total = 0
    for i in range(250):
        n = rng.choice([1, 15, 16, 31, 32, 33, 48, rng.randint(1, 200), rng.randint(200, 600)])
        eps = rng.choice([0.0, 0.001, 0.01, 0.05, 0.2, 0.999])
        total += await one_query(dut, random_scores(rng, n), eps_to_q(eps), rng, read_first=bool(i & 1))
    assert total > 100, "test never exercised skipping"


@cocotb.test()
async def stalls(dut):
    await start(dut)
    rng = random.Random(2)
    for _ in range(60):
        await one_query(dut, random_scores(rng, rng.randint(1, 200)), eps_to_q(0.05), rng,
                        p_valid=rng.choice([0.3, 1.0]), max_hold=4)


@cocotb.test()
async def longest_context(dut):
    """4096 tokens: the totals reach their largest values."""
    await start(dut)
    rng = random.Random(3)
    flat = [HIGH] * 4096
    assert await one_query(dut, flat, 0, rng) == 0
    assert await one_query(dut, flat, 65535, rng) > 200
    low = [LOW] * 4096
    await one_query(dut, low, eps_to_q(0.01), rng)
    one_hot = [0] * 4095 + [60 * ONE]
    assert await one_query(dut, one_hot, eps_to_q(0.01), rng) == 255      # all but the newest


@cocotb.test()
async def reset_in_every_state(dut):
    await start(dut)
    rng = random.Random(4)
    for cycles in range(12):
        await FallingEdge(dut.clk)
        dut.in_valid.value = 1
        dut.in_first.value = 1
        dut.in_forced.value = 0
        dut.in_max.value = HIGH
        dut.in_lo.value = 65536
        dut.in_up.value = 65536
        dut.out_ready.value = 0
        for _ in range(cycles):
            await FallingEdge(dut.clk)
        await reset(dut)
        await one_query(dut, random_scores(rng, 80), eps_to_q(0.05), rng)
