"""Self-checking cocotb tests for block_mass. The reference is model/golden.py."""
import math
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge, Timer

from golden import Golden

GOLD = Golden()
LOW, HIGH = -(1 << 31), (1 << 31) - 1
ONE = 1 << 16


async def reset(dut):
    await FallingEdge(dut.clk)
    dut.rst_n.value = 0
    dut.in_valid.value = 1                      # reset must win over a valid input
    dut.in_last.value = 1
    dut.in_score.value = 12345
    dut.out_ready.value = 0
    dut.rd_idx.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    dut.in_valid.value = 0
    dut.in_last.value = 0
    await Timer(1, "ns")
    assert not int(dut.out_valid.value), "out_valid high after reset"
    assert int(dut.in_ready.value), "not ready after reset"


async def start(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    await reset(dut)


async def send(dut, scores, rng, p_valid=1.0, use_last=True):
    i = 0
    cycles = 0
    while i < len(scores):
        await FallingEdge(dut.clk)
        valid = rng.random() < p_valid
        dut.in_valid.value = int(valid)
        dut.in_score.value = scores[i] if valid else rng.randint(LOW, HIGH)
        dut.in_last.value = int(valid and use_last and i == len(scores) - 1)
        await Timer(1, "ns")
        if valid and int(dut.in_ready.value):
            i += 1
        cycles += 1
        assert cycles < 2000, "input never accepted"
    await FallingEdge(dut.clk)
    dut.in_valid.value = 0
    dut.in_last.value = 0


def outputs(dut):
    return (dut.out_max.value.to_signed(), int(dut.out_lo.value),
            int(dut.out_up.value), int(dut.out_count.value))


async def wait_result(dut):
    for waited in range(100):
        await Timer(1, "ns")
        if int(dut.out_valid.value):
            return waited
        assert not int(dut.in_ready.value), "ready for input while still computing"
        await FallingEdge(dut.clk)
    raise AssertionError("no result")


async def take(dut):
    await FallingEdge(dut.clk)
    dut.out_ready.value = 1
    await Timer(1, "ns")
    assert int(dut.out_valid.value)
    await FallingEdge(dut.clk)
    dut.out_ready.value = 0
    await Timer(1, "ns")
    assert not int(dut.out_valid.value), "result offered twice"
    assert int(dut.in_ready.value), "not ready for the next block"


async def one_block(dut, scores, rng, p_valid=1.0, hold=0, use_last=True, read=True):
    mx, terms, lo, up = GOLD.block(scores)
    true = math.fsum(2.0 ** ((s - mx) / ONE) for s in scores) * 4096
    assert lo <= true * (1 + 1e-12) and up >= true * (1 - 1e-12)     # independent of RTL
    await send(dut, scores, rng, p_valid, use_last)
    await wait_result(dut)
    want = (mx, lo, up, len(scores))
    assert outputs(dut) == want, f"scores {scores}: got {outputs(dut)}, expected {want}"
    for _ in range(hold):
        await FallingEdge(dut.clk)
        dut.in_valid.value = 1                  # offered input must be refused while holding
        dut.in_score.value = HIGH
        await Timer(1, "ns")
        assert not int(dut.in_ready.value)
        assert int(dut.out_valid.value) and outputs(dut) == want, "result changed while held"
    dut.in_valid.value = 0
    if read:
        for i in range(16):
            await FallingEdge(dut.clk)
            dut.rd_idx.value = i
            await Timer(1, "ns")
            expect = terms[i] if i < len(terms) else 0
            assert int(dut.rd_term.value) == expect, f"term {i}: {int(dut.rd_term.value)} != {expect}"
    await take(dut)


def random_block(rng, n):
    kind = rng.randrange(5)
    base = rng.randint(-(1 << 29), 1 << 29)
    if kind == 0:
        return [base + rng.randint(-ONE, ONE) for _ in range(n)]
    if kind == 1:
        return [base + rng.randint(-20 * ONE, 20 * ONE) for _ in range(n)]
    if kind == 2:                               # differences exactly on table steps
        return [base - rng.randint(0, 40 * 64) * 1024 for _ in range(n)]
    if kind == 3:                               # far beyond the shift limit
        return [rng.randint(LOW, HIGH) for _ in range(n)]
    return [base - rng.randint(0, 20) * ONE for _ in range(n)]


@cocotb.test()
async def hand_cases(dut):
    await start(dut)
    rng = random.Random(0)
    for scores in ([7 * ONE] * 16, [-3], [0, -ONE], [HIGH] + [LOW] * 15, [LOW] * 15 + [HIGH],
                   [LOW] * 16, [-5 * ONE, -4 * ONE, -3 * ONE], [3 * ONE, -3 * ONE, 0]):
        await one_block(dut, scores, rng)


@cocotb.test()
async def every_size(dut):
    """A longer block followed by a shorter one must leave nothing behind."""
    await start(dut)
    rng = random.Random(1)
    for n in list(range(1, 17)) + list(range(16, 0, -1)):
        await one_block(dut, random_block(rng, n), rng)


@cocotb.test()
async def random_blocks(dut):
    await start(dut)
    rng = random.Random(2)
    for _ in range(600):
        await one_block(dut, random_block(rng, rng.randint(1, 16)), rng, read=rng.random() < 0.3)


@cocotb.test()
async def stalls(dut):
    await start(dut)
    rng = random.Random(3)
    for _ in range(150):
        await one_block(dut, random_block(rng, rng.randint(1, 16)), rng,
                        p_valid=rng.choice([0.2, 0.7, 1.0]), hold=rng.randint(0, 6))


@cocotb.test()
async def full_block_closes_itself(dut):
    await start(dut)
    rng = random.Random(4)
    for _ in range(20):
        await one_block(dut, random_block(rng, 16), rng, use_last=False)


@cocotb.test()
async def latency(dut):
    """A block of n scores has its result n + 1 cycles after the last score."""
    await start(dut)
    rng = random.Random(5)
    for n in (1, 2, 8, 16):
        await send(dut, random_block(rng, n), rng)
        waited = await wait_result(dut)
        assert waited <= n + 1, f"n={n}: waited {waited}"
        await take(dut)


@cocotb.test()
async def reset_in_every_phase(dut):
    await start(dut)
    rng = random.Random(6)
    for cycles in list(range(0, 24)):
        # reset at every point of loading eight large scores, computing and holding
        for i in range(cycles):
            await FallingEdge(dut.clk)
            dut.in_valid.value = int(i < 8)
            dut.in_last.value = int(i == 7)
            dut.in_score.value = HIGH
        await reset(dut)
        await one_block(dut, random_block(rng, rng.randint(1, 16)), rng)
