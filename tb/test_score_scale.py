"""Self-checking cocotb tests for score_scale against (dot * m) >> ps with clipping."""
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge, Timer

TOP, BOTTOM = (1 << 31) - 1, -(1 << 31)


def model(dot, m, ps):
    x = (dot * m) >> ps
    return min(max(x, BOTTOM), TOP), int(not BOTTOM <= x <= TOP)


async def start(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    await reset(dut)


async def reset(dut):
    await FallingEdge(dut.clk)
    dut.rst_n.value = 0
    dut.in_valid.value = 1                        # reset must win
    dut.in_dot.value = 5
    dut.out_ready.value = 0
    dut.m.value = 40000
    dut.ps.value = 8
    for _ in range(3):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    dut.in_valid.value = 0
    await Timer(1, "ns")
    assert not int(dut.out_valid.value)


async def stream(dut, rng, dots, m, ps, p_in=1.0, p_out=1.0):
    dut.m.value = m
    dut.ps.value = ps
    expected = [model(d, m, ps) for d in dots]
    got, sent, held = [], 0, None
    for _ in range(40 * len(dots) + 50):
        await FallingEdge(dut.clk)
        valid = sent < len(dots) and rng.random() < p_in
        dut.in_valid.value = int(valid)
        dut.in_dot.value = dots[sent] if valid else rng.randint(-1000, 1000)
        dut.out_ready.value = int(rng.random() < p_out)
        await Timer(1, "ns")
        if int(dut.out_valid.value):
            now = (dut.out_score.value.to_signed(), int(dut.out_sat.value))
            assert held is None or held == now, "result changed while waiting"
            if int(dut.out_ready.value):
                got.append(now)
                held = None
            else:
                held = now
        else:
            assert held is None, "result withdrawn"
        if valid and int(dut.in_ready.value):
            sent += 1
        if len(got) == len(dots):
            break
    assert got == expected, f"m={m} ps={ps}: first difference at " + str(
        next((i, g, e) for i, (g, e) in enumerate(zip(got, expected)) if g != e) if len(got) == len(expected)
        else f"{len(got)} of {len(expected)} results")
    dut.in_valid.value = 0


EDGE = [0, 1, -1, 64 * 16384, -64 * 16256, (1 << 23) - 1, -(1 << 23)]


@cocotb.test()
async def edges_and_clipping(dut):
    await start(dut)
    rng = random.Random(1)
    for m in (32768, 32769, 65535):
        for ps in (0, 1, 7, 8, 11, 23, 40, 41, 63):
            await stream(dut, rng, EDGE, m, ps)
    for ps in range(0, 9):                          # exactly around the clipping point
        for m in (32768, 65535):
            near = [((s << ps) // m) + k for s in (TOP, BOTTOM) for k in range(-2, 3)]
            await stream(dut, rng, [d for d in near if -(1 << 23) <= d < (1 << 23)] or [0], m, ps)


@cocotb.test()
async def random_with_stalls(dut):
    await start(dut)
    rng = random.Random(2)
    for _ in range(80):
        dots = [rng.randint(-(1 << 21), 1 << 21) for _ in range(40)]
        await stream(dut, rng, dots, rng.randint(32768, 65535), rng.randint(0, 20),
                     rng.choice([1.0, 0.5]), rng.choice([1.0, 0.3]))


@cocotb.test()
async def reset_while_full(dut):
    await start(dut)
    rng = random.Random(3)
    for cycles in (1, 2, 3, 5):
        await FallingEdge(dut.clk)
        dut.in_valid.value = 1
        dut.in_dot.value = 123
        dut.out_ready.value = 0
        for _ in range(cycles):
            await FallingEdge(dut.clk)
        await reset(dut)
        await stream(dut, rng, [7, -7, 99999], 50000, 9)
