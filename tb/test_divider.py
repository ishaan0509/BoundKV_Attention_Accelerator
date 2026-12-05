"""Self-checking cocotb tests for divider: q = floor(a * 256 / w)."""
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge, Timer

AW, MW = 37, 29


def reference(a, w):
    if w == 0 or (abs(a) * 256) >> 16 >= w:
        return 0, 1
    return (a * 256) // w, 0


async def reset(dut):
    await FallingEdge(dut.clk)
    dut.rst_n.value = 0
    dut.in_valid.value = 1
    dut.in_a.value = 5
    dut.in_w.value = 3
    dut.out_ready.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    dut.in_valid.value = 0
    await Timer(1, "ns")
    assert int(dut.in_ready.value) and not int(dut.out_valid.value)


async def divide(dut, a, w, rng, hold=0):
    await FallingEdge(dut.clk)
    dut.in_valid.value = 1
    dut.in_a.value = a
    dut.in_w.value = w
    await Timer(1, "ns")
    assert int(dut.in_ready.value)
    for waited in range(1, 40):
        await FallingEdge(dut.clk)
        dut.in_valid.value = 0
        dut.in_a.value = rng.randint(-1000, 1000)
        dut.in_w.value = rng.randrange(1, 1000)
        await Timer(1, "ns")
        if int(dut.out_valid.value):
            break
    assert waited <= 17
    want = reference(a, w)
    for _ in range(hold + 1):
        got = (dut.out_q.value.to_signed(), int(dut.out_error.value))
        assert got == want, f"{a} / {w}: got {got}, expected {want}"
        await FallingEdge(dut.clk)
        await Timer(1, "ns")
    dut.out_ready.value = 1
    await FallingEdge(dut.clk)
    dut.out_ready.value = 0
    await Timer(1, "ns")
    assert not int(dut.out_valid.value) and int(dut.in_ready.value)


@cocotb.test()
async def edges_and_random(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    await reset(dut)
    rng = random.Random(1)
    top = (1 << MW) - 1
    cases = [(0, 1), (1, 256), (-1, 256), (-1, 257), (1, 257), (127 * 65536, 65536), (-128 * 65536, 65536),
             (255, 1), (-255, 1), (256, 1), (-256, 1), (5, 0), (-(1 << 36), 1), ((1 << 36) - 1, top),
             (-(1 << 36), top), (-(1 << 36), 1 << 28), (top, top), (-top, top)]
    for a, w in cases:
        await divide(dut, a, w, rng)
    for _ in range(1500):
        w = rng.randrange(1, 1 << rng.randint(1, MW))
        kind = rng.randrange(3)
        if kind == 0:                                    # the range the accelerator produces
            a = rng.randint(-129 * w, 129 * w)
        elif kind == 1:                                  # exact and almost exact quotients
            a = w * rng.randint(-128, 127) + rng.choice([-1, 0, 1])
        else:
            a = rng.randint(-(1 << 36), (1 << 36) - 1)
        a = max(-(1 << 36), min((1 << 36) - 1, a))
        await divide(dut, a, w, rng, hold=rng.choice([0, 0, 0, 3]))


@cocotb.test()
async def reset_while_busy(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    await reset(dut)
    rng = random.Random(2)
    for cycles in (1, 3, 10, 17, 20):
        await FallingEdge(dut.clk)
        dut.in_valid.value = 1
        dut.in_a.value = 123456789
        dut.in_w.value = 1000003
        for _ in range(cycles):
            await FallingEdge(dut.clk)
        await reset(dut)
        await divide(dut, -987654, 4321, rng)
