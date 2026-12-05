"""Self-checking cocotb tests for exp_weight. The reference is model/golden.py."""
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge

from golden import Golden

DW = 33
LOWEST = -(1 << (DW - 1))
GOLD = Golden()


def reference(d):
    lo, lo_sh = GOLD.weight(d, False)
    up, up_sh = GOLD.weight(d, True)
    return (lo, min(lo_sh, 63), up, min(up_sh, 63))


def check_bounds(d, got):
    """Independent of the golden model: lo <= true value <= up."""
    lo, lo_sh, up, up_sh = got
    true = 4096 * 2.0 ** (d / 65536)
    if lo_sh < 63:                                   # a saturated lo only ever floors to zero
        assert lo * 2.0 ** -lo_sh <= true * (1 + 1e-12), f"lower value too high at d={d}"
    assert up * 2.0 ** -up_sh >= true * (1 - 1e-12), f"upper value too low at d={d}"


async def reset(dut):
    await FallingEdge(dut.clk)
    dut.rst_n.value = 0
    dut.en.value = 1
    dut.in_valid.value = 1                           # reset must win over a valid input
    dut.in_d.value = -5
    for _ in range(3):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    assert not int(dut.out_valid.value), "out_valid high during reset"
    dut.rst_n.value = 1
    dut.in_valid.value = 0


async def start(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    await reset(dut)


async def run(dut, values, rng=None, p_en=1.0, p_valid=1.0):
    """Cycle-accurate check: outputs follow an enabled valid input by one clock."""
    todo = list(values)[::-1]
    valid, current = False, None
    checked = 0
    while todo or valid:
        await FallingEdge(dut.clk)
        assert int(dut.out_valid.value) == int(valid), "out_valid wrong"
        if valid:
            got = (int(dut.out_lo_entry.value), int(dut.out_lo_shift.value),
                   int(dut.out_up_entry.value), int(dut.out_up_shift.value))
            assert got == reference(current), f"d={current}: got {got}, expected {reference(current)}"
            check_bounds(current, got)
            checked += 1
        en = rng is None or rng.random() < p_en
        offer = bool(todo) and (rng is None or rng.random() < p_valid)
        d = todo[-1] if offer else (rng.randint(LOWEST, 0) if rng else 0)
        dut.en.value = int(en)
        dut.in_valid.value = int(offer)
        dut.in_d.value = d
        if en:
            valid = offer
            if offer:
                current = todo.pop()
    return checked


@cocotb.test()
async def every_table_step(dut):
    """Each table step down to past the shift limit, and one below and above it."""
    await start(dut)
    values = [d for k in range(66 * 64) for d in (-k * 1024 - 1, -k * 1024, -k * 1024 + 1) if d <= 0]
    n = await run(dut, values)
    assert n == len(values)


@cocotb.test()
async def extremes(dut):
    """Zero, the widest differences and powers of two."""
    await start(dut)
    values = [0, -1, LOWEST, LOWEST + 1, -(1 << 32) + 1]
    for b in range(0, DW - 1):
        values += [-(1 << b), -(1 << b) - 1, -(1 << b) + 1]
    await run(dut, values)


@cocotb.test()
async def random_values(dut):
    await start(dut)
    rng = random.Random(1)
    values = [-rng.randrange(1 << rng.randint(1, DW - 1)) for _ in range(20000)]
    await run(dut, values)


@cocotb.test()
async def stalls_and_gaps(dut):
    """Random stalls and empty cycles; held outputs must not change."""
    await start(dut)
    rng = random.Random(2)
    values = [-rng.randrange(1 << rng.randint(1, 23)) for _ in range(3000)]
    n = await run(dut, values, rng, p_en=0.6, p_valid=0.7)
    assert n >= len(values)


@cocotb.test()
async def reset_while_busy(dut):
    await start(dut)
    for _ in range(3):
        await FallingEdge(dut.clk)
        dut.en.value = 1
        dut.in_valid.value = 1
        dut.in_d.value = -123456
    await reset(dut)
    await run(dut, [-65536, -65537], None)
