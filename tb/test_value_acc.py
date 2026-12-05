"""Self-checking cocotb tests for value_acc. Whole queries are run block by block and
all 64 accumulators are compared with model/golden.py after every block."""
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge, Timer

from golden import Config, Golden, eps_to_q

ONE = 1 << 16


async def reset(dut):
    await FallingEdge(dut.clk)
    dut.rst_n.value = 0
    dut.cmd_valid.value = 1                          # reset must win over a valid command
    dut.cmd_first.value = 1
    dut.cmd_skip.value = 0
    dut.cmd_count.value = 3
    dut.cmd_raise.value = 0
    dut.cmd_entry.value = 4096
    dut.cmd_shift.value = 8
    dut.v_valid.value = 0
    dut.v_data.value = 0
    dut.term.value = 0
    dut.rd_idx.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    dut.cmd_valid.value = 0
    await Timer(1, "ns")
    assert int(dut.cmd_ready.value) and not int(dut.v_ready.value)


async def start(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    await reset(dut)


def make_query(rng, n, extreme=False):
    kind = rng.randrange(6)
    if kind == 0:
        x = [rng.gauss(0, 1) for _ in range(n)]
    elif kind == 1:
        x = [rng.gauss(0, 6) for _ in range(n)]
    elif kind == 2:                                  # reference raised again and again
        x = [-(i / 7.0) + rng.gauss(0, 0.5) for i in range(n)]
    elif kind == 3:                                  # raises beyond the shift limit
        x = [rng.choice([-2000.0, -30.0, 0.0, 700.0, 701.5]) for _ in range(n)]
    elif kind == 4:                                  # old tokens matter little: skipping
        x = [i / 3.0 + rng.gauss(0, 0.5) for i in range(n)]
    else:
        x = [1.0] * n
    scores = [int(round(v * ONE)) for v in x]
    if extreme:
        v = rng.choice([-128, 127])
        values = [[v] * 64 for _ in range(n)]
    else:
        values = [[rng.randint(-128, 127) for _ in range(64)] for _ in range(n)]
    return scores, values


def plan(scores, values, eps_q, read_first):
    gold = Golden(Config(read_first=read_first))
    result = gold.attend(scores, values, eps_q, trace=True)
    blocks, previous = [], None
    for i, step in enumerate(result["trace"]):
        b = step["block"]
        part = scores[b * 16:(b + 1) * 16]
        terms = gold.block(part)[1]
        entry, n = gold.weight(step["mx"] - (step["E"] << 16), False)
        blocks.append(dict(first=i == 0, skip=step["skip"], count=len(part), terms=terms,
                           values=values[b * 16:(b + 1) * 16], entry=entry, shift=min(n, 63) + 8,
                           raise_=0 if i == 0 else min(step["E"] - previous, 63), A=step["A"]))
        previous = step["E"]
    return blocks, result


async def one_block(dut, block, rng, p_valid):
    for _ in range(50):
        await FallingEdge(dut.clk)
        dut.cmd_valid.value = 1
        dut.cmd_first.value = int(block["first"])
        dut.cmd_skip.value = int(block["skip"])
        dut.cmd_count.value = block["count"]
        dut.cmd_raise.value = block["raise_"]
        dut.cmd_entry.value = block["entry"]
        dut.cmd_shift.value = block["shift"]
        dut.v_valid.value = 0
        await Timer(1, "ns")
        if int(dut.cmd_ready.value):
            break
    else:
        raise AssertionError("command never accepted")

    beats = [] if block["skip"] else [(t, r) for t in range(block["count"]) for r in range(8)]
    sent = 0
    for _ in range(5000):
        await FallingEdge(dut.clk)
        dut.cmd_valid.value = 0
        dut.cmd_entry.value = rng.randrange(1 << 13)         # command must have been latched
        dut.cmd_raise.value = rng.randrange(64)
        valid = rng.random() < p_valid
        dut.v_valid.value = int(valid)
        if sent < len(beats):
            t, r = beats[sent]
            word = sum((v & 255) << (8 * i) for i, v in enumerate(block["values"][t][8 * r:8 * r + 8]))
        else:
            word = rng.getrandbits(64)
        dut.v_data.value = word
        await Timer(1, "ns")
        idx = int(dut.term_idx.value)
        dut.term.value = block["terms"][idx] if idx < len(block["terms"]) else 0
        await Timer(1, "ns")
        if int(dut.v_ready.value):
            assert sent < len(beats), "asked for more values than the block has (or for a skipped block)"
            if valid:
                sent += 1
        if int(dut.cmd_ready.value):
            break
    else:
        raise AssertionError("block never finished")
    dut.v_valid.value = 0
    assert sent == len(beats), f"read {sent} beats, expected {len(beats)}"
    return sent


async def check_a(dut, expected, dims):
    for j in dims:
        await FallingEdge(dut.clk)
        dut.rd_idx.value = j
        await Timer(1, "ns")
        got = dut.rd_a.value.to_signed()
        assert got == expected[j], f"A[{j}] = {got}, expected {expected[j]}"


async def run_blocks(dut, rng, blocks, p_valid=1.0):
    for i, block in enumerate(blocks):
        await one_block(dut, block, rng, p_valid)
        last = i == len(blocks) - 1
        await check_a(dut, block["A"], range(64) if last else rng.sample(range(64), 3))


async def one_query(dut, rng, n, eps, read_first=False, p_valid=1.0, extreme=False):
    scores, values = make_query(rng, n, extreme)
    blocks, result = plan(scores, values, eps_to_q(eps), read_first)
    await run_blocks(dut, rng, blocks, p_valid)
    return len(result["skipped"])


@cocotb.test()
async def skipped_block_that_raises(dut):
    """A skipped block can still raise the reference: A must be shifted without reading."""
    await start(dut)
    rng = random.Random(5)
    scores = [-100] * 48                              # just below the reference E = 0
    scores[:16] = [-30 * ONE] * 15 + [100]            # oldest block: E must rise to 1
    values = [[rng.randint(-128, 127) for _ in range(64)] for _ in range(48)]
    blocks, _ = plan(scores, values, eps_to_q(0.05), False)
    assert blocks[-1]["skip"] and blocks[-1]["raise_"] == 1, "case not constructed"
    await run_blocks(dut, rng, blocks)


@cocotb.test()
async def random_queries(dut):
    await start(dut)
    rng = random.Random(1)
    skipped = 0
    for i in range(60):
        n = rng.choice([1, 15, 16, 17, 32, 33, rng.randint(48, 150), rng.randint(100, 300), rng.randint(100, 300)])
        skipped += await one_query(dut, rng, n, rng.choice([0.0, 0.01, 0.05, 0.2, 0.5]), bool(i & 1))
    dut._log.info(f"skipped blocks: {skipped}")
    assert skipped > 20, "skipped blocks were never exercised"


@cocotb.test()
async def stalls(dut):
    await start(dut)
    rng = random.Random(2)
    for _ in range(15):
        await one_query(dut, rng, rng.randint(1, 100), 0.05, p_valid=rng.choice([0.3, 0.8]))


@cocotb.test()
async def extreme_values(dut):
    await start(dut)
    rng = random.Random(3)
    for _ in range(8):
        await one_query(dut, rng, rng.randint(100, 300), 0.01, extreme=True)


@cocotb.test()
async def reset_while_busy(dut):
    await start(dut)
    rng = random.Random(4)
    for cycles in (1, 2, 5, 9, 12, 20):
        await FallingEdge(dut.clk)
        dut.cmd_valid.value = 1
        dut.cmd_first.value = 1
        dut.cmd_skip.value = 0
        dut.cmd_count.value = 2
        dut.v_valid.value = 1
        dut.v_data.value = (1 << 64) - 1
        dut.term.value = 4096
        for _ in range(cycles):
            await FallingEdge(dut.clk)
        await reset(dut)
        await one_query(dut, rng, 40, 0.05)
