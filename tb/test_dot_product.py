"""Self-checking cocotb tests for dot_product (Python is the reference model)."""
import random
from collections import deque

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge, Timer

LANES = 8


def pack(values):
    return sum((v & 0xFF) << (8 * i) for i, v in enumerate(values))


def reference(q, k):
    return sum(a * b for a, b in zip(q, k))


def random_vector(rng, beats):
    n = beats * LANES
    return ([rng.randint(-128, 127) for _ in range(n)],
            [rng.randint(-128, 127) for _ in range(n)])


async def reset(dut):
    await FallingEdge(dut.clk)
    dut.rst_n.value = 0
    dut.in_valid.value = 0
    dut.in_last.value = 0
    dut.in_q.value = 0
    dut.in_k.value = 0
    dut.out_ready.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1


async def start(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    await reset(dut)


async def run(dut, vectors, rng, p_valid=1.0, p_ready=1.0):
    """Send all vectors, check every score. Returns the number of cycles used."""
    beats = deque()
    expected = deque()
    for q, k in vectors:
        expected.append(reference(q, k))
        for s in range(0, len(q), LANES):
            beats.append((pack(q[s:s + LANES]), pack(k[s:s + LANES]),
                          s + LANES >= len(q)))
    offering = False
    held = None          # score that was offered but not yet taken
    cycles = 0
    limit = 50 * len(beats) + 100

    while beats or expected:
        await FallingEdge(dut.clk)
        if beats and not offering:
            offering = rng.random() < p_valid
        dut.in_valid.value = int(offering)
        if offering:
            q, k, last = beats[0]
            dut.in_q.value = q
            dut.in_k.value = k
            dut.in_last.value = int(last)
        ready = rng.random() < p_ready
        dut.out_ready.value = int(ready)
        await Timer(1, "ns")

        if int(dut.out_valid.value):
            score = dut.out_score.value.to_signed()
            if held is not None:
                assert score == held, "score changed while stalled"
            if ready:
                assert expected, "unexpected extra score"
                want = expected.popleft()
                assert score == want, f"got {score}, expected {want}"
                held = None
            else:
                held = score
        else:
            assert held is None, "out_valid dropped before the score was taken"

        if offering and int(dut.in_ready.value):
            beats.popleft()
            offering = False

        cycles += 1
        assert cycles < limit, "timeout: design stopped making progress"

    # nothing more may appear
    for _ in range(5):
        await FallingEdge(dut.clk)
        dut.in_valid.value = 0
        dut.out_ready.value = 1
        await Timer(1, "ns")
        assert not int(dut.out_valid.value), "extra score after the last vector"
    return cycles


@cocotb.test()
async def extremes(dut):
    """Largest positive, largest negative and zero, for head size 32."""
    await start(dut)
    n = 4 * LANES
    vectors = [([-128] * n, [-128] * n), ([-128] * n, [127] * n),
               ([127] * n, [127] * n), ([0] * n, [-128] * n)]
    await run(dut, vectors, random.Random(1))


@cocotb.test()
async def full_rate(dut):
    """With no stalls, one beat is accepted every cycle."""
    await start(dut)
    rng = random.Random(2)
    vectors = [random_vector(rng, 4) for _ in range(100)]
    cycles = await run(dut, vectors, rng)
    assert cycles <= 400 + 3, f"too slow: {cycles} cycles for 400 beats"


@cocotb.test()
async def random_with_stalls(dut):
    """Random lengths, random input gaps and random output backpressure."""
    await start(dut)
    rng = random.Random(3)
    for p_valid, p_ready in [(1.0, 0.3), (0.3, 1.0), (0.6, 0.6)]:
        vectors = [random_vector(rng, rng.randint(1, 6)) for _ in range(200)]
        await run(dut, vectors, rng, p_valid, p_ready)


@cocotb.test()
async def reset_mid_vector(dut):
    """A reset in the middle of a vector must discard the partial sum."""
    await start(dut)
    for _ in range(3):
        await FallingEdge(dut.clk)
        dut.in_valid.value = 1
        dut.in_last.value = 0
        dut.in_q.value = pack([100] * LANES)
        dut.in_k.value = pack([100] * LANES)
        dut.out_ready.value = 1
    await reset(dut)
    rng = random.Random(4)
    await run(dut, [random_vector(rng, 4)], rng)
