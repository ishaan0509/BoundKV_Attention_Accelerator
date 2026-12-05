"""Whole-accelerator tests. A software memory answers the block requests; every query is
compared with model/golden.py: the 64 outputs, which blocks were skipped, the exact order
of memory requests, and the number of beats read."""
import math
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge, Timer

from golden import Config, Golden, eps_to_q, score

TOP, BOTTOM = (1 << 31) - 1, -(1 << 31)
EPS_MAX = 32768


# ---------------------------------------------------------------- queries
def i8(x):
    return int(min(max(round(x), -128), 127))


def pick_scale(rng, q, keys, octaves):
    """(m, ps) such that the largest |score| is about `octaves` in log2 weight."""
    top = max(1, max(abs(sum(a * b for a, b in zip(q, k))) for k in keys))
    m = rng.randint(32768, 65535)
    ps = math.ceil(math.log2(top * m / (octaves * 65536)))
    return m, min(max(ps, 0), 63)


def make_case(rng, n, kind=None, eps_q=None, read_first=None, values=None):
    kind = rng.randrange(6) if kind is None else kind
    q = [i8(rng.gauss(0, 45)) for _ in range(64)]
    noise = lambda s: [i8(rng.gauss(0, s)) for _ in range(64)]
    along = lambda a, s: [i8(a * x + rng.gauss(0, s)) for x in q]
    if kind == 0:                                            # unrelated keys
        keys = [noise(50) for _ in range(n)]
    elif kind == 1:                                          # newer keys match better
        keys = [along(i / max(n, 1), 20) for i in range(n)]
    elif kind == 2:                                          # a few old keys stand out
        keys = [along(0.1 + 0.5 * i / max(n, 1), 20) for i in range(n)]
        for _ in range(3):
            keys[rng.randrange(max(1, n // 3))] = along(1.3, 5)
    elif kind == 3:                                          # older keys match better
        keys = [along(1.2 - i / max(n, 1), 10) for i in range(n)]
    elif kind == 4:                                          # largest magnitudes
        q = [rng.choice([-128, 127])] * 64
        keys = [[rng.choice([-128, 127])] * 64 for _ in range(n)]
    else:                                                    # all keys equal
        keys = [along(0.5, 0)] * n
    if values is None:
        values = [[rng.randint(-128, 127) for _ in range(64)] for _ in range(n)]
    m, ps = pick_scale(rng, q, keys, rng.choice([3, 12, 40, 200]))
    return dict(q=q, keys=keys, values=values, m=m, ps=ps,
                eps_q=eps_to_q(rng.choice([0.0, 0.001, 0.01, 0.05, 0.2, 0.5])) if eps_q is None else eps_q,
                read_first=bool(rng.getrandbits(1)) if read_first is None else read_first)


def expected(case):
    raw = [(sum(a * b for a, b in zip(case["q"], k)) * case["m"]) >> case["ps"] for k in case["keys"]]
    clipped = any(not BOTTOM <= s <= TOP for s in raw)
    scores = [min(max(s, BOTTOM), TOP) for s in raw]
    if not clipped:
        assert scores == [score(case["q"], k, case["m"], case["ps"]) for k in case["keys"]]
    result = Golden(Config(read_first=case["read_first"])).attend(
        scores, case["values"], min(case["eps_q"], EPS_MAX), trace=True)
    n = len(scores)
    requests = []
    for step in result["trace"]:
        b = step["block"]
        count = min(16, n - 16 * b)
        requests.append((0, b, count))
        if not step["skip"]:
            requests.append((1, b, count))
    result.update(requests=requests, clipped=clipped,
                  raised_on_skip=sum(1 for a, b in zip(result["trace"], result["trace"][1:])
                                     if b["skip"] and b["E"] > a["E"]))
    return result


def words(row):
    return [sum((v & 255) << (8 * i) for i, v in enumerate(row[8 * r:8 * r + 8])) for r in range(8)]


# ---------------------------------------------------------------- driving
async def reset(dut):
    await FallingEdge(dut.clk)
    dut.rst_n.value = 0
    dut.cmd_valid.value = 1                                  # reset must win
    dut.cmd_tokens.value = 5
    dut.cmd_eps_q.value = 0
    dut.cmd_scale_m.value = 40000
    dut.cmd_scale_ps.value = 9
    dut.cmd_read_first.value = 0
    dut.q_valid.value = 0
    dut.q_data.value = 0
    dut.mem_req_ready.value = 0
    dut.mem_rsp_valid.value = 0
    dut.mem_rsp_data.value = 0
    dut.out_ready.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    dut.cmd_valid.value = 0
    await Timer(1, "ns")
    assert int(dut.cmd_ready.value) and not int(dut.busy.value)
    assert not int(dut.mem_req_valid.value) and not int(dut.out_valid.value)


async def start(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    await reset(dut)


async def run(dut, case, rng, p=1.0, latency=0, abort_after=None, tokens=None):
    """Drives one command. p is the chance that each side is ready in a given cycle."""
    n = len(case["keys"]) if tokens is None else tokens
    qwords = words(case["q"]) if case else []
    qsent = 0
    taken = False
    pending, wait = [], 0
    requests, out, lasts = [], [], []
    held_req = held_out = None
    cycles = key_beats = value_beats = 0
    limit = int((n * 40 + 4000) / max(p, 0.05) ** 2) + latency * 600

    for step in range(limit):
        await FallingEdge(dut.clk)
        if abort_after is not None and step >= abort_after:
            return None
        ready = lambda: int(rng.random() < p)
        dut.cmd_valid.value = int(not taken)
        dut.cmd_tokens.value = n if not taken else rng.randrange(1 << 13)      # must be latched
        dut.cmd_eps_q.value = case["eps_q"] if not taken else rng.randrange(1 << 16)
        dut.cmd_scale_m.value = case["m"] if not taken else rng.randrange(1 << 16)
        dut.cmd_scale_ps.value = case["ps"] if not taken else rng.randrange(64)
        dut.cmd_read_first.value = int(case["read_first"]) if not taken else rng.getrandbits(1)
        qv = taken and qsent < 8 and ready()
        dut.q_valid.value = int(qv)
        dut.q_data.value = qwords[qsent] if qv else rng.getrandbits(64)
        dut.mem_req_ready.value = ready()
        rv = bool(pending) and wait == 0 and bool(ready())
        dut.mem_rsp_valid.value = int(rv)
        dut.mem_rsp_data.value = pending[0] if rv else rng.getrandbits(64)
        dut.out_ready.value = ready()
        await Timer(1, "ns")

        if taken and int(dut.done.value):
            break
        if taken:
            cycles += 1
        if not taken and int(dut.cmd_ready.value):
            taken = True
        if qv and int(dut.q_ready.value):
            qsent += 1
        if wait:
            wait -= 1

        if int(dut.mem_req_valid.value):
            req = (int(dut.mem_req_value.value), int(dut.mem_req_block.value), int(dut.mem_req_tokens.value))
            assert held_req is None or held_req == req, "request changed while waiting"
            assert not pending, "new request before the last reply was finished"
            if int(dut.mem_req_ready.value):
                requests.append(req)
                kind, b, count = req
                assert 1 <= count <= 16 and 16 * b + count <= n, f"request outside the cache: {req}"
                rows = case["values" if kind else "keys"][16 * b:16 * b + count]
                pending = [w for row in rows for w in words(row)]
                wait, held_req = latency, None
            else:
                held_req = req
        else:
            assert held_req is None, "request withdrawn"
        if int(dut.mem_rsp_ready.value):
            assert pending or not rv, "took data nobody asked for"
        if rv and int(dut.mem_rsp_ready.value):
            pending.pop(0)
            if requests[-1][0]:
                value_beats += 1
            else:
                key_beats += 1

        if int(dut.out_valid.value):
            now = (dut.out_data.value.to_signed(), int(dut.out_last.value))
            assert held_out is None or held_out == now, "output changed while waiting"
            if int(dut.out_ready.value):
                out.append(now[0])
                lasts.append(now[1])
                held_out = None
            else:
                held_out = now
        else:
            assert held_out is None, "output withdrawn"
    else:
        raise AssertionError(f"query did not finish (requests {len(requests)}, outputs {len(out)})")

    dut.cmd_valid.value = 0
    dut.mem_rsp_valid.value = 0
    assert not pending, "finished with a reply unread"
    got = dict(out=out, lasts=lasts, requests=requests, cycles=cycles,
               key_beats=key_beats, value_beats=value_beats,
               error=int(dut.error.value), blocks=int(dut.stat_blocks.value),
               skipped=int(dut.stat_skipped.value))
    assert int(dut.stat_cycles.value) == cycles, f"cycle counter {int(dut.stat_cycles.value)}, measured {cycles}"
    assert int(dut.stat_key_beats.value) == key_beats
    assert int(dut.stat_value_beats.value) == value_beats
    await FallingEdge(dut.clk)
    await Timer(1, "ns")
    assert not int(dut.done.value) and not int(dut.busy.value), "done must last one cycle"
    return got


async def check(dut, case, rng, **kw):
    gold = expected(case)
    got = await run(dut, case, rng, **kw)
    n = len(case["keys"])
    info = f"tokens={n} eps_q={case['eps_q']} read_first={case['read_first']} m={case['m']} ps={case['ps']}"
    assert got["requests"] == gold["requests"], f"{info}\nrequests {got['requests']}\nexpected {gold['requests']}"
    assert got["out"] == gold["out"], f"{info}: outputs differ " + str(
        [(i, a, b) for i, (a, b) in enumerate(zip(got["out"], gold["out"])) if a != b][:4])
    assert got["lasts"] == [0] * 63 + [1]
    assert got["blocks"] == len(gold["trace"]) and got["skipped"] == len(gold["skipped"]), info
    assert got["key_beats"] == 8 * n
    assert got["value_beats"] == 8 * sum(c for kind, _, c in gold["requests"] if kind)
    assert got["error"] == (2 if gold["clipped"] else 0), f"{info}: error flags {got['error']}"
    return got, gold


# ---------------------------------------------------------------- tests
@cocotb.test()
async def block_boundaries(dut):
    await start(dut)
    rng = random.Random(1)
    for n in (1, 2, 15, 16, 17, 31, 32, 33, 47, 48, 49, 64, 65, 80, 96):
        for read_first in (False, True):
            await check(dut, make_case(rng, n, kind=1, eps_q=eps_to_q(0.2), read_first=read_first), rng)


@cocotb.test()
async def skipped_block_that_raises(dut):
    """Block 0 raises the reference and is still skipped: A and W must only be shifted."""
    await start(dut)
    rng = random.Random(2)
    q = [1] * 64
    key = lambda total: [1 if total > 0 else -1] * abs(total) + [0] * (64 - abs(total))
    keys = [key(-60)] * 15 + [key(1)] + [key(-1)] * 32
    case = dict(q=q, keys=keys, values=[[rng.randint(-128, 127) for _ in range(64)] for _ in keys],
                m=32768, ps=0, eps_q=eps_to_q(0.1), read_first=False)
    got, gold = await check(dut, case, rng)
    assert gold["raised_on_skip"] == 1 and gold["skipped"] == [0], "case not constructed"


@cocotb.test()
async def random_queries(dut):
    await start(dut)
    rng = random.Random(3)
    skipped = blocks = 0
    for _ in range(60):
        n = rng.choice([rng.randint(1, 40), rng.randint(48, 160), rng.randint(100, 320)])
        got, _ = await check(dut, make_case(rng, n), rng)
        skipped += got["skipped"]
        blocks += got["blocks"]
    dut._log.info(f"blocks {blocks}, skipped {skipped}")
    assert skipped > 40, "skipping was hardly exercised"


@cocotb.test()
async def stalls_everywhere(dut):
    await start(dut)
    rng = random.Random(4)
    for _ in range(24):
        case = make_case(rng, rng.randint(1, 120), kind=rng.choice([0, 1, 2]), eps_q=eps_to_q(0.05))
        await check(dut, case, rng, p=rng.choice([0.3, 0.6, 0.9]), latency=rng.choice([0, 3, 17]))


@cocotb.test()
async def limit_is_clipped(dut):
    """eps_q above 0.5 must behave exactly like 0.5."""
    await start(dut)
    rng = random.Random(5)
    differed = 0
    for _ in range(12):
        case = make_case(rng, rng.randint(60, 200), kind=rng.choice([0, 5]), eps_q=65535, read_first=False)
        _, gold = await check(dut, case, rng)
        raw = Golden(Config()).attend(
            [score(case["q"], k, case["m"], case["ps"]) for k in case["keys"]], None, 65535)
        differed += raw["skipped"] != gold["skipped"]
    assert differed > 0, "the cases cannot tell whether eps was clipped"


@cocotb.test()
async def bad_token_count(dut):
    await start(dut)
    rng = random.Random(6)
    case = make_case(rng, 40, kind=1)
    for n in (0, 4097, 8191):
        got = await run(dut, case, rng, tokens=n)
        assert got["error"] == 1 and not got["requests"] and not got["out"], got
    await check(dut, case, rng)                              # the next command clears the flag


@cocotb.test()
async def score_clipping(dut):
    await start(dut)
    rng = random.Random(7)
    clipped = 0
    for _ in range(8):
        case = make_case(rng, rng.randint(20, 90), kind=rng.choice([1, 4]))
        case["ps"] = rng.choice([0, 1, 2])
        _, gold = await check(dut, case, rng)
        clipped += gold["clipped"]
    assert clipped >= 3


@cocotb.test()
async def reset_in_the_middle(dut):
    await start(dut)
    rng = random.Random(8)
    for after in (1, 4, 12, 60, 150, 158, 175, 300, 420, 700, 900, 1200):
        case = make_case(rng, 80, kind=1, eps_q=eps_to_q(0.05))
        assert await run(dut, case, rng, abort_after=after) is None, "query ended before the reset"
        await reset(dut)
        await check(dut, make_case(rng, rng.randint(1, 60)), rng)


@cocotb.test()
async def longest_cache(dut):
    await start(dut)
    rng = random.Random(9)
    case = make_case(rng, 4096, kind=1, eps_q=eps_to_q(0.01), read_first=True)
    got, _ = await check(dut, case, rng)
    dut._log.info(f"4096 tokens: skipped {got['skipped']} of {got['blocks']} blocks, {got['cycles']} cycles")


@cocotb.test()
async def cycle_report(dut):
    """Same 512-token synthetic query at several limits, memory always ready."""
    await start(dut)
    rng = random.Random(10)
    base = make_case(rng, 512, kind=1, eps_q=0, read_first=False)
    base["m"], base["ps"] = pick_scale(random.Random(0), base["q"], base["keys"], 40)
    first = None
    for eps in (0.0, 0.001, 0.01, 0.05):
        got, _ = await check(dut, dict(base, eps_q=eps_to_q(eps)), rng)
        first = first or got
        bytes_read = 8 * (got["key_beats"] + got["value_beats"])
        bytes_all = 8 * (first["key_beats"] + first["value_beats"])
        dut._log.info(f"eps {eps:>6}: skipped {got['skipped']:2d}/{got['blocks']}  bytes {bytes_read:6d} "
                      f"({100 * (1 - bytes_read / bytes_all):4.1f}% less)  cycles {got['cycles']:5d} "
                      f"({100 * (1 - got['cycles'] / first['cycles']):4.1f}% fewer)")
