#!/usr/bin/env python3
"""Self-checking test of the driver on the simulated chip: random queries compared with
the golden model, with a memory that stalls at random, with and without the interrupt,
and the mistakes the driver must refuse. No numpy needed."""
import random
import sys

from boundkv_driver import AcceleratorError, BoundKV, KVCache
from sim_bus import BusError, SimBus, build
from golden import Config, Golden, eps_to_q, score

failures = []


def check(ok, what):
    if not ok:
        failures.append(what)
        print("FAIL:", what)


def refused(action, kind, what):
    try:
        action()
    except kind:
        return
    except Exception as e:                                  # noqa: BLE001
        check(False, f"{what}: raised {type(e).__name__} instead of {kind.__name__}")
        return
    check(False, f"{what}: was accepted")


def make(rng, n):
    vec = lambda s: [max(-128, min(127, round(rng.gauss(0, s)))) for _ in range(64)]
    q = vec(45)
    along = lambda a: [max(-128, min(127, round(a * x + rng.gauss(0, 15)))) for x in q]
    keys = [along(rng.choice([0.1, 0.1, 0.2, 1.0]) * (0.3 + i / n)) for i in range(n)]
    return q, keys, [vec(50) for _ in range(n)]


def compare(acc, cache, q, keys, values, m, ps, eps, tokens, read_first, what):
    r = acc.run(q, cache, m, ps, eps_to_q(eps), tokens=tokens, read_first=read_first)
    scores = [score(q, k, m, ps) for k in keys[:tokens]]
    ref = Golden(Config(read_first=read_first)).attend(scores, values[:tokens], eps_to_q(eps))
    check(r.out == ref["out"] and r.skipped == len(ref["skipped"]) and r.blocks == (tokens + 15) // 16
          and r.key_beats == 8 * tokens, what)
    return r.skipped


binary = build()
rng = random.Random(16)
bus = SimBus(binary)
skipped = queries = 0
for use_irq in (True, False):
    acc = BoundKV(bus, query_addr=0x40, use_irq=use_irq)
    for case in range(20):
        n = rng.randint(1, 220)
        q, keys, values = make(rng, n)
        cache = KVCache(bus, key_base=0x10000, value_base=0x80000)
        done = 0
        while done < n:                                     # grow the cache in pieces
            step = rng.randint(1, 60)
            cache.append(keys[done:done + step], values[done:done + step])
            done = min(n, done + step)
        bus.memory_timing(latency=rng.choice([0, 3, 30]), gap_percent=rng.choice([0, 30, 70]), seed=case + 1)
        for tokens in (n, rng.randint(1, n)):
            skipped += compare(acc, cache, q, keys, values, rng.randint(32768, 65535), 13,
                               rng.choice([0.0, 0.01, 0.1, 0.5]), tokens, bool(rng.getrandbits(1)),
                               f"query {case}, irq {use_irq}, tokens {tokens}")
            queries += 1
check(bus.violations() == 0, "memory protocol violations")
check(skipped > 50, f"skipping hardly exercised ({skipped})")

bus.memory_timing()
refused(lambda: KVCache(bus, 0x10040, 0x80000), ValueError, "unaligned cache")
cache = KVCache(bus, 0x10000, 0x80000)
refused(lambda: cache.append([[0] * 64] * 4097, [[0] * 64] * 4097), ValueError, "too many tokens")
refused(lambda: cache.append([[200] * 64], [[0] * 64]), ValueError, "value outside int8")
refused(lambda: cache.append([[0] * 63], [[0] * 64]), ValueError, "short row")
refused(lambda: acc.run([0] * 64, cache, 40000, 12, 0), ValueError, "empty cache")
cache.append([[1] * 64] * 20, [[1] * 64] * 20)
refused(lambda: acc.run([0] * 64, cache, 40000, 12, 0, tokens=21), ValueError, "more tokens than cached")
refused(lambda: acc.run([0] * 32, cache, 40000, 12, 0), ValueError, "short query")
refused(lambda: bus.write32(0x000, 1), BusError, "write to a read-only register")
refused(lambda: bus.read32(0x800), BusError, "read of an unmapped register")

lost = KVCache(bus, 0x400000, 0x500000)                     # memory nobody wrote
lost.tokens = 20
refused(lambda: acc.run([1] * 64, lost, 40000, 12, 0), AcceleratorError, "memory error")
compare(acc, cache, [1] * 64, [[1] * 64] * 20, [[1] * 64] * 20, 40000, 12, 0.01, 20, False,
        "query after a memory error")
bus.close()

print(f"\n{queries} queries compared with the golden model, {skipped} blocks skipped")
print("DRIVER TEST:", "PASS" if not failures else f"FAIL ({len(failures)})")
sys.exit(1 if failures else 0)
