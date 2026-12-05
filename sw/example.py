#!/usr/bin/env python3
"""Smallest use of the driver: a KV cache that grows, then one query. No numpy needed."""
import random

from boundkv_driver import BoundKV, KVCache
from sim_bus import SimBus

rng = random.Random(1)
vec = lambda: [max(-128, min(127, round(rng.gauss(0, 45)))) for _ in range(64)]

bus = SimBus()
acc = BoundKV(bus)
cache = KVCache(bus, key_base=0x10000, value_base=0x80000)
query = vec()
keys = [vec() for _ in range(200)]
for i in (150, 151, 190):                      # a few tokens that match the query well
    keys[i] = [max(-128, min(127, round(0.8 * a + 0.2 * b))) for a, b in zip(query, keys[i])]
values = [vec() for _ in keys]
cache.append(keys, values)
for eps in (0.0, 0.01):
    out, r = acc.attend(query, cache, sq=40.0, sk=40.0, sv=40.0, eps=eps)
    print(f"eps {eps:5.3f}: {r.skipped} of {r.blocks} blocks skipped, "
          f"{8 * (r.key_beats + r.value_beats)} bytes read, {r.cycles} cycles, "
          f"first outputs {[round(x, 3) for x in out[:3]]}")
cache.append([vec()], [vec()])                 # one more token, one more query
out, r = acc.attend(query, cache, sq=40.0, sk=40.0, sv=40.0, eps=0.01)
print(f"after append: {cache.tokens} tokens, {r.skipped} of {r.blocks} blocks skipped")
bus.close()
