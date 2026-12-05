"""Driver for the BoundKV accelerator.

Software does:   int8 inputs, the score scale (M, PS), the memory layout of the KV cache,
                 the limit eps, starting a query and checking errors
Hardware does:   reading keys, scoring, deciding which value blocks to skip, reading the
                 rest, and forming the output vector

The driver only needs a "bus" object with
    read32(offset) -> int          write32(offset, value)      (raise on a bus error)
    write_mem(address, bytes)      wait_irq(max_cycles) -> bool
sim_bus.SimBus provides it for the simulated chip; on real hardware it would be a
memory-mapped register window and a DMA buffer.
"""
import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
from golden import eps_to_q, head_scale          # noqa: E402

ID, VERSION, CTRL, STATUS, IRQ_EN, ERROR = 0x000, 0x004, 0x008, 0x00C, 0x010, 0x014
TOKENS, EPS_Q, SCALE_M, SCALE_PS, OPTIONS = 0x018, 0x01C, 0x020, 0x024, 0x028
QUERY_ADDR, KEY_BASE, VALUE_BASE = 0x02C, 0x030, 0x034
CYCLES, KEY_BEATS, VALUE_BEATS, BLOCKS, SKIPPED, RESULT = 0x040, 0x044, 0x048, 0x04C, 0x050, 0x100

EXPECTED_ID, EXPECTED_VERSION = 0x424B5631, 0x00010000
DIM, MAX_TOKENS = 64, 4096
ERRORS = {1: "bad token count", 2: "score clipped", 4: "divide failed",
          8: "memory error response", 16: "wrong last beat"}
FATAL = 1 | 4 | 8 | 16
CACHE_BYTES = DIM * MAX_TOKENS                    # one array: keys or values


class AcceleratorError(RuntimeError):
    pass


@dataclass
class Result:
    out: list                  # 64 signed integers, 1/256 of a value step
    score_clipped: bool
    blocks: int
    skipped: int
    key_beats: int             # 8-byte memory reads
    value_beats: int
    cycles: int


def _bytes(vector):
    data = bytes((int(x) & 255) for x in vector)
    if any(not -128 <= int(x) <= 127 for x in vector):
        raise ValueError("values must be int8")
    return data


class KVCache:
    """The keys and values of one attention head in memory: 64 bytes per token each,
    in token order, so adding a token is one 64-byte write to each array."""

    def __init__(self, bus, key_base, value_base):
        if key_base % 1024 or value_base % 1024:
            raise ValueError("cache arrays must start on a 1024-byte boundary")
        self.bus, self.key_base, self.value_base, self.tokens = bus, key_base, value_base, 0

    def append(self, keys, values):
        """keys, values: sequences of 64-element int8 rows."""
        if len(keys) != len(values) or any(len(r) != DIM for r in list(keys) + list(values)):
            raise ValueError("expected matching rows of 64 elements")
        if self.tokens + len(keys) > MAX_TOKENS:
            raise ValueError(f"more than {MAX_TOKENS} tokens")
        if len(keys):
            self.bus.write_mem(self.key_base + DIM * self.tokens, b"".join(map(_bytes, keys)))
            self.bus.write_mem(self.value_base + DIM * self.tokens, b"".join(map(_bytes, values)))
            self.tokens += len(keys)

    def load_raw(self, key_bytes, value_bytes):
        """Replace the contents; both arguments are tokens * 64 bytes."""
        if len(key_bytes) != len(value_bytes) or len(key_bytes) % DIM or len(key_bytes) > CACHE_BYTES:
            raise ValueError("bad cache size")
        self.bus.write_mem(self.key_base, key_bytes)
        self.bus.write_mem(self.value_base, value_bytes)
        self.tokens = len(key_bytes) // DIM


class BoundKV:
    def __init__(self, bus, query_addr=0x0, use_irq=True):
        self.bus, self.query_addr, self.use_irq = bus, query_addr, use_irq
        found = bus.read32(ID), bus.read32(VERSION)
        if found != (EXPECTED_ID, EXPECTED_VERSION):
            raise AcceleratorError(f"no BoundKV here: id {found[0]:#x}, version {found[1]:#x}")
        bus.write32(IRQ_EN, int(use_irq))

    def run(self, query, cache, m, ps, eps_q, tokens=None, read_first=False, max_cycles=2_000_000):
        """One query over the first `tokens` tokens of `cache` (default: all of them)."""
        tokens = cache.tokens if tokens is None else tokens
        if not 1 <= tokens <= cache.tokens:
            raise ValueError(f"tokens must be 1..{cache.tokens}")
        if len(query) != DIM:
            raise ValueError("query must have 64 elements")
        bus = self.bus
        if bus.read32(STATUS) & 1:
            raise AcceleratorError("accelerator is busy")
        bus.write_mem(self.query_addr, _bytes(query))
        for offset, value in ((TOKENS, tokens), (EPS_Q, eps_q), (SCALE_M, m), (SCALE_PS, ps),
                              (OPTIONS, int(read_first)), (QUERY_ADDR, self.query_addr),
                              (KEY_BASE, cache.key_base), (VALUE_BASE, cache.value_base)):
            bus.write32(offset, value)
        bus.write32(CTRL, 1)
        self.wait(max_cycles)
        error = bus.read32(ERROR)
        if error & FATAL:
            names = ", ".join(n for bit, n in ERRORS.items() if error & bit)
            raise AcceleratorError(f"query failed: {names}")
        out = [bus.read32(RESULT + 4 * i) for i in range(DIM)]
        result = Result(out=[x - (1 << 32) if x >> 31 else x for x in out],
                        score_clipped=bool(error & 2),
                        blocks=bus.read32(BLOCKS), skipped=bus.read32(SKIPPED),
                        key_beats=bus.read32(KEY_BEATS), value_beats=bus.read32(VALUE_BEATS),
                        cycles=bus.read32(CYCLES))
        bus.write32(STATUS, 2)                     # clear done / interrupt
        return result

    def wait(self, max_cycles):
        if self.use_irq:
            if not self.bus.wait_irq(max_cycles):
                raise AcceleratorError("timeout waiting for the interrupt")
        else:
            for _ in range(max_cycles):
                if self.bus.read32(STATUS) & 2:
                    return
            raise AcceleratorError("timeout polling STATUS")

    def attend(self, q8, cache, sq, sk, sv, eps=0.01, **kw):
        """Attention output in real units. q8: int8 query; sq, sk, sv: the factors that
        mapped the real query, keys and values to int8 (int8 = real * factor)."""
        m, ps = head_scale(sq, sk, DIM)
        result = self.run(q8, cache, m, ps, eps_to_q(eps), **kw)
        return [x / 256 / sv for x in result.out], result
