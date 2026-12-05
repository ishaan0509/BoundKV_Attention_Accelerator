"""BoundKV golden model: an integer-only reference for one query of one attention head.

Every Verilog block is checked against this file, so no floating point is used in the
datapath. Floating point appears only where software prepares constants (the exp table
and the per-head score multiplier).

Number formats
  q, k, v   signed int8
  score L   (dot(q, k) * M) >> PS : base-2 logarithm of the weight, 16 fraction bits.
            The attention being computed is DEFINED as softmax over 2**(L / 2**16).
  table     2**(f/64) for f = 0..63, rounded down and up, 12 fraction bits
  block     16 tokens; each token's weight is formed relative to the block's largest score
  E         running reference: smallest integer >= largest score seen, so that raising it
            is a plain right shift of the totals
  S, Z      skipped mass rounded UP, total seen mass rounded DOWN, both relative to 2**E
  eps       eps_q / 2**16

Order of visit: newest blocks first. The blocks holding the newest 16..31 tokens are
always read. An older block's values are skipped only if
        (S + e_up) * 2**16 <= eps_q * (Z + e_down)
which guarantees that the skipped share of attention weight is at most eps.
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    block: int = 16
    term_frac: int = 12          # fraction bits of the exp table and token weights
    guard: int = 4               # extra fraction bits in S, Z, W and A
    log_frac: int = 6            # the table is indexed by this many fraction bits
    score_frac: int = 16
    eps_frac: int = 16
    out_frac: int = 8            # fraction bits of the output, in value LSBs
    max_tokens: int = 4096
    read_first: bool = False     # also read block 0, right after the newest blocks

    # signed or unsigned register widths the hardware must provide
    @property
    def score_bits(self):
        return 32                # signed

    @property
    def local_bits(self):
        return self.term_frac + 6                                  # 16 tokens, each < 2

    @property
    def mass_bits(self):
        return self.term_frac + self.guard + self.max_tokens.bit_length()

    @property
    def acc_bits(self):
        return self.mass_bits + 8                                  # signed


def ceil_shr(x, s):
    """x / 2**s rounded towards plus infinity."""
    return -((-x) >> s)


def exp_table(cfg):
    n, one = 1 << cfg.log_frac, 1 << cfg.term_frac
    exact = [2.0 ** (f / n) * one for f in range(n)]
    return [math.floor(x) for x in exact], [math.ceil(x) for x in exact]


def head_scale(sq, sk, head_dim, cfg=Config()):
    """Software side: (M, PS) with 16-bit M so that (dot * M) >> PS ~ log2 weight * 2**16.
    sq and sk are the factors that mapped real q and k to int8."""
    c = math.log2(math.e) / (sq * sk * math.sqrt(head_dim)) * (1 << cfg.score_frac)
    ps = 15 - math.floor(math.log2(c))
    m = round(c * 2 ** ps)
    if m == 1 << 16:
        m, ps = 1 << 15, ps - 1
    if not (0 <= ps <= 40 and (1 << 15) <= m < (1 << 16)):
        raise ValueError(f"head scale out of range: M={m}, PS={ps}")
    return m, ps


def eps_to_q(eps, cfg=Config()):
    """Rounded down, so the hardware limit is never looser than asked."""
    return int(math.floor(eps * (1 << cfg.eps_frac)))


def score(q, k, m, ps):
    dot = sum(int(a) * int(b) for a, b in zip(q, k))
    assert -(1 << 23) <= dot < (1 << 23), "dot product exceeds 24 bits"
    return (dot * m) >> ps


def _check(value, bits, signed, what):
    lo, hi = (-(1 << (bits - 1)), 1 << (bits - 1)) if signed else (0, 1 << bits)
    if not lo <= value < hi:
        raise OverflowError(f"{what} = {value} does not fit in {bits} bits")


class Golden:
    def __init__(self, cfg=Config()):
        self.cfg = cfg
        self.tlo, self.thi = exp_table(cfg)

    def weight(self, d, up):
        """2**d for a score difference d <= 0, returned as (table entry, right shift)."""
        cfg = self.cfg
        drop = cfg.score_frac - cfg.log_frac
        x = ceil_shr(d, drop) if up else d >> drop
        n, f = x >> cfg.log_frac, x & ((1 << cfg.log_frac) - 1)
        return (self.thi if up else self.tlo)[f], -n

    def block(self, scores):
        """Block mass unit, first pass: largest score and the local sums."""
        mx = max(scores)
        terms, lo, hi = [], 0, 0
        for s in scores:
            t, sh = self.weight(s - mx, False)
            terms.append(t >> sh)
            lo += t >> sh
            t, sh = self.weight(s - mx, True)
            hi += ceil_shr(t, sh)
        _check(hi, self.cfg.local_bits, False, "local mass")
        return mx, terms, lo, hi

    def align(self, local, d, up):
        """Second pass: bring a block quantity onto the running reference 2**E (d = mx - E)."""
        cfg = self.cfg
        t, n = self.weight(d, up)
        sh = cfg.term_frac - cfg.guard + n
        return ceil_shr(local * t, sh) if up else (local * t) >> sh

    def attend(self, scores, values, eps_q, trace=False):
        """scores: list of L for tokens 0..t. values: int8 array [tokens, dim] (or None).
        Returns dict with out (or None), skipped (block indices), S, Z, E and per-block trace."""
        cfg, B = self.cfg, self.cfg.block
        count = len(scores)
        assert 1 <= count <= cfg.max_tokens
        for s in scores:
            _check(s, cfg.score_bits, True, "score")
        newest = count // B - 1                     # blocks from this index on are always read
        order = list(range((count - 1) // B, -1, -1))
        if cfg.read_first and newest > 0:
            fixed = [b for b in order if b >= newest]
            order = fixed + [0] + [b for b in order if 0 < b < newest]
        if values is not None:
            values = np.asarray(values, np.int64)
            assert values.shape[0] == count and -128 <= values.min() and values.max() <= 127

        E = None
        S = Z = W = 0
        A = np.zeros(values.shape[1] if values is not None else 0, np.int64)
        skipped, log = [], []
        for b in order:
            part = scores[b * B:(b + 1) * B]
            mx, terms, lo, hi = self.block(part)
            need = ceil_shr(mx, cfg.score_frac)
            if E is None:
                E = need
            elif need > E:                          # raise the reference: shifts only
                r = need - E
                S, Z, W = ceil_shr(S, r), Z >> r, W >> r
                A = A >> min(r, 62)
                E = need
            d = mx - (E << cfg.score_frac)
            e_lo, e_up = self.align(lo, d, False), self.align(hi, d, True)
            Z += e_lo
            forced = b >= newest or (cfg.read_first and b == 0)
            skip = not forced and (S + e_up) << cfg.eps_frac <= eps_q * Z
            if skip:
                S += e_up
                skipped.append(b)
            else:
                W += e_lo
                if values is not None:              # value accumulator: floor(sum * table >> shift)
                    sums = np.array(terms, np.int64) @ values[b * B:(b + 1) * B]
                    entry, n = self.weight(d, False)
                    A = A + ((sums * entry) >> min(cfg.term_frac - cfg.guard + n, 62))
                    _check(int(A.min()), cfg.acc_bits, True, "value accumulator")
                    _check(int(A.max()), cfg.acc_bits, True, "value accumulator")
            _check(Z, cfg.mass_bits, False, "total mass")
            _check(S, cfg.mass_bits, False, "skipped mass")
            if trace:
                log.append(dict(block=b, mx=mx, local_lo=lo, local_up=hi, E=E,
                                e_lo=e_lo, e_up=e_up, S=S, Z=Z, W=W, skip=skip, A=[int(x) for x in A]))
        assert W > 0
        out = [int(x) for x in (A << cfg.out_frac) // W] if values is not None else None
        return dict(out=out, skipped=skipped, S=S, Z=Z, W=W, E=E, trace=log)
