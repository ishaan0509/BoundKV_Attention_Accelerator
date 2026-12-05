# BoundKV: what is proven about the skip limit

## The statement

Attention here means softmax over `2^(L / 2^16)`, where `L` is the integer score that the
hardware computes for each token. Let `eps = eps_q / 2^16`.

**For every query, the true attention weight of all tokens whose values the budget gate
marks "skip", added together, is at most `eps`.**

## Run it

    export PATH="$PATH:$HOME/oss-cad-suite/bin"
    cd ~/boundkv/formal
    python3 prove_all.py          # all proofs and covers
    python3 planted_bugs.py       # checks that the proofs fail on broken designs

`prove` tasks use temporal induction (SymbiYosys), so they hold for runs of any length,
not only up to a search depth. `cover` tasks show the interesting situations really happen,
so the proofs are not passing only because the assumptions rule everything out.

## The chain of argument

| Step | Claim | How it is established |
|---|---|---|
| L0 | The 64-entry table holds the exact floor of `2^(f/64)*4096`; floor+1 (except f=0) is the exact ceiling | `check_table.py`, exact integer arithmetic |
| L1 | For every score difference `d <= 0` the exponent unit gives a lower and an upper version of `2^(d/2^16)`, including very large `-d` | `exp_weight` proof against `exp_ref.v` |
| L2 | For a block of 1..16 tokens: `out_max` is the largest score; `out_lo` / `out_up` are the sums, one term per token, of the rounded-down / rounded-up weights relative to it; `out_lo <= out_up <= 65536` | `block_mass` proof |
| L3 | The budget gate keeps E, S, Z with the rounding directions below and sets "skip" only if the block is not forced and `(S + e_up) * 2^16 <= eps_q * Z`; no register overflows up to 256 blocks | `budget_gate` proof, 4 stages |
| L4 | L0..L3 imply the statement | the short argument below (on paper) |

### Why L1 gives true bounds

`x_lo = floor(d/1024)`, `x_up = ceil(d/1024)` count steps of 1/64 octave, so
`2^(x_lo/64) <= 2^(d/2^16) <= 2^(x_up/64)`. Write `x = 64*q + f` with `0 <= f < 64`. The
table (L0) bounds `2^(f/64)`, and the shift by `-q` is rounded down for the lower and up for
the upper version. When `-q > 63` the shift is held at 63: the lower term is then 0 and the
upper term 1, which still enclose the true value.

### L4: from the hardware rules to the statement

For block b let `T_b = sum of 2^(s_j / 2^16)` over its tokens (the true mass).
The registers use units of `2^(E-16)`.

* L2 and L3 give `e_lo <= T_b * 2^(16-E) <= e_up`.
* Let T be the true mass of all blocks seen and K that of the blocks skipped. Invariant:
  `Z <= T * 2^(16-E)` and `S >= K * 2^(16-E)`.
* It holds for the first block (S = 0, Z = 0 before it).
* When E is raised by k, the gate rounds S **up** and Z **down** after dividing by `2^k`
  (the shift is held at 63; then Z becomes 0 and S is not made too small).
* A new block adds `e_lo` to Z. If it is skipped it adds `e_up` to S. Both keep the invariant.
* At a skip the gate has checked `S * 2^16 <= eps_q * Z` with the new S and Z. By the
  invariant `K * 2^16 <= eps_q * T`.
* Later blocks can only make T larger; K changes only at a skip, where the check is made
  again. So at the end of the query `K / T_total <= eps_q / 2^16`.  QED

## Assumptions

| Assumption | Where it comes from |
|---|---|
| Reset in the first cycle | system requirement |
| The first block of a query is marked `in_first` | controller (tested, not proven) |
| At most 256 blocks (4096 tokens) per query | controller rejects larger counts (tested) |
| `in_lo <= in_up <= 65536` at the budget gate | proven for `block_mass` (L2) |
| `d <= 0` at the exponent unit | proven where `block_mass` and `budget_gate` use it |

## How the proofs are organised

* The budget gate is proven in four tasks: `core` (control, E, operands) -> `range` (no
  overflow) -> `contrib` (rounding of each block's mass) -> `guarantee` (the skip rule).
  Each task assumes only what earlier tasks assert, so nothing is assumed circularly.
* In `block_mass`, one token position is picked freely by the solver (`anyconst`), so the
  result covers all 16. Its stored term is shown in two steps (A: correct when computed,
  B: unchanged afterwards).

## NOT proven (tested only, or trusted)

* The wiring and sequencing in `boundkv_top`: that the block outputs reach the gate, that
  "skip" really suppresses the value fetch, and which blocks are forced.
* `value_acc`, `divider`, `score_scale`, `dot_product`: the output arithmetic.
* So there is **no formal bound on the error of the final output vector** here, only on the
  omitted attention weight.
* The Verilog multiply `*` is trusted. The proof checks which numbers go in and what is done
  with the product.
* That synthesis and layout keep the same behaviour (gate-level simulation still to do).
* Anything about the rounding of Q and K to int8 before the scores are formed. The
  statement is about the scores the hardware computes.
* No claim about model accuracy: that is measured, not proven.

## Planted bugs

`planted_bugs.py` breaks a copy of the design in 12 ways (rounding directions, a forgotten
sum, an off-by-one in the test, ...) and requires a proof task to fail for each. Failures
marked "from reset" are real failing runs; "induction" means the proof no longer holds,
without a full run from reset being searched.
