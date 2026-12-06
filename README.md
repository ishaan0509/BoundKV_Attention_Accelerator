# BoundKV: skipping unneeded memory reads in LLM attention, with a provable limit

A small attention accelerator written in Verilog and taken from RTL to a SKY130 chip layout (GDSII)
using only open-source tools.

**Author:** Ishaan Vaidya

| | |
|---|---|
| Idea | Do not read the stored values of old tokens whose attention weight is provably tiny |
| Guarantee | The skipped weight is never more than a limit ε you choose (formally proven for the decision logic) |
| Hardware | 10 Verilog modules, AXI4-Lite register interface, Python driver |
| Tested on | Real queries from the SmolLM2-135M language model |
| Layout | SKY130 (`sky130_fd_sc_hd`), LibreLane flow, DRC and LVS clean at a 60 ns clock |
| Honest status | Not fabricated. Layout still has slew and capacitance violations (see section 13) |

---

## 1. What this project does

When a language model writes text, every new word looks back at all earlier words. The model stores
two things per earlier word, a **key** and a **value** (together the *KV cache*), and a chip must read
them from memory again and again. Reading memory costs time and energy.

Many earlier words matter almost nothing for the current word. BoundKV reads the keys first, works out
how much each group of earlier words can matter, and **does not read the values of groups that cannot
matter**, while keeping a hard limit on how much it may ignore.

## 2. The idea in one minute

Attention gives every earlier word a weight, and the weights add up to 1. The output is a weighted mix of
the values.

1. Earlier words are grouped in **blocks of 16**, visited newest first. The newest blocks are always read.
2. For each block, the chip reads its **keys** and computes the 16 scores.
3. From the scores it computes a **lower and an upper estimate** of the block's share of the total weight.
4. A block is **skipped** only if the total weight skipped so far, rounded up, is still at most
   **ε × the total weight seen so far**, rounded down. Otherwise its values are read.
5. After the last block the chip divides by the weight of the blocks that were read.

![decision for one block](docs/images/decision_for_one_block.png)

Because every rounding goes in the safe direction, the weight that is skipped can never exceed ε of the
true total. You choose ε (for example 1%) to trade accuracy for savings.

## 3. How the chip works

![data path](docs/images/data_path.png)

| Module | What it does |
|---|---|
| `dot_product` | Multiplies the query with 8 key numbers per cycle |
| `score_scale` | Scales the dot product into the score format |
| `exp_rom`, `exp_weight` | Table for 2^x, with a rounded-down and a rounded-up result |
| `block_mass` | For 16 scores: the largest score and the lower and upper block weight |
| `budget_gate` | The skip-or-read decision, and the running totals |
| `value_acc` | Adds weight × value for blocks that are read |
| `divider` | Divides by the total read weight to produce the 64 outputs |
| `boundkv_top` | The controller that connects everything and issues memory requests |
| `boundkv_axi` | AXI4-Lite registers, an AXI4 read port for the cache, and an interrupt |

One query of one attention head is handled at a time (64-dimensional, 8-bit queries, keys and values).

## 4. Does it save work?

We ran **8,640 real queries** taken from the SmolLM2-135M model (Python documentation text, 512-token
contexts, 8-bit numbers) through the Verilog design. These are measured in simulation.

| Limit ε | Older value blocks skipped | Value bytes saved | Key + value bytes saved | Cycles saved |
|---|---|---|---|---|
| 0.1% | 10.0% | 9.4% | 4.7% | 3.7% |
| 1% | 26.6% | 25.0% | 12.5% | 10.0% |
| 5% | 46.3% | 43.4% | 21.7% | 17.3% |

Keys are always read, which is why the total byte saving is about half of the value saving. Without
skipping, one query takes 8,387 cycles (memory answering with no delay). With up to 200 extra cycles of
memory delay before each request, the cycle saving was 10.1 to 11.2% at ε = 1% and 17.3 to 19.2% at ε = 5%.
This memory model is simple, and the controller does not fetch ahead.

## 5. Does it still give the right answer?

**Against exact attention.** Error of the head output against exact attention on the same 8-bit data:

| | Median error | 95th percentile |
|---|---|---|
| No skipping | 0.30% | 0.95% |
| ε = 0.1% | 0.32% | 1.01% |
| ε = 1% | 0.88% | 2.21% |
| ε = 5% | 3.39% | 7.41% |

**Against the Verilog.** A Python integer model of the hardware (`model/golden.py`) is the reference.
All 60,480 runs (8,640 queries at seven settings) matched it exactly, and none skipped more weight than its
limit. Through the register interface and the Python driver, 69,120 runs matched with no memory protocol
violations.

**On language quality** (SmolLM2-135M, 16 windows of 512 tokens per text, chip number formats throughout):
skipping at ε = 1% changed next-token loss by −0.0012 ± 0.0026 nats on Python documentation and
+0.0017 ± 0.0032 on a novel (± is two standard errors), so no difference can be seen. Against dropping
old blocks by age at the same number of bytes, our rule had lower loss at ε = 5% on both texts. At
ε = 1% the difference was marginal or unclear. In a hidden-code recall test, our rule recalled 64 of 64
codes, against 49 and 39 for age-based skipping (a synthetic test that suits our rule).

## 6. Is the limit really guaranteed?

The decision logic has a **formal proof** (SymbiYosys, temporal induction): the exponent unit, the block
totals and the budget gate satisfy the properties that the limit rests on, and a short written argument
(`formal/PROOF.md`) turns these into: *the blocks marked skip hold at most ε of the true attention weight.*
Twelve deliberately broken versions of the design were made, and the proofs failed on all twelve.

The proof assumes a reset, that the first block is marked as read, and at most 4,096 tokens. It does
**not** cover the top-level wiring, the value accumulator, the divider or score scaling (these are tested
only), and it does not cover the layout.

## 7. Waveforms

Simulation of the complete accelerator on a small hand-made example (48 cached tokens in 3 blocks,
ε = 1%). The blocks are visited newest first. For blocks 2 and 1 the gate answers READ and the values are
fetched. For block 0 the gate answers SKIP and no value fetch follows.

![the three decisions](docs/images/wave_blocks.png)

The whole query. After the last block the divider produces the 64 results one by one, then the interrupt
rises.

![the whole query](docs/images/wave_full.png)

## 8. From Verilog to a chip layout

The whole accelerator (`boundkv_axi`) was laid out with **LibreLane** on the open **SKY130** process at a
60 ns clock. Wiring layers of the final GDSII, drawn with KLayout (filler, decoupling and tap cells hidden):

![whole chip](docs/images/layout_whole_chip_wiring.jpg)

The die is about 1.43 mm on each side. A 200 µm window, then a 40 µm window that shows individual cells:

![200 micrometre window](docs/images/layout_zoom_200um.jpg)

![40 micrometre window](docs/images/layout_zoom_40um.jpg)

| Quantity | Result |
|---|---|
| Cells (includes cells the tool added) | 111,458 |
| Cell area / die area | 954,139 µm² / 2,035,630 µm² |
| Flip-flops | 7,922 |
| DRC (route, Magic) and LVS errors | 0 / 0 / 0 |
| Setup timing, all 9 corners | 0 violations; smallest slack +10.85 ns |
| Hold timing, all 9 corners | 0 violations; smallest slack +0.021 ns |
| Estimated shortest clock | about 49 ns (about 20 MHz), from one run, not measured |
| Slew violations (slowest corner) | 27,200 (limit 0.75 ns, median overshoot 0.21 ns) |
| Capacitance violations (slowest corner) | 735 |
| Run time, peak memory | 280 min, 8.8 GB |

The repair step that fixes slew and capacitance ran out of memory on the whole chip, so it was switched
off for this layout. That is why violations remain. We found that the tool had chosen a slow delay-buffer
cell (`clkdlybuf4s25_1`) for 12,224 fanout buffers, and that these account for many of the slew violations.
Power is not reported, because the tool's estimates for the whole chip and for one block disagreed.

### 8.1 Trying to fix the slew violations

A signal that switches too slowly is a "slew violation". We tested repair settings on single blocks first,
because a whole-chip run takes about 5 hours. **These are block results. The whole chip was not re-run with them.**

The repair step that runs after global routing, with a bigger safety margin, on the small block `divider`
(1,249 cells without it):

| Safety margin | Slew violations, slowest corner | Typical corner | Cell area |
|---|---|---|---|
| no repair | 290 | 245 | 9,479 µm² |
| 10% | 238 | 22 | 9,656 µm² |
| 30% | 210 | 11 | 9,689 µm² |
| 50% | 75 | 0 | 9,842 µm² (+3.8%) |
| 70% | 6 | 0 | 10,660 µm² (+12.5%) |
| 90% | 0 | 0 | 15,110 µm² (+59%) |

The same idea on the larger block `value_acc` (66,949 cells without it), at a 70% margin:

| | Without | With 70% margin |
|---|---|---|
| Slew violations (worst corner) | 13,352 | 6,400 (−52%) |
| Capacitance violations | 95 | 375 (worse) |
| Cell area | 573,025 µm² | 651,370 µm² (+13.7%) |
| Hold slack | 0.118 ns | 0.054 ns (still positive) |
| Run time, peak memory | 125 min, 5.7 GB | 181 min, 6.1 GB |

So the big win on the small block (−98%) shrank to −52% on the larger one, and it cost 13.7% more area. Of the 6,400
that remain, 2,173 are above the cell library's own 1.5 ns limit, and the worst is 8.2 ns.

**Why the repair falls short.** We counted slew violators at the typical corner after each stage of the `value_acc` run:

| After | Wires used | Violators |
|---|---|---|
| global placement | estimated | 31,594 |
| clock tree and timing repair | estimated | 27,593 then 26,074 |
| the repair after global routing | estimated | **628** |
| detailed routing (final) | real routed wires | **3,067** |

The repair works well against its own wire estimates (26,074 down to 628). Real routed wires then push the count back
up to 3,067. The LibreLane version we used has no repair step after detailed routing, so the tool cannot see this.

Smaller findings: banning the slow `clkdlybuf` delay cells lowered the `divider` result from 107 to 79 violations and
cut its area by 5%. Two of our tests showed nothing, because the settings never reached the step: they gave results
identical to the digit, which is how we noticed. Changing the default analysis corner also had no effect on the repair.

## 9. Does the layout still behave like the Verilog?

We ran the same random queries on the Verilog and on the netlist the layout tool produced, and compared
all 64 results, the cycle count, the memory beats and the number of skipped blocks.

| Netlist | Queries | All flip-flops start at 0 | All flip-flops start at 1 |
|---|---|---|---|
| Before layout (synthesis) | 2 | same as RTL | same as RTL |
| Final laid-out netlist | 6 | same as RTL | same as RTL |

The first run showed unknown (X) values. The cause is a known gate-level effect (X-pessimism): the logic for
one flip-flop uses its own output twice, and the simulator cannot see that both copies are the same signal.
Starting every flip-flop at 0 and then at 1 gave exact matches. This is our reading, supported by that test,
not a formal proof. The check uses zero delays, so it is not a timing test.

## 10. What skipping costs in hardware

We made a copy of the budget gate that never skips and synthesized the whole chip both ways with Yosys
(generic gates, not SKY130 cells). The tool deletes everything only the skip decision used.

| Yosys version | With skipping | Skip tied off | Difference |
|---|---|---|---|
| Workspace | 65,078 cells | 63,387 | 2.6% |
| Project laptop | 69,727 cells | 67,389 | 3.4% |

So the skip decision costs roughly 3% of the cells (76 to 84 of 7,922 flip-flops). The no-skip copy is in
`baseline/`. It is not a separate dense-attention design: it keeps the exponent unit, block totals and
normaliser. It has been synthesized, not simulated.

## 11. Repository map

| Folder | Contents |
|---|---|
| `rtl/` | The Verilog design (10 modules) |
| `model/` | Python golden model, real-model query export, comparison scripts |
| `tb/` | Simulation tests (cocotb with Icarus or Verilator) |
| `formal/` | SymbiYosys proofs, the written argument, planted-bug checks |
| `sw/` | Python driver and the hardware-software run on real queries |
| `waves/` | Waveform testbench and GTKWave setups |
| `layout/` | LibreLane runner (`blocks.py`) and the GDSII picture script |
| `gls/` | Gate-level simulation of the laid-out netlist |
| `baseline/` | Budget gate with skipping switched off, and the synthesis comparison |
| `docs/` | Notebook notes (PDF) and the pictures used above |

The 154 MB GDSII file is not stored here. It is produced by the layout run in section 12.

## 12. Run it yourself

Tools: Verilator, Icarus Verilog, cocotb, GTKWave, SymbiYosys (OSS CAD Suite), Python 3 with numpy,
and LibreLane with the SKY130 PDK for the layout.

```bash
export PATH="$PATH:$HOME/oss-cad-suite/bin"

# unit tests, one block at a time (for example the divider, then the complete accelerator)
cd tb && make -f divider.mk && make -f boundkv_top.mk && make -f boundkv_axi.mk && cd ..

# real queries through the Verilog, checked against the golden model (quick: every 20th query)
cd model && python3 run_real.py --every 20 && cd ..

# register interface + Python driver on real queries
cd sw && python3 run_codesign.py --every 20 && cd ..

# formal proofs, then the planted-bug check
cd formal && python3 prove_all.py && python3 planted_bugs.py && cd ..

# waveforms (see waves/README.md)
cd waves && iverilog -g2012 -o sim.vvp wave_tb.v ../rtl/*.v && vvp sim.vvp && gtkwave boundkv.vcd blocks.gtkw

# gate-level check of the laid-out netlist (after the layout run)
bash gls/run_gls.sh
bash gls/init_gls.sh final
```

Layout (inside the LibreLane shell, from the repository root; the whole chip takes about 5 hours and
about 9 GB of memory):

```bash
python3 layout/blocks.py chip_60_norepair
klayout -b -r layout/render_gds.py -rd gds=runs/block_chip_60_norepair/final/gds/boundkv_axi.gds -rd out=chip
```

The real-model queries in `model/real_queries.npz` were exported once with `model/export_queries.py`
(this downloads SmolLM2-135M).

## 13. What this shows and what it does not

**It shows:** a working attention accelerator in Verilog that skips value reads with a limit that is proven
for the decision logic; matching results against an independent Python model on 8,640 real queries; a
complete layout that passes DRC and LVS and meets timing in all nine analysis corners at 60 ns.

**It does not show:**

- **Silicon.** Nothing was fabricated or measured. Speed (about 20 MHz) is an estimate from one run.
- **A clean layout.** Slew and capacitance violations remain, and the hold margin is thin (+0.021 ns). On single blocks a repair
  after global routing halves the slew violations at about +14% area (section 8.1); the whole chip was not re-run with it.
- **Power.** No trustworthy figure.
- **Timing at speed in simulation.** The gate-level check uses zero delays and 6 queries, and is not a proof.
- **A broad model result.** One small model (SmolLM2-135M), short contexts (512 tokens), two texts.
- **Large savings.** About 12.5% of bytes and 10% of cycles at ε = 1%. Keys are always read.
- **A comparison with other accelerators.** No energy comparison and no published designs compared.

## 14. Tools

Verilog, Verilator, Icarus Verilog, cocotb, GTKWave, SymbiYosys, Yosys, LibreLane (OpenROAD, Magic,
KLayout, Netgen), SkyWater SKY130 PDK, Python and numpy, SmolLM2-135M for the real queries.
