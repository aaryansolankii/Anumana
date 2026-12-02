"""build_v91_plan.py -- add "Phase W" to the pristine v9 run_plan_v9.md (LF file).
Re-runnable: reads v9_ref/run_plan_v9.md (sha checked), writes v91/run_plan_v9.md."""
import hashlib
SRC, DST = "v9_ref/run_plan_v9.md", "v91/run_plan_v9.md"
raw = open(SRC, "rb").read()
assert hashlib.sha256(raw).hexdigest() == "310b2d8622a370147886fdcbc5e2634dd7506966e286e4caad6ea9ac3769cfda", "not the v9 plan"
t = raw.decode("utf-8")
n_edits = 0


def sub(old, new, count=1):
    global t, n_edits
    assert t.count(old) == count, f"expected {count} occurrence(s), found {t.count(old)}: {old[:80]!r}"
    t = t.replace(old, new)
    n_edits += 1


sub("Harness v9 (`carma_source.tar.gz` v9). This plan launches nothing.",
    "Harness v9 (`carma_source.tar.gz` v9); **Phase W, added 2 Dec 2026, needs harness v9.1** "
    "(`carma_source.tar.gz` v9.1, which adds one arm and changes nothing else). This plan launches nothing.")

PHASE_W = '''## Phase W: does the workspace add anything on top of the loop? (v9.1; 5.3–6.4 h, outside the 8-hour budget)

Added 2 Dec 2026. Phases 0–5 above are unchanged. Nothing here has been run.

**Why.** On `--edge-weights unit`, at 12,000 steps, lr 3e-4, rebalanced stream, seed 0, `looped_clean` (22.6M parameters) was ahead of `dense_flops` L24 (116M) on every hop stratum of the N=12 set: hop1 0.785 vs 0.654, hop2 0.838 vs 0.590, hop3plus 0.883 vs 0.688. These are the figures of the v9.1 brief, one seed per arm. Phase W asks whether the causal slot workspace adds anything to that loop, and adds the two controls the loop-vs-dense result itself still lacks.

### The arm

`looped_clean_ws` is `looped_clean` plus the causal workspace. One variable differs.

- **Shared with `looped_clean`, by construction.** One `forward` serves both arms (`LoopedCleanWS` only fills two hooks of `LoopedClean.forward`): same prelude, shared core and coda, same loop count, sandwich norm, 1/R branch scale, loop-index embedding, plain cross-entropy, full backpropagation through all R passes. No MoE, no PonderNet, no auxiliary loss.
- **The workspace.** `dense_workspace`'s module (`GlobalWorkspace`, causal prefix-cumulative write, competition over slots), 8 slots unless `--n-slots` is given, visited once per loop pass. The slot state is carried from pass to pass and is not detached.
- **Placement.** The visit acts on the core's output, inside the loop branch: `c = Core(u); c, slots = Workspace(c, slots); s ← s + (1/R)·N_post(c − u)`. The broadcast reaches the state only through the same `N_post` and 1/R as the core's own update. This is a design choice of the v9.1 build. The alternative, CarmaModel's placement on the state after the update, would add an un-normalised residual path R times.
- **Init.** Under the same seed every shared parameter is bit-identical to `looped_clean`'s, and the global RNG stream afterwards is the same. Under the default `--out-init zero` the workspace's output projection starts at zero, so the arm starts as `looped_clean`'s function exactly.
- **Checked on CPU** (suite section N and L): logits equal `looped_clean`'s with the workspace's broadcast gate forced to zero (max difference 0.0; required ≤ 1e-5); with the gate open they differ; causality probe exactly 0.0 on toy (`shown`, `unit`, `hidden` format), maze, sudoku and arith.

### Budget: the workspace arm is not matched

Measured with `measure_flops_per_example` on the real `small`-preset models, `--edge-weights unit`, model input T=69, R=4 (`verification/flops_v91.json`):

| arm | parameters | GFLOP/example | against `looped_clean` |
|---|---|---|---|
| looped_clean | 22,576,640 | 7.785 | |
| **looped_clean_ws**, 8 slots | 25,466,880 | 13.321 | parameters ×1.128 (+2,890,240); FLOPs ×1.711 (+5.536 = 4 visits × 1.384) |
| dense_flops, 24 layers (v9 measurement) | 116,099,584 | 9.180 | |
| looped_clean_ws, `--ws-mlp token` (reference only) | 25,466,880 | 9.269 | FLOPs ×1.191 |
| looped_clean, `--r 7` / `--r 8` (reference only) | 22,578,176 / 22,578,688 | 12.452 / 14.007 | FLOPs ×1.599 / ×1.799 |

- `looped_clean_ws` uses 71% more forward compute than `looped_clean` and 45% more than the 24-layer dense arm. **A gain over `looped_clean` in phase W is a gain at that extra cost.** The FLOP-matched loop-only control is `looped_clean` at `--r 7` (6.5% under) or `--r 8` (5.2% over). It is not among the runs below; see "Not in this budget", item 3.
- At `--edge-weights shown` (T=93) the figures are 10.496 and 17.951 GFLOP/example.
- Each run prints this comparison at start-up (`vs looped_clean: params … GFLOP/ex …`).

### Commands

```bash
COMMON_W="--task toy --preset small --batch 512 --toy-vars 12 --toy-values 5 --toy-max-edges 24 \\
          --edge-weights unit --eval-vars 20 --eval-per-stratum 200 --residual-init match \\
          --weight-decay 0.1 --warmup 300 --ckpt-dir ckpt_v9 --log-dir logs_v9"
RUN_W="--train-rebalance --steps 12000 --eval-every 500 --converge-min-steps 12000"

# W1  the arm under test, seeds 0 and 1
python train.py $COMMON_W $RUN_W --arms looped_clean_ws --seeds 0,1 --lr 3e-4
# W2  fairness control: second seed of the loop-only arm
python train.py $COMMON_W $RUN_W --arms looped_clean --seeds 1 --lr 3e-4
# W3  fairness control: the dense baseline at the higher learning rate
python train.py $COMMON_W $RUN_W --arms dense_flops --dense-layers 24 --seeds 0 --lr-sweep 1e-3
```

| run | tag (checkpoint and log name) |
|---|---|
| W1 | `toy_looped_clean_ws_seed0_S8_w-unit`, `toy_looped_clean_ws_seed1_S8_w-unit` |
| W2 | `toy_looped_clean_seed1_w-unit` |
| W3 | `toy_dense_flops_seed0_lr0.001_L24_w-unit` |
| existing, not relaunched | `toy_looped_clean_seed0_w-unit` (looped_clean, seed 0, lr 3e-4) and the dense_flops lr 3e-4 run |

- **`$COMMON_W` and `$RUN_W` are this plan's `$COMMON` with `unit`, not a record of the existing runs.** The flags of the existing 12,000-step seed-0 runs were not available to this build. If those runs used anything else (batch, warm-up, weight decay, `--residual-init`, `--r`, convergence flags), use their flags for W1–W3: the comparison is against those runs.
- Use the `--ckpt-dir` and `--log-dir` of the existing unit runs, so that `--report` puts all six runs in one file. v9.1 reads v9 rows and v9.1 rows together; no v9 run needs repeating.
- `--converge-min-steps 12000` disables the flat-plateau stop, so every arm is read at the same step. The ceiling stop (monitor ≥ 0.999) can still end a run early.
- W3 uses `--lr-sweep 1e-3`, not `--lr 1e-3`. Only `--lr-sweep` puts the learning rate in the tag. With `--lr`, the tag is `toy_dense_flops_seed0_L24_w-unit`, the name the lr 3e-4 run has if it was launched with `--lr`; the harness would then refuse to resume that checkpoint at another learning rate.
- W2 passes `--seeds 1` only. Do not pass `--n-slots` to W2: it would add `_S<n>` to the loop-only arm's tag. `looped_clean_ws` needs no `--n-slots`; it uses 8 and is always tagged `_S8`.

### Check in the first minute of W1

1. `[causal] looped_clean_ws: max |d logit| … = 0.000e+00  OK`.
2. `[oracle] N=12 ceiling of a token-only oracle (edge weights unit): … 1.000` on every stratum. The N=12 set holds 398 / 231 / 214 / 210 / 205 examples (nondesc / self / hop1 / hop2 / hop3plus).
3. `[run] toy_looped_clean_ws_seed0_S8_w-unit | params 25,466,880 | … edge-weights unit (T=71, vocab 34) | … 13.321 GFLOP/ex`, then `vs looped_clean: params 25,466,880 vs 22,576,640 … GFLOP/ex 13.321 vs 7.785`.
4. The step-0 `loss` should equal the step-0 loss in the existing `toy_looped_clean_seed0_w-unit` log, if the flags and hardware are the same: same initial function, same first batch. (On CPU at smoke scale both print 3.4836.) A different value means the flags differ from the existing run's.
5. Each log line ends `ws-bcast <RMS> gate <mean>`: the size of the workspace's write into the stream. It is 0.0000 at step 0 (zero-initialised output projection); in the CPU smoke it was non-zero by step 5. If it stays at 0.0000, the workspace is receiving no gradient: stop and report.

### Hours

No step time below is measured. Seconds per step = 512 × 71 / tok/s; the existing 12,000-step unit runs give real figures for `looped_clean` and `dense_flops`, so rescale from those.

| run | step (estimate) | basis | runs | examples / run | h / run | h (row) |
|---|---|---|---|---|---|---|
| W1 looped_clean_ws | 0.42–0.60 s | FLOP-scaled from dense (0.29 s at 9.18 GFLOP) and from looped_clean (0.35 s at 7.79) | 2 | 6.14M | 1.48–2.07 | 2.96–4.15 |
| W2 looped_clean seed 1 | 0.35 s | v8 plan estimate (0.25–0.57) | 1 | 6.14M | 1.24 | 1.24 |
| W3 dense_flops lr 1e-3 | 0.29 s | measured at T=69 (v8 brief) | 1 | 6.14M | 1.04 | 1.04 |
| **total** | | | 4 | | | **5.25–6.44 h ($13–16 at $2.50/h)** |

- Each run includes 24 evals at about 5 s and 160 s of start-up overhead. Rows are rounded separately, so they sum to the total within 0.01 h.
- **Memory.** The causal workspace holds about 3 GB per visit at T=69, batch 512 and 8 slots (the v8 plan's estimate), so about 12 GB over the four visits on top of the loop's own activations. Not measured.

### Reading the result

1. **Validity first.** All four loop runs (two `looped_clean_ws`, two `looped_clean`) need `gate_copy pass`. A run that fails it is a failed run, not evidence about the workspace or the loop.
2. **Per stratum, per seed, Wilson intervals, never pooled.** "The workspace adds something on top of the loop" needs, on each hop stratum, both `looped_clean_ws` seeds' lower Wilson bounds above both `looped_clean` seeds' upper bounds. This is the rule of phase 2.
3. **What that rule can resolve.** At the seed-0 `looped_clean` accuracies the smallest `looped_clean_ws` accuracy that clears the bar is:

   | stratum | n | looped_clean seed 0 [Wilson 95%] | looped_clean_ws needs at least |
   |---|---|---|---|
   | hop1 | 214 | 0.785 [0.725, 0.835] | 190/214 = 0.888 |
   | hop2 | 210 | 0.838 [0.782, 0.882] | 195/210 = 0.929 |
   | hop3plus | 205 | 0.883 [0.832, 0.920] | 197/205 = 0.961 |

   A true gain smaller than about 0.08–0.10 will not show. Overlapping intervals mean "no difference detected at this resolution", not "the workspace adds nothing".
4. **If there is no difference, look at `ws-bcast`.** Near zero at the end of training means the model did not use the workspace; that is a different finding from "used it and gained nothing".
5. **If `looped_clean_ws` wins,** the gain is confounded with 71% more compute and 13% more parameters until a FLOP-matched `looped_clean` (`--r 7` or `--r 8`) has been run.
6. **W2** decides whether the loop-vs-dense result holds on a second seed of the loop arm. **W3** decides whether the dense arm's deficit survives its other learning rate. Until both are in, the loop-vs-dense figures above rest on one seed and one dense learning rate.
7. Two seeds per loop arm. `claims_v2.md` asks for five.

'''
sub("## After the runs\n", PHASE_W + "## After the runs\n")

sub("2. `--edge-weights unit` versions of runs 1c and 2: the same graphs without the modular product, which separates graph traversal from arithmetic.\n",
    "2. `--edge-weights unit` versions of runs 1c and 2: the same graphs without the modular product, which separates graph traversal from arithmetic.\n"
    "3. For phase W: the FLOP-matched loop-only control (`looped_clean --r 7` at 12.45 GFLOP/example or `--r 8` at 14.01, against 13.32 for `looped_clean_ws`). "
    "It needs its own `--ckpt-dir` and `--log-dir`, because the tag does not carry `--r`; under `--residual-init match` its init scale follows the new effective depth (n_res 32 or 36, not 20). "
    "Also not included: `looped_clean_ws --ws-mlp token` (9.27 GFLOP/example), a slot-count sweep, seeds 2–4, and phase W on `--edge-weights shown`.\n")

open(DST, "wb").write(t.encode("utf-8"))
print(f"{n_edits} edits applied; {DST}: {len(t.encode('utf-8'))} bytes, sha256 {hashlib.sha256(t.encode('utf-8')).hexdigest()}")
