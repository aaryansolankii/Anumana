# run_plan_v9.md: identifiable toy task, about 8 A100-hours

Harness v9 (`carma_source.tar.gz` v9); **Phase W, added 2 Dec 2026, needs harness v9.1** (`carma_source.tar.gz` v9.1, which adds one arm and changes nothing else); **Phase R, added the same day, needs harness v9.2.1** (v9.2 adds per-example scoring and `--rescore`; v9.2.1 fixes its controls; no model or training change). **Phase D2, added the same day, needs harness v9.3** (two memory arms, `--args-from`, L-strata cells in `--rescore`). This plan launches nothing. Each block is one command. **Phase 0 is a gate: no other run is launched until it passes.**

## What changed since run_plan_v8.md

- The v8 toy task was not identifiable: edge weights were sampled but not in the tokens (see `methods_leak_note.md`, "Second artefact"). Every v8 toy number is void, including the phase-1 runs of 1 Dec 2026.
- v9 default is `--edge-weights shown`: each edge is `(VAR_i, VAR_j, WGT_w)`. Every command below passes the flag explicitly.
- Every run prints `[oracle] ... ceiling of a token-only oracle` at start-up and refuses to train unless it is 1.000 on every stratum. Every eval line and CSV row carries `oracle_ceiling` beside `copy_baseline`.
- The models, losses, causality guard and all v8 flags are unchanged.

## Sequence length

| quantity (N=12, K=5, E=24; vocabulary sized for N=20) | v8 / `hidden` / `unit` | v9 `shown` |
|---|---|---|
| full sequence, non-CoT | 71 | 95 |
| model input (ends at the ANS cue), non-CoT | 69 | 93 |
| full sequence, CoT | 96 | 120 |
| CoT model input, longest / mean | 94 / 75.4 | 118 / 99.4 |
| eval world N=20, E=40: full sequence / model input | 111 / 109 | 151 / 149 |
| vocabulary | 34 | 38 |

T grows by E = 24 tokens (40 on the N=20 eval world). The four new tokens are the weights 1..K−1.

## Step-time re-estimate

Forward FLOPs per example, measured with the harness's own `measure_flops_per_example` (torch `FlopCounterMode`) on the real `small`-preset models, at the v8 input and the v9 input:

| arm | GFLOP/ex, T=69 (v8) | GFLOP/ex, T=93 (v9) | ratio |
|---|---|---|---|
| dense_flops, 24 layers | 9.18 | 12.37 | ×1.348 |
| dense_workspace, 24 layers, 8 slots | 17.48 | 23.56 | ×1.347 |
| dense_workspace, `--ws-mlp token` | 11.41 | 15.37 | ×1.347 |
| dense_perceiver, 24 layers, 8 slots | 17.48 | 23.56 | ×1.347 |
| dense_registers, 24 layers, 8 registers | 10.24 | 13.44 | ×1.312 |
| dense_registers, 41 layers (linear extrapolation from 12 and 24) | 17.50 | 22.95 | ×1.312 |
| dense_registers, 42 layers (same extrapolation) | 17.93 | 23.51 | ×1.312 |
| dense_cot, mean input (75 → 99 tokens) | 9.98 | 13.17 | ×1.320 |
| looped_clean | 7.79 | 10.50 | ×1.348 |

- The T=69 column reproduces the analytic table in run_plan_v8.md to within 2% (9.18 vs 9.30 for dense), so the two plans are on the same footing.
- The 41- and 42-layer register models were not built (about 0.8 GB each on this 8 GB machine). Their FLOPs are extrapolated from the measured 12- and 24-layer models; doubling the 12-layer figure reproduces the 24-layer one to 0.03%.
- **Registers control moves from 41 to 42 layers.** The eight register tokens are a smaller share of a 93-token input, so 41 layers is now 2.6% under the workspace arm's FLOPs; 42 layers is 0.2% under.

Step times are the v8 plan's figures multiplied by the FLOP ratio. **None of them is measured at T=93**, and only the dense and CoT figures were measured at all (at T=69, from the v8 brief). FLOP scaling over-estimates if fixed per-step overhead is a large share of 0.29 s.

| quantity | v8 plan | v9 planned | basis |
|---|---|---|---|
| dense step, batch 512 | 0.29 s (measured) | 0.39 s | ×1.348 |
| CoT step / eval | 0.40 s / 60 s | 0.53 s / 80 s | ×1.32 (mean chain input) |
| causal dense+workspace step, 8 slots | 0.80 s (0.55–0.80, estimated) | 1.08 s (0.74–1.08) | ×1.347 |
| Perceiver control step | 0.82 s (estimated) | 1.10 s | ×1.347 |
| looped_clean step | 0.35 s (0.25–0.57, estimated) | 0.47 s (0.34–0.77) | ×1.348 |
| dense_registers | 0.55 s at 41 layers (estimated) | 0.74 s at 42 layers | FLOP-scaled |
| non-CoT eval | 5 s | 7 s | N=20 input 109 → 149 |
| per-run overhead | 150 s | 160 s | adds the oracle pass over the eval sets |

**Check in the first minutes of every run.** Each log line prints `tok/s`. Seconds per step = 512 × 95 / tok/s. If phase 0 measures well under 0.39 s, rescale every row below by the same factor before launching phase 1.

**Memory.** The causal workspace holds about 10 tensors of B·T·S·D per visit. At T=93 that is roughly 4 GB per visit and 23 GB over six visits at batch 512 and 8 slots (v8: 3 GB and 17 GB). Use the A100-80GB.

## Common flags

```bash
COMMON="--task toy --preset small --batch 512 --toy-vars 12 --toy-values 5 --toy-max-edges 24 \
        --edge-weights shown --eval-vars 20 --eval-per-stratum 200 --residual-init match \
        --weight-decay 0.1 --warmup 300 --ckpt-dir ckpt_v9 --log-dir logs_v9"
```

Use fresh `ckpt_v9` / `logs_v9` directories. A v8 checkpoint in the same directory aborts the run (different task and vocabulary), and v8 CSVs are never appended to. All v8 defaults still apply: `--out-init zero`, `--toy-supervision answer`, convergence stopping on a separate monitor set, `--target-acc 0.99`, `--copy-gate 0.9`, the causality guard.

## Phase 0: sanity gate (≤ 0.52 h)

```bash
python train.py $COMMON --arms dense_flops --dense-layers 24 --seeds 0 --train-strata hop1 \
    --lr 3e-4 --steps 4000 --eval-every 200 --converge-min-steps 4000 --gate hop1:0.99 \
  || { echo "PHASE 0 FAILED: stop and diagnose"; exit 1; }
```

- **Pass condition:** final answer accuracy on the fixed in-distribution `hop1` stratum ≥ 0.99. The set holds 214 hop1 examples, so that is at least 212 correct (212/214 has a Wilson 95% interval of [0.967, 0.997]).
- `--gate hop1:0.99` prints `[gate] ... pass|FAILED` and makes the process exit with status 3 on failure, so a script run under `set -e` stops by itself. The result is also in `logs_v9/summary_toy.json` (`gate_run`) and `results_toy.md`.
- `--converge-min-steps 4000` disables the flat-plateau stop for this run. Only the ceiling stop (monitor ≥ 0.999) can end it before 4,000 steps, so an early plateau cannot be mistaken for failure.
- Before reading the accuracy, check two lines of the log:
  - `[oracle] N=12 ceiling of a token-only oracle (edge weights shown): ... hop1 1.000` (the run refuses to start otherwise);
  - `edge-weights shown (T=95, vocab 38)` in the `[run]` line.

**If the gate fails, launch nothing else.** Diagnose in this order, one short run each, keeping `--gate hop1:0.99`:

1. Read `eval_lm` in `logs_v9/toy_dense_flops_seed0_only-hop1_L24.csv`.
   - Falling, but accuracy below 0.99 at 4,000 steps: it is slow. Rerun with `--steps 12000 --converge-min-steps 12000`.
   - Stuck at ln 5 = 1.609: nothing is being learned. Go to step 2.
2. **Give the stream its copy strata.** Replace `--train-strata hop1` by `--train-rebalance` (this is run 1c at lr 3e-4, with the gate still read on hop1). If this passes and hop1-only does not, the failure is an optimisation property of the hop1-only stream, not of the task or the format: see the caution below.
3. Other learning rates: `--lr 1e-3`, then `--lr 1e-4`.
4. `--edge-weights unit` (add it after `$COMMON`; it overrides `shown`). This removes the modular product. If `unit` passes and `shown` does not, the obstacle is the weight arithmetic, not graph lookup.
5. The v8 format diagnostics: `--toy-supervision lm`, `--pos-enc nope`, `--edge-order topological`.

**Caution: the gate can fail for a reason other than identifiability.**

- Under hidden weights the Bayes-optimal hop1 loss was 1.17 nats, not ln 5. The v8 hop1-only runs that sat at ln 5 had therefore not learned even the learnable part of the task (when the do-value equals the observed value, the answer is the observed value). The v8 mixed-stream runs did reach the ceiling.
- A hop1-only stream contains no non-descendant or self queries, which are the examples that teach value retrieval on their own. On hop1 the answer is `z_y + T·(v − z_x)`: it is statistically independent of any single operand, so there is little gradient until several lookups work at once.
- A CPU pilot during this build (tiny preset, 6 layers, N=6, hop1-only, `shown`, batch 128, lr 1e-3) was still at a loss of 1.60–1.62 (ln 5 = 1.609) at every log point from step 500 to step 1,500 (192k examples), when it was stopped. It is far too small and short to count as evidence about the 24-layer model, but it did not contradict the concern.
- So a phase 0 failure should lead to step 2 before any conclusion about the dense baseline. If step 2 passes, whether to proceed to phases 1–5 with the gate read on the rebalanced stream is your decision; this plan does not make it.

## Phases 1–5: the v8 plan on the identifiable task

Hours assume every run reaches its cap. On an identifiable task a run that learns stops early at the ceiling (monitor ≥ 0.999).

| # | what | step | runs | cap | examples / run | h / run | h (row) | $ (row) | cumulative h |
|---|---|---|---|---|---|---|---|---|---|
| 0 | gate: dense_flops L24, hop1-only, lr 3e-4 | 0.39 s | 1 | 4,000 | 2.05M | 0.52 | 0.52 | 1.30 | 0.52 |
| 1c | dense_flops L24, rebalanced mix, LR sweep 1e-4 / 3e-4 / 1e-3 | 0.39 s | 3 | 6,000 | 3.07M | 0.72 | 2.16 | 5.40 | 2.68 |
| 2 | **causal dense+workspace** L24, 8 slots, best 1c lr, seeds 0, 1 | 1.08 s | 2 | 4,000 | 2.05M | 1.26 | 2.52 | 6.31 | 5.20 |
| 3 | **dense_cot** L24, compact chain, best 1c lr | 0.53 s + 80 s/eval | 1 | 6,000 | 3.07M | 1.22 | 1.22 | 3.04 | 6.42 |
| 4a | **looped_clean**, lr 1e-3 and 3e-4 | 0.47 s | 2 | 4,000 | 2.05M | 0.58 | 1.17 | 2.92 | 7.59 |
| | **8-hour line** | | | | | | | | **7.59** |
| 5a | **dense_perceiver** L24, 8 slots | 1.10 s | 1 | 4,000 | 2.05M | 1.28 | 1.28 | 3.21 | 8.87 |
| 5b | **dense_registers**, 8 registers, **L42** | 0.74 s | 1 | 4,000 | 2.05M | 0.88 | 0.88 | 2.21 | 9.76 |
| 4b | looped_clean, lr 1e-4 | 0.47 s | 1 | 4,000 | 2.05M | 0.58 | 0.58 | 1.46 | 10.34 |

- Phase 0 through 4a come to **7.59 h ($19.0 of GPU at the v8 plan's $2.50/h; re-check the rate)**. The full list is 10.34 h at caps. The v8 plan was 8.27 h; the 1.35× longer input accounts for the difference.
- v8 runs 1a and 1b are not repeated when the gate passes. Phase 0 is run 1a at one learning rate, and 1b's two variants were diagnostics for a failure that is now explained. They reappear in the diagnosis list above.
- **Runs below the line** (5a, 5b, 4b) are launched in that order from whatever hours remain after early stops. The bottleneck controls 5a and 5b decide something only if run 2 beats run 1c; if the dense baseline already reaches the ceiling, skip them.
- Caps and example counts are those of v8 (3.07M at 6,000 steps, 2.05M at 4,000). The alternative of shrinking every cap by 1/1.35 would fit all nine runs in about 8 h but trains every arm on 26% fewer examples; it is not used here.

### Phase 1: dense baseline

```bash
python train.py $COMMON --arms dense_flops --dense-layers 24 --seeds 0 --train-rebalance \
    --lr-sweep 1e-4,3e-4,1e-3 --steps 6000 --eval-every 500 --converge-min-steps 3000
```

- **Choosing LR for phases 2, 3 and 5:** the 1c learning rate with the highest lower Wilson bound on `hop1` at its final eval. If two or more tie at the ceiling, take the highest lower Wilson bound on `hop3plus`.
- With the ceiling at 1.000, a dense plateau below it is now a statement about the model. Report it against both `copy_baseline` and `oracle_ceiling`.

### Phase 2: the causal workspace

```bash
python train.py $COMMON --arms dense_workspace --dense-layers 24 --n-slots 8 --seeds 0,1 \
    --train-rebalance --lr $LR --steps 4000 --eval-every 500 --converge-min-steps 2000
```

The workspace claim needs both seeds' hop-stratum lower Wilson bounds above the phase 1 dense arm's upper bounds at the same learning rate. If phase 1 reaches the ceiling on every stratum, there is no gap for a workspace to close and the claim is withdrawn, not tested. `claims_v2.md` still asks for five seeds.

### Phase 3: chain of thought

```bash
python train.py $COMMON --arms dense_cot --dense-layers 24 --seeds 0 --train-rebalance \
    --lr $LR --steps 6000 --eval-every 500 --converge-min-steps 3000
```

- The chain values depend on the weights, so this arm was as unidentifiable as the others under v8. The start-up line `[oracle] CoT chain targets reproduced from the input tokens: 1.000` confirms the chain is now determined by the input.
- The arm is valid only if `cot_valid` is true (`answer_gold_chain` ≥ 0.95 on every stratum).
- Do not combine `dense_cot` with `--hide-order`. The chain is emitted in true topological order, which relabelled tokens do not determine (the oracle reproduces 42% of such chains), and the harness refuses the combination.

### Phase 4: clean loop-only arm

```bash
python train.py $COMMON --arms looped_clean --seeds 0 --train-rebalance \
    --lr-sweep 1e-3,3e-4 --steps 4000 --eval-every 500 --converge-min-steps 2000
python train.py $COMMON --arms looped_clean --seeds 0 --train-rebalance \
    --lr-sweep 1e-4 --steps 4000 --eval-every 500 --converge-min-steps 2000      # 4b, below the line
```

`gate_copy` must be `pass`. A run that fails it is a failed run and is never evidence about recurrence.

### Phase 5: bottleneck controls (below the line)

```bash
python train.py $COMMON --arms dense_perceiver --dense-layers 24 --n-slots 8 --seeds 0 \
    --train-rebalance --lr $LR --steps 4000 --eval-every 500 --converge-min-steps 2000
python train.py $COMMON --arms dense_registers --dense-layers 42 --n-registers 8 --seeds 0 \
    --train-rebalance --lr $LR --steps 4000 --eval-every 500 --converge-min-steps 2000
```

## Phase R: rescore the two existing checkpoints (v9.2.1; no training)

Added 2 Dec 2026. This is experiment 1 of `research_v10.md`. It is evaluation only and should run before Phase W, because its outcome decides what Phase W should test. Nothing here has been run on a GPU.

**Why.** Under unit weights the answer is `z_y + P·(v − z_x) mod 5`, where P is the number of directed x→y paths. Answering `z_y + (v − z_x)` for every descendant ("single shift") ignores P and still scores 0.818 / 0.690 / 0.722 on the fixed N=12 set (hop1 / hop2 / hop3plus; 175/214, 145/210, 148/205). The reported accuracies are 0.785 / 0.838 / 0.883 for the loop and 0.654 / 0.590 / 0.688 for the dense arm. Hop strata therefore cannot show whether either arm counts paths. Phase R scores every example by P.

### Commands

**v9.2.1 (2 Dec 2026).** The first Modal rescore under v9.2 stopped on the readout control: last-pass readout logits differed from the model logits by 1.9e-3 to 2.8e-3 (bound 1e-4), while the last-pass readout gave the model's answer on 1.000 of examples on every set. On a GPU, `--rescore` runs with TF32 matmuls on (the numerics of the training evals), and the readout applies the head to (B, D) rather than (B, T, D). v9.2.1 changes the controls only:

- The readout control runs in strict fp32 (autocast off, TF32 off) against a separate eager fp32 forward. It passes if the gap is at most 1e-4. Otherwise it passes only if the gap is at most 1e-2 **and** the last-pass readout gives the model's answer on every example (`last_pass_equals_model_answer == 1.0`, both read with the model's own rule). The verdict is printed and stored per set.
- No control stops a rescore before its files exist. Causality, the oracle guard, the path identity and the readout control are all checked; every file is written; failures go into `rescore_<tag>.json` (`control_failures`, `controls_passed`) and a `WARNING: rescore control failed: …` line; the process then exits with status 4, after every checkpoint of the call has been rescored.
- Output now goes to `rescore_v9.2.1/`, so the partial `rescore_v9.2/` output of the failed run is left as it is.

These are the arguments for `train.py` of harness v9.2.1. The model, the task format and the vocabulary are read from the checkpoint; no other flag is needed.

```bash
python train.py --rescore /runs/v9_d3_unit_12k/checkpoints/toy_dense_flops_seed0_L24_w-unit_latest.pt --eval-vars 8
python train.py --rescore /runs/v9_a1_looped_unit_12k/checkpoints/toy_looped_clean_seed0_w-unit_latest.pt --eval-vars 8
```

- **Through `modal_run.py`:** pass these arguments the way the training arguments were passed. `modal_run.py` was not available to this build, so its own invocation is not written here and has not been tested.
- What the wrapper must provide: the v9.2.1 source tree, `/runs` mounted read-write, and whatever it already does to persist the volume. A GPU is used when present (`--device auto`); none is required.
- Output goes to `/runs/v9_d3_unit_12k/rescore_v9.2.1/` and `/runs/v9_a1_looped_unit_12k/rescore_v9.2.1/`, beside each run's `checkpoints/`. The checkpoint, `checkpoints/` and the run's logs are not written to. `--rescore-out DIR` changes the location.
- `--eval-vars 8` adds the N=8 world to the run's own sizes (N=12 and, if the run had `--eval-vars 20`, N=20).
- Both checkpoints can go in one call: `--rescore CKPT1 CKPT2 --eval-vars 8`.
- The loop alone (the rerun after the v9.2 control failure): `python train.py --rescore /runs/v9_a1_looped_unit_12k/checkpoints/toy_looped_clean_seed0_w-unit_latest.pt --eval-vars 8`.

### What is scored

| set | size at the run's settings | purpose |
|---|---|---|
| standard N=12 | 1,258 (398 / 231 / 214 / 210 / 205 by hop stratum; 398 / 657 / 113 / 90 by P = 0 / 1 / 2 / ≥3) | the run's own fixed set: the `answer` rows on the hop strata must reproduce its final eval |
| standard N=20 | 1,280 (441 / 210 / 202 / 218 / 209) | the run's own out-of-distribution set |
| standard N=8 | 1,260 (364 / 241 / 242 / 211 / 202) | smaller world: every variable token was trained, every positional offset differs (value block at position 35, not 51) |
| multi-path N=12 | 1,215 (hop1 406, hop2 407, hop3plus 402; all P ≥ 2; seed 92000001) | single shift scores 0.241 / 0.246 / 0.187 here, copy 0.244 / 0.280 / 0.199; on 308 / 307 / 327 of these the heuristic must be wrong |

- Sizes assume the run used `--eval-per-stratum 200 --eval-seed 12345` (the plan's values; the reported accuracies fit 214 / 210 / 205 exactly).
- The loop is also scored at `--eval-loops` 1 to 4 and by per-pass readout, for the checkpoint and for an untrained model of the same architecture.
- **`--eval-loops r` and the per-pass readout are different computations for `looped_clean`.** A run of r passes scales each update by 1/r. The readout takes the state after pass r of the ordinary 4-pass run (updates scaled by 1/4) and applies coda, final norm and head. Only the readout answers "what has the loop computed after r passes".

### Files written per checkpoint

| file | content |
|---|---|
| `eval_<tag>.csv` | the usual eval rows (same columns as every eval CSV). New strata `P=0`, `P=1`, `P=2`, `P>=3` under metric `answer`; metric `single_shift` = the heuristic's accuracy per stratum; `answer_multipath` / `single_shift_multipath` for the multi-path set |
| `examples_<tag>.csv` | one row per example: set, N, hop, P, L (longest path), delta, the gold, copy, single-shift and paths≤1..6 answers, the model's answer, `correct`, the answer at each `--eval-loops` count and after each pass |
| `cells_<tag>.csv` | accuracy by hop stratum × P stratum × (delta = 0 or not), with the share of wrong answers equal to the single-shift answer and to the copy answer |
| `passes_<tag>.csv` | loop only: agreement of each pass's readout with the gold answer, paths≤k for k = 1..6, single shift, copy and the model's final answer; by hop, P and L stratum; for the checkpoint and the untrained control |
| `rescore_<tag>.json`, `results_toy.md` | the checkpoint's saved arguments, set sizes, checks; the report tables |

### Check in the log

1. `[rescore] … written by harness v9; edge weights unit; trained at N=12, vocabulary for N<=20`. The line after it prints the run's saved arguments, which are the flags Phase W should copy.
2. `[causal] …: … = 0.000e+00  OK`. Anything else fails the rescore (files written, exit status 4).
3. `[set] standard N=12: 1258 ex … [the run's own fixed set]`, with `single shift … hop1 0.818  hop2 0.690  hop3plus 0.722`.
4. `[check] the run's own eval at step 11999 (…): k of k answer rows reproduced`. Without the run log it prints `skipped` and names where it looked; pass `--rescore-run-log /runs/<run>/<logs>/eval_<tag>.csv`.
5. The N=12 `answer` line itself: loop hop1 0.785, hop2 0.838, hop3plus 0.883 (168/214, 176/210, 181/205); dense 0.654, 0.590, 0.688 (140/214, 124/210, 141/205). A run evaluates the compiled model and `--rescore` the eager one, so one or two examples per stratum can differ numerically. A larger difference means the checkpoint is not the one behind the reported numbers.
6. Loop: `[readout] …: last-pass readout logits - eager fp32 model logits …; last-pass readout = model answer on 1.0000; pass: …` (or `pass (relaxed): …`). No `WARNING` line; exit status 0.

### Reading the result

The outcome table of `research_v10.md`, experiment 1, with the place each line is read from:

| outcome | where | meaning |
|---|---|---|
| Both arms near 1 on `P=1` and falling with P; wrong answers equal the single-shift answer | `eval` rows `P=1` / `P=2` / `P>=3`; `cells`: `wrong_eq_single_shift`; `answer_multipath` near `single_shift_multipath` | the limit is summation over paths; a sum-preserving memory is the motivated test, the prefix-mean workspace of Phase W is not |
| Dense errors spread over `P=1` as well | `eval` row `P=1` for the dense arm well below 1 | the dense arm has not learned lookup-and-shift; fix the baseline before any architectural claim |
| Loop readout agreement follows a paths≤k target as passes are removed | `passes`: target `paths_le_k`, strata `L=…`, model `checkpoint` against `untrained` | serial relaxation, with the hops-per-pass rate read off |
| Loop accuracy flat in L, readouts only at the last pass | `passes` and `cells` (`mean_L`) | no step-by-step algorithm; the loop's edge is optimisation |
| Lookup strata (`nondesc`, `self`) fail at N=8 | `eval` rows with `eval_vars` 8 | positional lookup alone explains the N=20 failure; N=20 says nothing about architecture |
| Lookup strata hold at N=8, fail at N=20 | the same rows at 8 and 20 | the N=20 failure needs the untrained variable tokens (or the longer input) as well |

- Agreement with a `paths_le_k` target is inflated wherever targets coincide (every target is equal on P = 1 queries with L ≤ k). Read it on the multi-path set and by L, against the untrained control.
- With 400 examples per stratum the Wilson 95% half-width is about 0.05.
- Not in v9.2 or v9.2.1: a tuned lens for the dense arm, position-resolved linear probes, interchange interventions and attention analysis (steps 2 for the dense arm and 3 to 5 of `research_v10.md` section 3.3).

### Cost

Not measured on a GPU. Each checkpoint is about 5,000 examples. The dense arm needs one forward per example. The loop needs about 5.6 forward-equivalents per example (loop counts 1 to 4, the readout pass, the untrained control), about 28,000 in all, which is less than 60 training steps of forward compute at batch 512. Set construction runs on the CPU: 2 s (N=12), 3 s (N=8), 7 s (N=20) and 10 s (multi-path) on the 4-core build machine. Expect a few minutes per checkpoint, most of it container start, checkpoint load and the CPU causality probe.

### After Phase R

- Add `--eval-multipath` to W1 and W2 of Phase W. It logs `answer_multipath` at every eval and changes neither the tag nor the training stream. The existing seed-0 runs get the same rows from Phase R.
- If the first outcome above holds, Phase W as written tests a module the result argues against. Decide before launching it.

## Phase W: does the workspace add anything on top of the loop? (v9.1; 5.3–6.4 h, outside the 8-hour budget)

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
COMMON_W="--task toy --preset small --batch 512 --toy-vars 12 --toy-values 5 --toy-max-edges 24 \
          --edge-weights unit --eval-vars 20 --eval-per-stratum 200 --residual-init match \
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

## Phase D2: does a sum-preserving memory give the loop path counting? (v9.3; about 3.7–4.3 h)

Added 2 Dec 2026. Design D2 of `research_v10.md`. Nothing here has been run. Phases 0–5, R and W are unchanged.

**Why.** Per the D2 brief (rescore of `looped_clean` seed 0, N=12, δ ≠ 0; these figures were not recomputed for this plan):

- `looped_clean` accuracy falls with the number of paths: 0.89 / 0.89 / 0.83 / 0.81 / 0.61 / 0.65 / 0.18 for P = 1 to 7+.
- It also falls with the longest path: 0.78 / 0.87 / 0.88 / 0.81 / 0.62 / 0.28 for L = 1 to 6.
- Errors at high P are mostly off by one.
- The dense arm answers P=2 as P=1 in 437 of its 498 errors there.

A read that sums matching writes can represent a count; a normalised (mean) read cannot (`verification` check P4). D2 adds one such memory to the loop and, as its control, the same memory with the normalised read.

### The arms

`looped_clean_sum` and `looped_clean_mean` are `looped_clean` plus one module, `KeyMemory`, visited once per loop pass. Here h is the core's output at each position.

```
beta_j = sigmoid(w_beta . h_j)            k_j = W_k h_j / ||W_k h_j||       v_j = W_v h_j
q_t    = W_q h_t / ||W_q h_t||            F_t = sum_{j<=t} beta_j v_j k_j^T   (d_k = 32, d_v = 64)
sum:   o_t = F_t q_t
mean:  o_t = F_t q_t / (eps + sum_{j<=t} beta_j |k_j . q_t|)      eps = 1e-6   <- the one line
h_t   <- h_t + gamma * W_o o_t
```

- **Placement.** The memory goes where `looped_clean_ws` puts its workspace: on the core output, inside the loop branch, before N_post and the 1/R scale: `c = Core(u); c = KeyMemory(c); s ← s + (1/R)·N_post(c − u)`. It is recomputed from the current states on every pass; nothing is carried between passes.
- **One module and one line.** One `forward` (`LoopedClean.forward`) serves all three arms. The memory is the only addition. The two memory arms build the same module with identical weights and differ in the single line that divides by the denominator (checks P2, P3).
- **Computation.** `o = S v` with `S[t, j] = beta_j (k_j · q_t)` for j ≤ t and exactly 0 for j > t. This equals F_t q_t (check P3: matches an explicit float64 recurrence to 2e-7) without storing a (T, d_v, d_k) state.
- **Init.** Shared parameters and the global RNG stream are bit-identical to `looped_clean` under the same seed (the memory is drawn from a private generator). W_o is zero under the default `--out-init zero`, and gamma = 1. So both arms start as `looped_clean`'s function, and their step-0 loss equals `looped_clean`'s.
- **Checked on CPU.**
  - With gamma = 0 the logits equal `looped_clean`'s exactly (0.0), also on noise-perturbed weights (P1).
  - The causality probe is exactly 0.0 on toy (`shown`, the `hidden` format, `unit`), maze, sudoku and arith (section L).
  - An unmasked memory swapped in is detected (P5).
  - Gradient reaches W_o from its zero init (P6).
- **A property to keep in mind.** N_post is a per-token RMS norm of the whole branch `c − u + gamma·W_o·o`. A count carried by the size of the sum read therefore survives only relative to the rest of the branch: the branch's direction changes with |o| as long as c − u is not negligible. This placement was asked for. It is a reason a null result would not rule the mechanism out.

### Budget

Measured on the real `small` preset with `measure_flops_per_example` (`verification/flops_v93.json`), `unit`, model input T=69, R=4:

| arm | parameters | GFLOP/example | against `looped_clean` |
|---|---|---|---|
| looped_clean | 22,576,640 | 7.785 | |
| looped_clean_sum | 22,675,458 | 7.843 | parameters ×1.0044 (+98,818); FLOPs ×1.0075 |
| looped_clean_mean | 22,675,458 | 7.843 | the same (the division is elementwise) |

The FLOP counter counts matrix products only, as for every arm in this plan. **`looped_clean` at the same R is the fair control.** Each run prints this comparison at start-up.

### Commands

The flags of the existing `looped_clean` seed-0 run were not available to this build: they are in its checkpoint. v9.3 adds `--args-from CKPT`. It sets every run option from the checkpoint's saved arguments, except `--arms`, `--seeds`, `--ckpt-dir`, `--log-dir` and `--device`. Options given explicitly win. So the commands below use exactly that run's flags (12,000 steps, lr 3e-4, `--train-rebalance`, unit weights, per the brief) without restating them.

```bash
SRC=/runs/v9_a1_looped_unit_12k/checkpoints/toy_looped_clean_seed0_w-unit_latest.pt
OUT=/runs/v93_d2_unit_12k
D2="--args-from $SRC --eval-multipath --ckpt-dir $OUT/checkpoints --log-dir $OUT/logs"

# D2a  the arm under test
python train.py $D2 --arms looped_clean_sum  --seeds 0
# D2b  the same memory with the normalised read
python train.py $D2 --arms looped_clean_mean --seeds 0
# D2c  seed control: the loop alone, second seed
python train.py $D2 --arms looped_clean      --seeds 1

# then rescore the three, and the existing seed-0 loop under v9.3 (adds the L-strata cells)
python train.py --rescore $OUT/checkpoints/toy_looped_clean_sum_seed0_w-unit_latest.pt \
                          $OUT/checkpoints/toy_looped_clean_mean_seed0_w-unit_latest.pt \
                          $OUT/checkpoints/toy_looped_clean_seed1_w-unit_latest.pt --eval-vars 8
python train.py --rescore $SRC --eval-vars 8
```

- **Modal wrapper.** These are `train.py` arguments; pass them through `modal_run.py` as before. That wrapper was not available to this build.
- **Explicit flags.** `--eval-multipath` is the only setting added to the run's own. It scores the multi-path set at every eval, so learning curves exist for the criterion cells. The three runs have different tags and can run at the same time.
- **Shared with Phase W.** D2c has tag `toy_looped_clean_seed1_w-unit`, the same run as Phase W's W2. If W2 has been run with the seed-0 run's flags, do not run D2c again.
- **Output.** Rescore output goes to `$OUT/rescore_v9.3/` and `/runs/v9_a1_looped_unit_12k/rescore_v9.3/`.

### Check in the first minute of D2a and D2b

1. `[args-from] … (written by harness v9): N options taken: {…}`. Check that the list shows `"steps": 12000`, `"lr": 0.0003`, `"train_rebalance": true` and `"edge_weights": "unit"`. The next line shows what was explicit (`eval_multipath`) and what is never taken.
2. `[causal] looped_clean_sum: … = 0.000e+00  OK`, and the oracle line at 1.000 on every stratum.
3. `[run] toy_looped_clean_sum_seed0_w-unit | params 22,675,458 | … 7.843 GFLOP/ex`, then `vs looped_clean: params 22,675,458 vs 22,576,640 (+98,818, x1.004) | GFLOP/ex 7.843 vs 7.785 …`.
4. **The step-0 `loss` equals the step-0 loss of `toy_looped_clean_seed0_w-unit`** on the same hardware: same flags, same seed, same first batch, same initial function. On CPU at smoke scale all three print 3.483601 (check P8). A different value means the flags or the data differ from the source run's; stop.
5. Each log line ends `mem-write <RMS> read <RMS> gamma <g>`. mem-write is 0.0000 at step 0 (W_o = 0). If it stays at 0.0000, the memory gets no gradient; stop and report.

### Success criterion

Read from the v9.3 rescore of the final checkpoints. Each `rescore_<tag>.json` has `headline_cells`, and the log prints them as `[cells] multipath N=12: P>=3,delta!=0 k/n = acc [lo, hi] | L>=5,delta!=0 …`. The source is `cells_<tag>.csv`, set `multipath`.

| cell | set | n | single shift | copy |
|---|---|---|---|---|
| P ≥ 3, δ ≠ 0 | multi-path N=12 | 435 | 0.083 | 0.129 |
| L ≥ 5, δ ≠ 0 | multi-path N=12 | 147 | 0.122 | 0.170 |

**Success:** on both cells, `looped_clean_sum`'s Wilson 95% interval lies entirely above `looped_clean_mean`'s and above `looped_clean` seed 0's.

- **Why the multi-path set and δ ≠ 0.** The standard N=12 set holds only 37 queries with L ≥ 5 (34 with δ ≠ 0) and 90 with P ≥ 3 (72), too few to separate intervals. The multi-path set holds 186 / 147 and 551 / 435. When δ = 0 the answer is z_y whatever the count, so those queries carry no path-count information. The all-δ cells are printed and stored too; the criterion above is my choice of reading, and the all-δ version can be substituted.
- **What the criterion can resolve.** Non-overlapping Wilson intervals need a gap of about 8–9 points at n=435 and 12–16 points at n=147 (accuracy between 0.3 and 0.8). One seed per memory arm.
- **The seed control.** `looped_clean` seed 1 sets the noise floor. If seeds 0 and 1 of `looped_clean` differ on a cell by as much as the sum arm's gain, report that cell as not separated from seed variance, even if the intervals do not overlap.

### Reading the result

| outcome | reading | next |
|---|---|---|
| sum above mean and loop on both cells | a count-preserving read helps the loop count paths | seeds 1–2 of both memory arms; evaluate with gamma = 0 (`close_memory_`) to show the gain needs the memory |
| sum ≈ mean, both above loop | the memory helps, but not through counting | |
| sum ≈ mean ≈ loop | no effect at this placement and budget | check mem-write RMS (unused memory?); the N_post caveat above; a placement after N_post |
| mean above sum | the normalised read is easier to optimise | |

The per-P and per-L curves (`cells_<tag>.csv` with `P_stratum` P=0, 1, 2, ≥3 and `L_stratum` L=0 to ≥5; finer P and L from `examples_<tag>.csv`) and the per-pass readout (`passes_<tag>.csv`) show where any gain comes from.

### Hours

No step time below is measured. The memory adds 0.75% of matrix-product FLOPs plus a few elementwise operations. Each D2 run should take about the wall time of the existing `looped_clean` seed-0 run, plus the multi-path eval: about 1,200 extra examples at each of 24 evals.

| run | step (estimate) | runs | h / run |
|---|---|---|---|
| D2a, D2b | 0.35–0.40 s (looped_clean's v8 estimate, +0–15%) | 2 | 1.24–1.42 |
| D2c | 0.35 s | 1 | 1.24 |
| rescores (4 checkpoints) | | | about 0.1 in all |
| **total** | | 3 (2 if W2 exists) | **about 3.7–4.3 h** |

Not in this phase:

- seeds 1–2 of the memory arms;
- an eval-time lesion with gamma = 0 (`close_memory_` exists; there is no CLI flag);
- d_k / d_v sweeps (`MEM_DK`, `MEM_DV` are constants);
- the D1 and D3 designs of `research_v10.md`.

## After the runs

```bash
python train.py --report logs_v9
python train.py --audit ckpt_v9/toy_dense_workspace_seed0_S8_L24_latest.pt --audit-out audit_v9.csv
python train.py --rescore ckpt_v9/<tag>_latest.pt        # v9.2.1: per-example scoring of any finished run (Phase R)
```

- `results_toy.md` now has an `oracle ceiling` row under the `copy baseline` row of every table, and a `--gate` column in the run outcomes.
- `--audit` still loads v8 and pre-v8 checkpoints. v8 ones are rebuilt with hidden weights and their table reports the Bayes ceiling per stratum, which is the number their accuracies should be read against.

## Not in this budget

1. Everything listed under "Not in the 8-hour budget" in run_plan_v8.md (slot-count sweep, seeds 2–4, a 42-layer dense arm without registers, the looped CARMA arms, `--moe-compute exact` replicates).
2. `--edge-weights unit` versions of runs 1c and 2: the same graphs without the modular product, which separates graph traversal from arithmetic.
3. For phase W: the FLOP-matched loop-only control (`looped_clean --r 7` at 12.45 GFLOP/example or `--r 8` at 14.01, against 13.32 for `looped_clean_ws`). It needs its own `--ckpt-dir` and `--log-dir`, because the tag does not carry `--r`; under `--residual-init match` its init scale follows the new effective depth (n_res 32 or 36, not 20). Also not included: `looped_clean_ws --ws-mlp token` (9.27 GFLOP/example), a slot-count sweep, seeds 2–4, and phase W on `--edge-weights shown`.
