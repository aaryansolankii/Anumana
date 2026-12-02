"""build_v92_plan.py -- add "Phase R" to the v9.1 run_plan_v9.md (LF file).
Re-runnable: reads v91_ref/run_plan_v9.md (sha checked), writes v92/run_plan_v9.md."""
import hashlib
SRC, DST = "v91_ref/run_plan_v9.md", "v92/run_plan_v9.md"
raw = open(SRC, "rb").read()
assert hashlib.sha256(raw).hexdigest() == "684f56a83f5154ce8501d57d244b11ecfb974fc08d0e0b44b7f87d965f0cd748", "not the v9.1 plan"
t = raw.decode("utf-8")
n_edits = 0


def sub(old, new, count=1):
    global t, n_edits
    assert t.count(old) == count, f"expected {count} occurrence(s), found {t.count(old)}: {old[:80]!r}"
    t = t.replace(old, new)
    n_edits += 1


sub("(`carma_source.tar.gz` v9.1, which adds one arm and changes nothing else). This plan launches nothing.",
    "(`carma_source.tar.gz` v9.1, which adds one arm and changes nothing else); **Phase R, added the same day, "
    "needs harness v9.2** (per-example scoring and `--rescore`; no model or training change). This plan launches nothing.")

PHASE_R = '''## Phase R: rescore the two existing checkpoints (v9.2; no training)

Added 2 Dec 2026. This is experiment 1 of `research_v10.md`. It is evaluation only and should run before Phase W, because its outcome decides what Phase W should test. Nothing here has been run on a GPU.

**Why.** Under unit weights the answer is `z_y + P·(v − z_x) mod 5`, where P is the number of directed x→y paths. Answering `z_y + (v − z_x)` for every descendant ("single shift") ignores P and still scores 0.818 / 0.690 / 0.722 on the fixed N=12 set (hop1 / hop2 / hop3plus; 175/214, 145/210, 148/205). The reported accuracies are 0.785 / 0.838 / 0.883 for the loop and 0.654 / 0.590 / 0.688 for the dense arm. Hop strata therefore cannot show whether either arm counts paths. Phase R scores every example by P.

### Commands

These are the arguments for `train.py` of harness v9.2. The model, the task format and the vocabulary are read from the checkpoint; no other flag is needed.

```bash
python train.py --rescore /runs/v9_d3_unit_12k/checkpoints/toy_dense_flops_seed0_L24_w-unit_latest.pt --eval-vars 8
python train.py --rescore /runs/v9_a1_looped_unit_12k/checkpoints/toy_looped_clean_seed0_w-unit_latest.pt --eval-vars 8
```

- **Through `modal_run.py`:** pass these arguments the way the training arguments were passed. `modal_run.py` was not available to this build, so its own invocation is not written here and has not been tested.
- What the wrapper must provide: the v9.2 source tree, `/runs` mounted read-write, and whatever it already does to persist the volume. A GPU is used when present (`--device auto`); none is required.
- Output goes to `/runs/v9_d3_unit_12k/rescore_v9.2/` and `/runs/v9_a1_looped_unit_12k/rescore_v9.2/`, beside each run's `checkpoints/`. The checkpoint, `checkpoints/` and the run's logs are not written to. `--rescore-out DIR` changes the location.
- `--eval-vars 8` adds the N=8 world to the run's own sizes (N=12 and, if the run had `--eval-vars 20`, N=20).
- Both checkpoints can go in one call: `--rescore CKPT1 CKPT2 --eval-vars 8`.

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
2. `[causal] …: … = 0.000e+00  OK`. Anything else stops the rescore.
3. `[set] standard N=12: 1258 ex … [the run's own fixed set]`, with `single shift … hop1 0.818  hop2 0.690  hop3plus 0.722`.
4. `[check] the run's own eval at step 11999 (…): k of k answer rows reproduced`. Without the run log it prints `skipped` and names where it looked; pass `--rescore-run-log /runs/<run>/<logs>/eval_<tag>.csv`.
5. The N=12 `answer` line itself: loop hop1 0.785, hop2 0.838, hop3plus 0.883 (168/214, 176/210, 181/205); dense 0.654, 0.590, 0.688 (140/214, 124/210, 141/205). A run evaluates the compiled model and `--rescore` the eager one, so one or two examples per stratum can differ numerically. A larger difference means the checkpoint is not the one behind the reported numbers.
6. Loop: `[readout] …: last-pass readout logits - model logits …` at or below 1e-4.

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
- Not in v9.2: a tuned lens for the dense arm, position-resolved linear probes, interchange interventions and attention analysis (steps 2 for the dense arm and 3 to 5 of `research_v10.md` section 3.3).

### Cost

Not measured on a GPU. Each checkpoint is about 5,000 examples. The dense arm needs one forward per example. The loop needs about 5.6 forward-equivalents per example (loop counts 1 to 4, the readout pass, the untrained control), about 28,000 in all, which is less than 60 training steps of forward compute at batch 512. Set construction runs on the CPU: 2 s (N=12), 3 s (N=8), 7 s (N=20) and 10 s (multi-path) on the 4-core build machine. Expect a few minutes per checkpoint, most of it container start, checkpoint load and the CPU causality probe.

### After Phase R

- Add `--eval-multipath` to W1 and W2 of Phase W. It logs `answer_multipath` at every eval and changes neither the tag nor the training stream. The existing seed-0 runs get the same rows from Phase R.
- If the first outcome above holds, Phase W as written tests a module the result argues against. Decide before launching it.

'''
sub("## Phase W: does the workspace add anything on top of the loop?", PHASE_R + "## Phase W: does the workspace add anything on top of the loop?")

sub("python train.py --report logs_v9\npython train.py --audit ckpt_v9/toy_dense_workspace_seed0_S8_L24_latest.pt --audit-out audit_v9.csv\n",
    "python train.py --report logs_v9\npython train.py --audit ckpt_v9/toy_dense_workspace_seed0_S8_L24_latest.pt --audit-out audit_v9.csv\n"
    "python train.py --rescore ckpt_v9/<tag>_latest.pt        # v9.2: per-example scoring of any finished run (Phase R)\n")

open(DST, "wb").write(t.encode("utf-8"))
print(f"{n_edits} edits applied; {DST}: {len(t.encode('utf-8'))} bytes, sha256 {hashlib.sha256(t.encode('utf-8')).hexdigest()}")
