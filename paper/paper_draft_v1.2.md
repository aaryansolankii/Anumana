# Looped transformers can learn to count paths in in-context causal graphs (sometimes): an audited study

*Draft v1.2, 3 December 2026 (wording revision of v1.1; no number was recomputed). Workshop-style paper; author list to be completed.*

*Provenance. Every result below is computed by `paper_numbers.py` from files committed in the repository at `9b7507d` (state of `results/` and `verification/`: clean). The source file is named in an HTML comment after each paragraph or table. Accuracies are written as value [Wilson 95% interval], with counts (correct/total) where space allows. Seeds are never pooled.*

## 1. Abstract

We ask whether a transformer trained only on final answers can propagate a do()-intervention through a 12-variable causal graph over Z_5 given in its context. With unit edge weights the answer reduces exactly to z_y + P·(v − z_x) mod 5, where P is the number of directed paths from the intervened variable to the queried one. The identity holds on 5,013/5,013 evaluation examples, so the task is path counting mod 5.

<!-- source: results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv -->

Two audits came before any result reported here. A non-causal slot workspace let earlier models read the answer token: they followed a corrupted answer on 1,188/1,188 examples. Hidden edge weights then made the task unidentifiable, with a Bayes ceiling near 0.4 on every multi-hop stratum. All earlier results were withdrawn.

<!-- source: results/r3/logs/leak_audit_r3.csv; verification/bayes_ceiling_hidden.json for the ceiling -->

On the repaired task, one weight-tied looped transformer (22.6M parameters, seed 0) reaches 0.834 [0.812, 0.854] on a 1,215-query multi-path set on which assuming a single path scores 0.225. A 24-layer dense transformer (116M parameters, 1.18× the loop's FLOPs) reaches 0.334 [0.308, 0.361]; 437/490 of its errors on two-path queries are the one-path answer. The loop's accuracy lies between 0.814 and 0.886 for one to four paths and falls to 0.176 at seven or more, and 175/224 of its multi-path errors are off by one path, 99 under and 76 over, against 588 under and 58 over for the dense transformer.

<!-- source: results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv; results/v9_d3_unit_12k/logs/summary_toy.json; results/rescore_dense/rescore_v9.2/examples_toy_dense_flops_seed0_L24_w-unit.csv; results/v9_a1_looped_unit_12k/logs/summary_toy.json for the loop's parameter count -->

The result did not replicate across seeds: a second seed of the same looped model learned a solution close to the single-shift solution and scores 0.343 [0.317, 0.370], level with the dense model. Both arms fall to chance at N=8 and N=20 even on pure lookup queries, which points to the positional input format. A sum-preserving memory added to the loop scores 0.799 against 0.795 for its normalised control, a null. We report an existence result with its error structure. We claim no architectural advantage and no benefit from any workspace or memory module.

<!-- source: results/v93_loop_seed1/logs/eval_toy_looped_clean_seed1_w-unit.csv; results/v93_d2_sum/logs/eval_toy_looped_clean_sum_seed0_w-unit.csv; results/v93_d2_mean/logs/eval_toy_looped_clean_mean_seed0_w-unit.csv -->

## 2. Introduction

Weight-tied ("looped") transformers apply one block of layers several times. From-scratch looped models learn multi-hop tasks under a final-answer loss, and in some settings they beat untied models of the same effective depth in distribution [2610.24135], [2604.07822]. Whether weight tying is the cause is not settled: the one study that separates width from parameter count finds no tied advantage at constant width [2607.20594]. On the closest published task, modular arithmetic over an in-context computation graph, end-to-end recurrent and feed-forward transformers both fail beyond small graphs [2510.14095].

<!-- source: research_v10.md sections 2.1, 2.2 (artifact store); literature, not project results -->

This project began as an architecture study (CARMA, later renamed Anumana): a looped core with a slot workspace, a causal engine, a memory and metacognitive heads. Early runs appeared to show that arms carrying the workspace solved a do()-propagation task that dense transformers could not. Both halves of that picture were artefacts (Section 4). This paper reports what remained after the audits, using a plain loop (`looped_clean`), a FLOP-matched dense transformer (`dense_flops`) and the plain loop with one small memory module.

The paper makes four contributions.

1. **A reduction.** Under unit weights, do()-propagation over Z_5 is path counting mod 5. Strata defined by shortest path therefore do not measure difficulty, and a "single-shift" rule that never counts scores 0.690–0.818 on them (Section 3).
2. **Three audit tools and the cases they caught.** A three-input leak audit, a token-only oracle that yields the Bayes ceiling, and an exact causality probe (Section 4).
3. **An existence result with its error structure.** One looped transformer learned to count up to about four paths from final-answer supervision alone (Sections 5.1–5.3).
4. **Negative results at the same prominence.** A second seed that did not learn counting, chance-level accuracy at other graph sizes, and a null for a count-preserving memory (Sections 5.4–5.6). Section 5.7 separates what is established, what is preliminary and what is not claimed.

<!-- source: results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv -->

## 3. Task

**World.** Each example draws a fresh structural causal model, z_j = (Σ_{i ∈ pa(j)} w_ij·z_i + u_j) mod K, with K = 5 and N = 12 variables. Variables are in a fixed, disclosed topological order (edges only from lower to higher index). The edge count is uniform between 0 and 24, and the noise u_j is uniform on Z_K. Every batch is freshly sampled.

<!-- source: results/rescore_loop/rescore_v9.2.1/rescore_toy_looped_clean_seed0_w-unit.json; train.py, SCMWorld docstring (lines 647–694); run settings from results/rescore_loop/rescore_v9.2.1/rescore_toy_looped_clean_seed0_w-unit.json (saved_args) -->

**Query.** The model sees the edge list, the observed value of every variable, an intervention do(X = v) and a queried variable Y. It must output the value Y takes under the intervention with the noise held fixed. The noise is recovered exactly from the observed values, so the answer is deterministic.

**Input.** The sequence is `BOS GRAPH (VAR_i VAR_j)×24 OBS VAL_z0 … VAL_z11 DO VAR_x VAL_v QRY VAR_y ANS`, 69 tokens. Edges are shuffled and unused edge slots are PAD. Observed values carry no variable token; value j is identified only by its position. The answer is read from the logits at the final `ANS` position. Training uses cross-entropy at that position only, and the answer token is never part of the input.

<!-- source: results/v9_a1_looped_unit_12k/logs/summary_toy.json; train.py, SCMWorld layout (lines 662–665, 745–755); results/v9_a1_looped_unit_12k/logs/summary_toy.json (tokens_per_example) -->

**Reduction.** For linear mechanisms the answer is z_y + T_xy·(v − z_x) mod K, where T_xy sums, over directed paths from X to Y, the product of the weights on each path. With unit weights T_xy is the number of paths P. We checked answer = z_y + P·δ mod 5, with δ = v − z_x, on every example of the four fixed evaluation sets: it holds on 5,013/5,013, of which 3,128/3,128 are descendant queries. P reaches 19 and the longest path L reaches 8 edges in these sets. When δ = 0 the intervention is null and the answer equals the observed value for any P.

<!-- source: results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv -->

The reduction has three consequences for evaluation.

- **Hop strata are the wrong unit.** The harness stratifies queries by shortest path: non-descendant (`nondesc`, answer = observed value), `self` (Y = X, answer = v), `hop1`, `hop2` and `hop3+`. Only 47/214, 82/210 and 74/205 of the three hop strata have more than one path.
- **A single-shift baseline is required.** Answering z_y + δ for every descendant ignores multiplicity and is correct whenever P ≡ 1 mod 5. A model at that level has not shown path counting.
- **A dedicated multi-path set is required.** We use a fixed set of 1,215 queries with P ≥ 2 at N=12, balanced over the hop strata (406 / 407 / 402).

<!-- source: results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv -->

Copy and single-shift accuracies on both sets are given beside the model results in Table 2.

**Scope: unit weights only.** The general task writes each edge weight into the tokens, and the model must then multiply along paths. The only committed run on it with a mixed training stream is a dense arm that did not learn it: hop1 0.308 [0.250, 0.373], hop2 0.381 [0.318, 0.448], hop3+ 0.371 [0.308, 0.439] after 2,048,000 examples, against an oracle ceiling of 1.000. No looped model was trained with shown weights. Every result in Section 5 concerns the unit-weight special case.

<!-- source: results/v9_p0b/logs/eval_toy_dense_flops_seed0_L24.csv -->

## 4. Methods for not fooling ourselves

Three checks now run on every training job. Each exists because an earlier result was wrong.

### 4.1 The workspace leak and the three-input audit

**The artefact.** Up to harness v7 the slot workspace followed the Slot Attention pattern: each slot was an attention-weighted mean over all token positions, and the slots were broadcast back to every position. Evaluation was teacher-forced with the answer token in the input. Every arm containing the workspace could therefore read the answer it was scored on. The leak class is documented [2110.02488], [2106.01540], [2610.31522], a causal construction exists [2202.07765], and the shared-workspace paper itself notes that autoregressive use needs a per-position workspace [2103.01197].

<!-- source: methods_leak_note.md (repository), first section; literature notes from research_v10_bibliography.csv -->

**The audit.** Each trained checkpoint is evaluated three times on the same examples: with the true answer token, with the answer token replaced by a different value, and with it replaced by PAD. A causal model must score identically on all three. Table 1 gives the result for the round-3 checkpoints.

**Table 1. Three-input leak audit, N=12, all strata (n = 1,188).** "Follows" is the share of examples on which the model outputs the corrupted value.

| arm (checkpoint step) | true answer token | corrupted token | follows the corrupted value | PAD token |
|---|---|---|---|---|
| dense + workspace (6000) | 1.000 [0.997, 1.000] | 0.000 [0.000, 0.003] | 1.000 [0.997, 1.000] | 0.221 [0.199, 0.246] |
| looped core + workspace, engine ablated (6000) | 1.000 [0.997, 1.000] | 0.000 [0.000, 0.003] | 1.000 [0.997, 1.000] | 0.249 [0.225, 0.275] |
| dense, no workspace (30000) | 0.721 [0.695, 0.746] | 0.721 [0.695, 0.746] | 0.084 [0.070, 0.101] | 0.721 [0.695, 0.746] |
| looped, no workspace (6000) | 0.270 [0.246, 0.296] | 0.270 [0.246, 0.296] | 0.174 [0.154, 0.197] | 0.270 [0.246, 0.296] |

<!-- source: results/r3/logs/leak_audit_r3.csv -->

Both workspace arms were perfect with the true token, wrong on every example with a corrupted token, and near chance (0.2) with the token blanked. Both arms without the workspace were invariant. Every arm that had scored 1.00 was a leaking arm. (That round's set held 1,188 examples because its sampler stopped early; this was fixed with the leak.)

<!-- source: results/r3/logs/leak_audit_r3.csv; methods_leak_note.md, item 5 "Denominators", for the early-stopping explanation -->

**The fix and the probe.** Inputs are now truncated at the `ANS` cue. The workspace was rebuilt with a prefix-cumulative write so that position t reads only tokens at or before t. A causality probe perturbs every token after position p, for every p, and requires the logits at positions ≤ p to change by exactly 0.0 in fp32. It runs on noise-perturbed weights, since zero-initialised branches would hide a leak, and it is a hard error before step 0. All five runs in Section 5 record a probe value of 0.0.

<!-- source: results/v9_a1_looped_unit_12k/logs/summary_toy.json; train.py causality_probe docstring (lines 3091–3108) -->

### 4.2 Hidden weights, the Bayes ceiling and the token-only oracle

**The artefact.** Through harness v8 the generator drew each edge weight uniformly from {1, …, 4}, but the tokens listed edges without their weights. Uniform additive noise absorbs any weight, so the posterior over weights given the input equals the prior. The answer on every descendant query was therefore not a function of the input.

**The ceiling.** An oracle that sees only the model input can at best predict the posterior mode. Estimated by Monte Carlo with 256 weight draws per example, its accuracy at N=12 is hop1 0.390 [0.369, 0.412] (n=2024), hop2 0.396 [0.375, 0.417] (n=2019), hop3+ 0.404 [0.382, 0.425] (n=2002). Dense runs on the hidden-weight task sat at or below this level within sampling error. At learning rate 3e-4 after 3,072,000 examples the dense arm scored hop1 0.313 [0.255, 0.378], hop2 0.405 [0.341, 0.472], hop3+ 0.327 [0.266, 0.394]; at 1e-4 and 1e-3 its hop1 accuracy was 0.322 and 0.327. The earlier "dense fails at one hop" observation was the task's ceiling, and a workspace arm scoring 1.00 was exceeding it, which is possible only by reading the answer.

<!-- source: verification/bayes_ceiling_hidden.json; results/v8_1c/logs/eval_toy_dense_flops_seed0_lr0.0003_L24.csv; results/v8_1c/logs/eval_toy_dense_flops_seed0_lr0.0001_L24.csv; results/v8_1c/logs/eval_toy_dense_flops_seed0_lr0.001_L24.csv -->

**The guard.** A pure-Python solver receives the model-input token ids and nothing else. It must score exactly 1.000 on every stratum before step 0, or the run aborts. Its accuracy is logged beside every evaluation row and is 1.000 on every stratum of every run reported here. The check is cheap and task-agnostic: before training, score a solver that sees exactly what the model sees.

<!-- source: results/v9_a1_looped_unit_12k/logs/summary_toy.json; methods_leak_note.md, "Second artefact" section, for the mechanism and the Monte Carlo design -->

### 4.3 Checks and baselines carried by every run

- **Causality probe and oracle ceiling**, as above: exactly 0.0 and 1.000, or the run does not start.
- **Copy gate.** A run whose final accuracy on either lookup stratum (`nondesc`, `self`) is below 0.9 is flagged, and for the loop arms reported as a failed run, never as evidence about an architecture. All five runs pass. The two closest to the threshold are loop seed 1 and the dense arm, with `nondesc` at 0.910 and 0.925.
- **Copy and single-shift baselines**, computed on the same examples as every accuracy (Table 2).
- **Rescoring from checkpoints.** Path-count analyses reload a checkpoint and write one row per evaluation example. The rescore must reproduce the training run's final evaluation rows; it does so for 12/12 rows of the dense run and 10/12 rows of the loop run. The two differing loop rows are at N=20 and reflect a single example (N=20 all: 0.3008 vs 0.3016; N=20 self: 0.781 vs 0.7857); all N=12 rows are identical. The cause of that one difference was not investigated.
- **Per-pass readout controls** (Section 5.3): the last-pass readout must equal the model's answer (it does on every example; largest logit gap 2.9e-05), and an untrained model must read at chance.

<!-- source: results/rescore_loop/rescore_v9.2.1/rescore_toy_looped_clean_seed0_w-unit.json; results/v93_loop_seed1/logs/eval_toy_looped_clean_seed1_w-unit.csv; results/rescore_dense/rescore_v9.2/examples_toy_dense_flops_seed0_L24_w-unit.csv; results/rescore_dense/rescore_v9.2/rescore_toy_dense_flops_seed0_L24_w-unit.json -->

## 5. Results

### 5.1 Dense against looped at 6.1M examples

**Setup.** Both arms are built from the same primitives at width 512 and trained with the same settings: 12,000 steps at batch 512 (6,144,000 examples), peak learning rate 0.0003, weight decay 0.1, 300 warm-up steps, the same seed and a training stream rebalanced to about a quarter each of null, hop1, hop2 and hop3+ queries. The saved arguments of the two runs differ only in: arms, ckpt_dir, dense_layers, log_dir.

<!-- source: results/v9_a1_looped_unit_12k/logs/summary_toy.json; results/rescore_loop/rescore_v9.2.1/rescore_toy_looped_clean_seed0_w-unit.json; results/rescore_dense/rescore_v9.2/rescore_toy_dense_flops_seed0_L24_w-unit.json -->

- `looped_clean` (seed 0): 2 prelude blocks, a 4-block core applied R = 4 times, 2 coda blocks, so 20 block applications; 22,576,640 parameters; 7.98 GFLOP per example.
- `dense_flops`: 24 untied layers; 116,099,584 parameters (5.1× the loop); 9.42 GFLOP per example (1.18× the loop).

<!-- source: results/rescore_loop/rescore_v9.2.1/rescore_toy_looped_clean_seed0_w-unit.json; results/v9_a1_looped_unit_12k/logs/summary_toy.json; results/v9_d3_unit_12k/logs/summary_toy.json; carma/config.py carma_small (lines 348–356) for width and block counts; train.py --train-rebalance help (lines 4405–4407) -->

The two arms differ in five ways at once. The loop ties its core weights, wraps the loop branch in a sandwich RMSNorm, scales the branch by 1/R and adds a loop-index embedding. The dense arm also keeps mixture-of-experts feed-forward layers in every second layer, which `looped_clean` is built without. The comparison is between two recipes. It is not a test of weight tying.

<!-- source: train.py LoopedClean docstring (lines 2174–2195) and build_model (lines 2808–2824: use_moe False for clean loop arms only); carma/config.py lines 71–75; results/v9_a1_looped_unit_12k/logs/summary_toy.json (moe: False) and results/v9_d3_unit_12k/logs/summary_toy.json (causal_probe_dlogit_sparse_moe present) -->

**Table 2. Final accuracy at N=12, one seed per arm.**

| stratum | n | copy | single shift | dense_flops (116M) | looped_clean seed 0 (22.6M) |
|---|---|---|---|---|---|
| nondesc | 398 | 1.000 | 1.000 | 0.925 [0.894, 0.947] | 0.997 [0.986, 1.000] |
| self | 231 | 0.186 | 1.000 | 1.000 [0.984, 1.000] | 1.000 [0.984, 1.000] |
| hop1 | 214 | 0.159 | 0.818 | 0.654 [0.588, 0.715] | 0.785 [0.725, 0.835] |
| hop2 | 210 | 0.243 | 0.690 | 0.590 [0.523, 0.655] | 0.838 [0.782, 0.882] |
| hop3+ | 205 | 0.195 | 0.722 | 0.688 [0.621, 0.747] | 0.883 [0.832, 0.920] |
| multi-path set, all | 1,215 | 0.241 | 0.225 | 0.334 [0.308, 0.361] | 0.834 [0.812, 0.854] |
| multi-path set, P = 2 | 664 | 0.182 | 0.182 | 0.372 [0.336, 0.409] | 0.892 [0.866, 0.913] |
| multi-path set, P ≥ 3 | 551 | 0.312 | 0.276 | 0.289 [0.252, 0.328] | 0.764 [0.727, 0.798] |

<!-- source: results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv; results/rescore_dense/rescore_v9.2/examples_toy_dense_flops_seed0_L24_w-unit.csv -->

Three readings follow.

- **Between the two checkpoints.** The loop is ahead on every hop stratum, with non-overlapping intervals, at a fifth of the parameters and fewer FLOPs.
- **Against the single-shift rule.** The dense arm is below it on all three hop strata. The loop is below it on hop1 (0.785 against 0.818) and above it on hop2 and hop3+. On the standard set neither model can be said to count.
- **On the multi-path set.** The loop scores 0.834 [0.812, 0.854], far above single shift (0.225) and copy (0.241). The dense arm scores 0.334 [0.308, 0.361]. This set, not the hop strata, shows that the seed-0 loop counts and the dense run does not.

<!-- source: results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv; results/rescore_dense/rescore_v9.2/examples_toy_dense_flops_seed0_L24_w-unit.csv -->

The dense arm also answers only 368/398 pure lookups correctly, so it had not fully learned value retrieval at this budget.

<!-- source: results/rescore_dense/rescore_v9.2/examples_toy_dense_flops_seed0_L24_w-unit.csv -->

### 5.2 Rescore by path count and longest path

We pool the standard and multi-path N=12 sets, keep descendant queries with δ ≠ 0, and split by P and by longest path L (1,489 queries; both checkpoints are scored on identical examples).

<!-- source: results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv -->

**Table 3. Accuracy by number of directed paths P (N=12, descendants, δ ≠ 0).**

| P | n | dense_flops | looped_clean seed 0 |
|---|---|---|---|
| 1 | 342 | 0.760 [0.712, 0.802] | 0.822 [0.778, 0.859] |
| 2 | 640 | 0.234 [0.203, 0.269] | 0.886 [0.859, 0.908] |
| 3 | 241 | 0.100 [0.068, 0.144] | 0.834 [0.782, 0.876] |
| 4 | 102 | 0.010 [0.002, 0.053] | 0.814 [0.727, 0.877] |
| 5 | 56 | 0.000 [0.000, 0.064] | 0.607 [0.476, 0.724] |
| 6 | 40 | 0.250 [0.142, 0.402] | 0.650 [0.495, 0.779] |
| ≥ 7 | 68 | 0.221 [0.138, 0.333] | 0.176 [0.104, 0.284] |

<!-- source: results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv; results/rescore_dense/rescore_v9.2/examples_toy_dense_flops_seed0_L24_w-unit.csv -->

**Table 4. Accuracy by longest path L in edges (same queries).**

| L | n | dense_flops | looped_clean seed 0 |
|---|---|---|---|
| 1 | 140 | 0.686 [0.605, 0.757] | 0.779 [0.703, 0.839] |
| 2 | 347 | 0.392 [0.342, 0.444] | 0.865 [0.825, 0.897] |
| 3 | 466 | 0.303 [0.263, 0.346] | 0.876 [0.842, 0.902] |
| 4 | 355 | 0.175 [0.139, 0.218] | 0.814 [0.770, 0.851] |
| 5 | 138 | 0.138 [0.090, 0.205] | 0.623 [0.540, 0.700] |
| ≥ 6 | 43 | 0.140 [0.066, 0.273] | 0.279 [0.167, 0.427] |

<!-- source: results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv; results/rescore_dense/rescore_v9.2/examples_toy_dense_flops_seed0_L24_w-unit.csv -->

**The dense arm shifts once.** Its accuracy drops from 0.760 at one path to 0.234 at two. Because 5 is prime and δ ≠ 0, each answer implies a path count mod 5. Of the dense arm's 490 errors at P = 2, 437 imply a count of one (0.892 [0.861, 0.916]): it answers as if there were a single path. Over all multi-path queries its answer implies one path in 582/1,147 cases, against 78/1,147 for the loop. At P = 1, 67/82 of its errors are the copy answer, so it sometimes fails to treat a descendant as affected at all.

<!-- source: results/rescore_dense/rescore_v9.2/examples_toy_dense_flops_seed0_L24_w-unit.csv; results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv -->

**The loop counts to about four.** Its accuracy is 0.822, 0.886, 0.834 and 0.814 for one to four paths, then 0.607 and 0.650 for five and six, and 0.176 for seven or more, where the dense arm scores 0.221. Its errors are near misses: of 224 errors on multi-path queries, 175 are off by exactly one path (0.781 [0.723, 0.830]; a uniformly random wrong count would be off by one half the time), 99 under and 76 over. The dense arm's multi-path errors are also mostly off by one, 646 of 947 (0.682 [0.652, 0.711]), but 588 under and 58 over. The balance between under- and over-counting, not the off-by-one share, is what separates counting from shifting once. Three cautions apply.

<!-- source: results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv; results/rescore_dense/rescore_v9.2/examples_toy_dense_flops_seed0_L24_w-unit.csv -->

- The loop is not a clean counter at P = 1. It is wrong on 61 of 342 single-path descendant queries, on which the single-shift rule is right by construction; 23 of those errors answer two paths.
- Counts are defined only mod 5. At P = 5 the correct answer equals copy and at P = 6 it equals single shift, so those rows do not test counting to five or six. The cells above P = 4 are also small.
- Longest path and path count are correlated in these graphs. Table 4 shows a decline from L = 5, but it does not separate depth from multiplicity.

<!-- source: results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv -->

Two figures in the project's planning notes differ from the committed files. The notes give 0.89 for the loop at P = 1; that is the rescore's P = 1 stratum on the standard set, which also counts `self` queries (0.885 [0.855, 0.909]). They give the dense arm's P = 2 errors as 498; the files give 490.

<!-- source: results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv; results/rescore_dense/rescore_v9.2/examples_toy_dense_flops_seed0_L24_w-unit.csv; run_plan_v9.md lines 366–371 for the figures quoted in the planning notes -->

### 5.3 Per-pass readout

For the looped checkpoint we apply the coda and output head to the state after each of the four passes of the ordinary forward pass, and compare the readout with the correct answer.

**Table 5. Agreement of the per-pass readout with the correct answer, multi-path set, looped_clean seed 0.**

| stratum | n | pass 1 | pass 2 | pass 3 | pass 4 (= model output) |
|---|---|---|---|---|---|
| all | 1,215 | 0.607 [0.579, 0.634] | 0.719 [0.693, 0.743] | 0.794 [0.771, 0.816] | 0.834 [0.812, 0.854] |
| L = 2 | 266 | 0.688 [0.630, 0.741] | 0.808 [0.757, 0.851] | 0.876 [0.831, 0.910] | 0.883 [0.839, 0.917] |
| L = 3 | 397 | 0.650 [0.602, 0.695] | 0.758 [0.714, 0.798] | 0.839 [0.799, 0.872] | 0.884 [0.849, 0.912] |
| L = 4 | 366 | 0.566 [0.514, 0.615] | 0.697 [0.648, 0.742] | 0.784 [0.739, 0.823] | 0.839 [0.798, 0.873] |
| L ≥ 5 | 186 | 0.478 [0.408, 0.550] | 0.548 [0.477, 0.618] | 0.602 [0.530, 0.670] | 0.645 [0.574, 0.710] |
| all, untrained model | 1,215 | 0.199 [0.178, 0.223] | 0.203 [0.182, 0.227] | 0.209 [0.187, 0.233] | 0.210 [0.188, 0.234] |

<!-- source: results/rescore_loop/rescore_v9.2.1/passes_toy_looped_clean_seed0_w-unit.csv -->

The correct answer is already readable for 0.607 of multi-path queries after the first pass, and each later pass adds to it. The untrained control stays at chance. We find no sign of a one-edge-per-pass frontier. If pass k held the answer restricted to paths of at most k edges, the pass-1 readout on L = 3 queries would agree with the "paths of length 1" target; it agrees with that target on 0.224 [0.186, 0.268] and with the full answer on 0.650 [0.602, 0.695]. The pattern is refinement of a full answer; queries with longer paths start lower and, from L = 4, end lower. Published looped models show ordered progress across passes, but not at one step per pass [2610.24135], [2609.39892], and readouts are comparable only at pass boundaries [2507.02199†].

<!-- source: results/rescore_loop/rescore_v9.2.1/passes_toy_looped_clean_seed0_w-unit.csv -->

The readout uses a coda and head trained only on the final state. It is a lower bound on what earlier states contain, and decodability licenses no causal claim about mechanism.

### 5.4 Other graph sizes: N=8 and N=20

**Table 6. Accuracy of the N=12-trained checkpoints at N=8 and N=20, standard sets.**

| arm, N | nondesc (lookup) | self | hop1 | hop2 | hop3+ |
|---|---|---|---|---|---|
| looped_clean seed 0, N=8 | 0.201 [0.163, 0.245] | 0.988 [0.964, 0.996] | 0.219 [0.172, 0.275] | 0.209 [0.159, 0.268] | 0.203 [0.153, 0.264] |
| dense_flops, N=8 | 0.234 [0.193, 0.280] | 0.913 [0.870, 0.942] | 0.198 [0.153, 0.253] | 0.199 [0.151, 0.258] | 0.208 [0.158, 0.269] |
| looped_clean seed 0, N=20 | 0.206 [0.171, 0.247] | 0.786 [0.725, 0.836] | 0.198 [0.149, 0.258] | 0.225 [0.174, 0.285] | 0.196 [0.148, 0.255] |
| dense_flops, N=20 | 0.200 [0.165, 0.239] | 0.738 [0.675, 0.793] | 0.228 [0.175, 0.290] | 0.142 [0.102, 0.195] | 0.206 [0.156, 0.266] |

<!-- source: results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv; results/rescore_dense/rescore_v9.2/examples_toy_dense_flops_seed0_L24_w-unit.csv -->

Both arms are at or near chance (0.2) on every stratum that requires the observed value of Y, at both sizes. That includes `nondesc`, where the answer is that value and nothing else, and where the loop scores 0.997 and the dense arm 0.925 at N=12. The `self` stratum, whose answer v sits at a fixed distance from the `ANS` cue, survives at N=8.

<!-- source: results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv; results/rescore_dense/rescore_v9.2/examples_toy_dense_flops_seed0_L24_w-unit.csv -->

The failure is therefore in retrieving a value, before any counting. The input format explains it. Observed values are addressed by position only, and at a single training size every structural offset is constant. At N=8 the edge block and value block are both shorter (at most 16 edges against 24), so the distance from the cue to the value of variable j changes; at N=20 it changes again, and 493/629 of descendant queries also name a variable whose token was never seen in training. The `self` stratum at N=20 shows the second effect in isolation: the loop scores 0.992 [0.956, 0.999] when Y is one of the twelve trained variables and 0.476 [0.373, 0.582] otherwise. Both causes are documented failure conditions [2604.21632], [2405.17399], [2305.19466].

<!-- source: results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv; train.py SCMWorld offsets (lines 745–755) for the layout argument -->

The explanation fits the data and the layout, but no intervention has tested it. These runs say nothing about size generalisation of either architecture.

### 5.5 A second seed of the loop did not learn counting

**Table 7. Final accuracy at N=12 for all five runs.** P = 1 on the standard set includes `self` queries, as in the harness's own stratum. The rows for loop seed 1 and the two memory arms come from the final training-time evaluation; those checkpoints were not rescored, so their accuracies by longest path and with δ ≠ 0 are not available.

| run | multi-path, all (n = 1,215) | multi-path, P = 2 (n = 664) | multi-path, P ≥ 3 (n = 551) | standard, P = 1 (n = 657) | standard, P ≥ 2 pooled |
|---|---|---|---|---|---|
| looped_clean seed 0 | 0.834 [0.812, 0.854] | 0.892 [0.866, 0.913] | 0.764 [0.727, 0.798] | 0.889 [0.863, 0.911] | 104/113, 68/90 |
| looped_clean seed 1 | 0.343 [0.317, 0.370] | 0.398 [0.361, 0.435] | 0.278 [0.242, 0.317] | 0.985 [0.972, 0.992] | 36/113, 26/90 |
| looped_clean + sum memory, seed 0 | 0.799 [0.776, 0.821] | 0.907 [0.882, 0.926] | 0.670 [0.629, 0.708] | 0.991 [0.980, 0.996] | 106/113, 58/90 |
| looped_clean + mean memory, seed 0 | 0.795 [0.771, 0.817] | 0.896 [0.871, 0.917] | 0.673 [0.633, 0.711] | 0.988 [0.976, 0.994] | 107/113, 60/90 |
| dense_flops seed 0 | 0.334 [0.308, 0.361] | 0.372 [0.336, 0.409] | 0.289 [0.252, 0.328] | 0.872 [0.844, 0.896] | 38/113, 25/90 |

<!-- source: results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv; results/v93_loop_seed1/logs/eval_toy_looped_clean_seed1_w-unit.csv; results/v93_d2_sum/logs/eval_toy_looped_clean_sum_seed0_w-unit.csv; results/v93_d2_mean/logs/eval_toy_looped_clean_mean_seed0_w-unit.csv; results/rescore_dense/rescore_v9.2/examples_toy_dense_flops_seed0_L24_w-unit.csv -->

The last column gives correct/total for P = 2 and for P ≥ 3 on the standard set.

Seed 1 of `looped_clean`, with settings identical to seed 0, scores 0.343 [0.317, 0.370] on the multi-path set against 0.834 [0.812, 0.854] for seed 0. Its interval overlaps the dense arm's (0.334 [0.308, 0.361]). It learned a solution close to the single-shift solution: it is nearly perfect at P = 1 (0.985 [0.972, 0.992]) and its hop-stratum accuracies sit at the single-shift baseline (hop1 0.813, hop2 0.733, hop3+ 0.732, against 0.818, 0.690, 0.722). It is not exactly that solution. Its multi-path score is above the single-shift baseline, 0.343 [0.317, 0.370] against 0.225 [0.202, 0.249], and 0.398 [0.361, 0.435] against 0.182 [0.155, 0.213] at P = 2. Its implied path counts cannot be checked without a rescore of the checkpoint, which was not run. Its multi-path accuracy never exceeded 0.357 at any of 25 evaluations during training.

<!-- source: results/v93_loop_seed1/logs/eval_toy_looped_clean_seed1_w-unit.csv; results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv; results/rescore_dense/rescore_v9.2/examples_toy_dense_flops_seed0_L24_w-unit.csv -->

The loop-over-dense gap of Section 5.1 is therefore a gap between two checkpoints. With one dense seed and two loop seeds that disagree by 49 points, the data do not support a statement about the architectures. The two memory-arm runs also learned counting, but they share seed 0's initialisation of all loop parameters and its data stream, so they are not independent evidence about how often a loop learns it.

<!-- source: results/v93_loop_seed1/logs/eval_toy_looped_clean_seed1_w-unit.csv -->

### 5.6 The D2 null: a sum-preserving memory equals its normalised control

**Design.** A mean cannot represent a count, and a sum can [1810.00826], [2407.15160]. Experiment D2 adds one key-addressed memory to the loop, read once per pass, in two variants that differ in a single line: `sum` reads Σ_{j ≤ t} β_j (k_j·q_t) v_j at position t, and `mean` divides that read by Σ_j β_j |k_j·q_t|. The module adds 98,818 parameters (22,675,458 in total) and costs 8.04 GFLOP per example (1.0073× the loop). Both variants start as exactly the loop's function. The success criterion, fixed before the runs, was that the sum arm's interval lie above both the mean arm's and loop seed 0's.

<!-- source: results/v93_d2_sum/logs/summary_toy.json; train.py KeyMemory docstring (lines 2435–2456); run_plan_v9.md Phase D2, "Success criterion" (lines 446–459) -->

**Result.** On the multi-path set the sum arm scores 0.799 [0.776, 0.821] and the mean arm 0.795 [0.771, 0.817]. At P ≥ 3 they score 0.670 [0.629, 0.708] and 0.673 [0.633, 0.711]. The two are indistinguishable. This is the registered contrast, and it is a null.

<!-- source: results/v93_d2_sum/logs/eval_toy_looped_clean_sum_seed0_w-unit.csv; results/v93_d2_mean/logs/eval_toy_looped_clean_mean_seed0_w-unit.csv -->

Three further facts bound what the null means.

- **The registered cells were not computed.** The criterion names two cells (P ≥ 3 and L ≥ 5, both with δ ≠ 0) that need a checkpoint rescore, which was not run for these arms. The P ≥ 3 figure above includes δ = 0 queries. No L-stratified number exists for them.
- **Neither memory arm is above the plain loop where counting is hardest.** At P ≥ 3 on the multi-path set both are below loop seed 0 (0.764 [0.727, 0.798]), with non-overlapping intervals. On single-path queries both are above it (0.991 and 0.988 against 0.889). Loop seed 1 reaches the same P = 1 level (0.985) with no memory, and the plain loop's two seeds differ at P ≥ 3 by far more than the memory arms differ from seed 0 (0.764 against 0.278).
- **An observation we do not interpret.** On the whole standard set both memory arms score higher than either plain-loop seed: 0.961 [0.949, 0.970] and 0.963 [0.951, 0.972], against 0.917 [0.900, 0.931] for seed 0 and 0.851 [0.831, 0.870] for seed 1. Each memory arm is a single run that shares seed 0's initialisation and data stream, the module was not lesioned after training, and the plain loop's seeds differ from each other by more on the measure that matters here. This observation cannot be attributed to the memory and is not evidence that it helps.
- **Whether the memory was used is not recorded in the committed files.** The write and read magnitudes and the gate value are printed in the training log lines but are not columns of the committed CSVs. Both arms were still improving at the end of training (sum: 0.742 at step 10,000, 0.799 at the end; mean: 0.723, 0.795).

<!-- source: results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv; results/v93_d2_sum/logs/eval_toy_looped_clean_sum_seed0_w-unit.csv; results/v93_d2_mean/logs/eval_toy_looped_clean_mean_seed0_w-unit.csv; results/v93_loop_seed1/logs/eval_toy_looped_clean_seed1_w-unit.csv -->

### 5.7 What is established, what is preliminary, what is not claimed

**Established** (for the files at this commit):

1. Under unit weights the task is path counting mod 5 (5,013/5,013 examples).
2. The three-input audit detected answer leakage in every workspace arm of the earlier rounds, and the hidden-weight task had a Bayes ceiling near 0.4.
3. One looped checkpoint (22.6M parameters, final-answer supervision only) answers multi-path queries at 0.834 [0.812, 0.854] where single shift scores 0.225.
4. One dense checkpoint (116M parameters, same recipe) does not (0.334 [0.308, 0.361]); 437/490 of its two-path errors are the single-shift answer.
5. A second seed of the looped model does not either (0.343 [0.317, 0.370]). It learned a solution close to the single-shift solution, though above the single-shift baseline on the multi-path set (0.225 [0.202, 0.249]); its implied path counts cannot be checked without a rescore.
6. Neither checkpoint retrieves observed values at N=8 or N=20.
7. A sum read and a normalised read of the same memory are indistinguishable (overlapping intervals) on every stratum of both evaluation sets.

<!-- source: results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv; results/rescore_dense/rescore_v9.2/examples_toy_dense_flops_seed0_L24_w-unit.csv; results/v93_loop_seed1/logs/eval_toy_looped_clean_seed1_w-unit.csv; results/v93_d2_sum/logs/eval_toy_looped_clean_sum_seed0_w-unit.csv; results/v93_d2_mean/logs/eval_toy_looped_clean_mean_seed0_w-unit.csv -->

**Preliminary** (one checkpoint, small cells, or an untested explanation):

1. The loop "counts to about four": accuracy at or above 0.814 up to P = 4 and lower beyond. The cells for P ≥ 5 hold 56, 40 and 68 queries, and counts alias mod 5.
2. The loop's multi-path errors are mostly off by one path, 99 under and 76 over, against 588 under and 58 over for the dense arm.
3. The per-pass readout shows refinement of a full answer, not a per-edge frontier.
4. The positional input format explains the N=8 and N=20 failures.
5. How often a looped model learns counting under this recipe: one of two independent seeds did.

<!-- source: results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv; results/rescore_dense/rescore_v9.2/examples_toy_dense_flops_seed0_L24_w-unit.csv -->

**Not claimed:**

1. That looped transformers are better than dense transformers at this task. One dense seed at one learning rate was run, and one of two loop seeds matches it.
2. That weight tying causes anything. The arms differ in five ways and no untied control was run.
3. That the workspace or any memory module of the Anumana architecture helps. The earlier evidence for the workspace was a leak, the causal workspace inside the loop was not run, and the memory experiment is a null.
4. That either model generalises across graph size.
5. That a dense transformer cannot learn the task: there is no learning-rate sweep, no longer run and no chain-of-thought arm.
6. Anything about weighted edges, or about counterfactual reasoning beyond this linear, fully observed special case.

## 6. Related work

**Looped transformers on multi-step tasks.** Weight-tied depth recurrence dates from the Universal Transformer [1807.03819]. From-scratch looped models learn permutation traversal [2610.24135], multi-hop fact composition [2604.07822], mask-supplied graph reachability [2603.21676] and group word problems [2607.20594] under a final-answer loss. The best-documented benefit is extrapolation by running more iterations [2409.15647]; in distribution a fixed-depth control often matches the loop [2502.17416], [2611.29171]. Our loop's learned loop-index table rules out extra iterations, so we measured the less-documented in-distribution difference.

**Tied against untied.** A tied loop beating an untied model of equal effective depth is published: 5 of 5 seeds against 0 of 5 at learning rate 1e-3 in [2610.24135], and recurrent above vanilla models at equal effective depth in [2604.07822]. Attribution to tying is weak. In [2610.24135] the gap shrinks to 5/5 against 4/5 at 3e-4, and only the loop had zero-initialised output projections. The tying ladder of [2607.20594] finds the untied model no worse at constant width; tied parameters need their own residual scaling and learning rate [2606.18524]; for language modelling one recurrence is worth less than one untied layer [2604.21106]; and a recent survey concludes that gains at fixed parameter count need not carry over to fixed depth [2611.35712]. Dense transformers do learn in-context graph search at this scale with a balanced generator and far more data [2412.04703]. Our seed result fits this picture: the gap we saw is at most an optimisation difference under one recipe.

<!-- source: research_v10.md section 2.2 for the seed counts and learning rates quoted from 2610.24135; literature values, not project results -->

**The task.** Modular arithmetic over an in-context computation graph is studied in [2510.14095], where end-to-end recurrent and feed-forward models both fail beyond small graphs and chain of thought succeeds; with addition only and unit weights that task contains ours. Dense models with chain of thought solve related value propagation almost perfectly [2407.20311], so a chain-of-thought arm is the control most likely to overturn a "dense cannot" reading. In-context counterfactual prediction has been studied for a two-variable model [2506.05188], and interventional sampling given a graph in [2410.06128]. We found no paper that isolates path multiplicity mod p as an in-context target or stratifies errors by it. The search relied on OpenAlex and arXiv abstract pages, so that statement is provisional.

**Counting and learnability.** Sum aggregation is injective on multisets and mean aggregation is not [1810.00826]; softmax attention averages, so counting needs extra structure [2407.15160]. Transformers can represent adjacency powers [2510.19753], [2503.01805], looped transformers can evaluate a computation graph in loops proportional to its depth [2505.19245] and simulate graph algorithms [2402.01107], and 24 layers exceed what 12-node graphs require [2412.02975]. These are statements about representation; our dense arm's failure concerns what was learned at this budget. A dense model taking a degree shortcut on reachability is reported in [2609.35643]. For untied models, multi-hop data alone is statistically hard and mixed-difficulty data helps [2505.23683†], and gradients under final-answer supervision decay with distance from the output [2605.18820†].

**Memories and size generalisation.** The causal slot write built as the leak fix is the causal form of bounded-memory attention [2110.02488], whose no-forgetting and primacy defects are listed in [2409.07146]; a four-pass looped language model with gated prefix slots exists [2610.22796]. For size generalisation, published practice draws identifiers from a pool larger than the test size, tags values with identifiers and trains over a range of sizes [2310.16028], [2405.20671], [2405.17399], [2510.14095]. Out-of-distribution seed spread is reported to be about ten times larger for looped than for dense models [2606.29983].

<!-- source: research_v10.md sections 2–5 and research_v10_bibliography.csv (artifact store) for every statement in this section; literature, not project results -->

## 7. Limitations

- **Seeds.** One seed for the dense arm and each memory arm; two for the plain loop, and they disagree. Wilson intervals describe the sampling of evaluation queries for one checkpoint, never seed variance.
- **A single learning rate** (0.0003) and schedule for every run. The closest published loop-over-dense gap shrinks when the untied model's learning rate is tuned [2610.24135].
- **No untied-loop control.** Five differences separate the arms (Section 5.1).
- **Training budget.** 6,144,000 examples. The memory arms were still improving, and published dense successes on graph search used far more data [2412.04703].
- **D2 placement.** The memory sits inside the loop branch before N_post, a per-token RMS normalisation of the whole branch. A count carried by the magnitude of the summed read survives only relative to the rest of the branch, so the null says more about this placement than about sum memories in general. A placement after N_post was not run.
- **Missing rescores.** Loop seed 1 and the memory arms have only training-time evaluation rows; the registered D2 cells and all per-L numbers for them are unavailable. The dense checkpoint was rescored with harness v9.2 and the loop with v9.2.1 (stricter readout controls, same examples).
- **Analysis choices.** Tables 3 and 4 pool two differently sampled sets (per-set values are in `paper_numbers.csv`). Both checkpoints are scored on identical examples, but no paired test was run. Each evaluation set has one fixed seed, and the cells above P = 4 and L = 5 are small.
- **Mechanism.** The per-pass readout is a lens through a head trained on the final state. No probe or interchange intervention was run, and the dense arm has no layer-wise readout.
- **Scope.** Unit weights, linear mechanisms, full observation, disclosed topological order, N = 12.
- **Literature.** Most of the 270-work bibliography was read at abstract level; the reference list marks the reading depth of each cited work.

<!-- source: results/v9_a1_looped_unit_12k/logs/summary_toy.json -->

## 8. Planned work

1. **Seed sweep.** At least five seeds each of `looped_clean` and `dense_flops` under the present recipe, scored on the multi-path set, reporting the fraction of seeds that learn counting.
2. **Per-arm learning rate.** A small sweep for each arm, with each arm compared at its own best rate.
3. **Untied control.** R separate copies of the core in the `looped_clean` recipe (same sandwich norm, 1/R scale, loop embedding and initialisation), and a dense arm without mixture-of-experts layers, so that tying is the only difference in one comparison.
4. **Rescore the remaining checkpoints** (loop seed 1 and both memory arms) so that the registered D2 cells and the per-L tables exist for every run.
5. **Clean out-of-distribution protocol.** Variable identifiers drawn from a pool of at least 20, observed values written as variable–value pairs, training over a range of N ending at 12, tests at N = 16 and 20, with lookup strata as the first sanity check and at least five seeds.
6. **Longer dense training and a chain-of-thought arm**, before any wording of the form "dense cannot".

## Reproducibility

- Code and results: repository at commit `9b7507d`. Run files are under `results/`; audit and budget files under `verification/`.
- Numbers: `python paper_numbers.py <repo_root>` reads the committed files and writes `paper_numbers.csv`, one row per quantity with its count, denominator, Wilson interval, source file and row selector. No model is run.
- Evaluation sets: standard sets from evaluation seed 12345 with at least 200 examples per stratum; the multi-path set has its own seed. Both rescored checkpoints are scored on identical examples.

<!-- source: results/rescore_loop/rescore_v9.2.1/rescore_toy_looped_clean_seed0_w-unit.json -->

## References

Each entry is a row of the project bibliography (`research_v10_bibliography.csv`), whose records the literature lanes verified against arXiv abstract pages (`research_v10.md`, Section 7). Titles and years are taken from it. It does not store author lists; authors are to be added from arXiv before submission. Reading depth: **F** = targeted sections of the full text were read; **A** = abstract level only. † = this entry was first found through arXiv's search page, a path that arXiv's robots.txt disallows for automated clients; it was re-found on 2 December 2026 through allowed routes only, and the routes that held are listed with the entry.

- [1807.03819] *Universal Transformers* (2018). arXiv:1807.03819. Reading depth: A.
- [1810.00826] *How Powerful are Graph Neural Networks?* (2018). arXiv:1810.00826. Reading depth: F.
- [2103.01197] *Coordination Among Neural Modules Through a Shared Global Workspace* (2021). arXiv:2103.01197. Reading depth: A.
- [2106.01540] *Luna: Linear Unified Nested Attention* (2021). arXiv:2106.01540. Reading depth: A.
- [2110.02488] *ABC: Attention with Bounded-memory Control* (2021). arXiv:2110.02488. Reading depth: F.
- [2202.07765] *General-purpose, long-context autoregressive modeling with Perceiver AR* (2022). arXiv:2202.07765. Reading depth: A.
- [2305.19466] *The Impact of Positional Encoding on Length Generalization in Transformers* (2023). arXiv:2305.19466. Reading depth: F.
- [2310.16028] *What Algorithms can Transformers Learn? A Study in Length Generalization* (2023). arXiv:2310.16028. Reading depth: F.
- [2402.01107] *Simulation of Graph Algorithms with Looped Transformers* (2024). arXiv:2402.01107. Reading depth: A.
- [2405.17399] *Transformers Can Do Arithmetic with the Right Embeddings* (2024). arXiv:2405.17399. Reading depth: F.
- [2405.20671] *Position Coupling: Improving Length Generalization of Arithmetic Transformers Using Task Structure* (2024). arXiv:2405.20671. Reading depth: F.
- [2407.15160] *When Can Transformers Count to n?* (2024). arXiv:2407.15160. Reading depth: F.
- [2407.20311] *Physics of Language Models: Part 2.1, Grade-School Math and the Hidden Reasoning Process* (2024). arXiv:2407.20311. Reading depth: F.
- [2409.07146] *Gated Slot Attention for Efficient Linear-Time Sequence Modeling* (2024). arXiv:2409.07146. Reading depth: F.
- [2409.15647] *Looped Transformers for Length Generalization* (2024). arXiv:2409.15647. Reading depth: A.
- [2410.06128] *Amortized Inference of Causal Models via Conditional Fixed-Point Iterations* (2024). arXiv:2410.06128. Reading depth: F.
- [2412.02975] *Theoretical limitations of multi-layer Transformer* (2024). arXiv:2412.02975. Reading depth: A.
- [2412.04703] *Transformers Struggle to Learn to Search* (2024). arXiv:2412.04703. Reading depth: A.
- [2502.17416] *Reasoning with Latent Thoughts: On the Power of Looped Transformers* (2025). arXiv:2502.17416. Reading depth: F.
- [2503.01805] *Depth-Width tradeoffs in Algorithmic Reasoning of Graph Tasks with Transformers* (2025). arXiv:2503.01805. Reading depth: A.
- [2505.19245] *To CoT or To Loop? A Formal Comparison Between Chain-of-Thought and Looped Transformers* (2025). arXiv:2505.19245. Reading depth: F.
- [2505.23683†] *Learning Compositional Functions with Transformers from Easy-to-Hard Data* (2025). arXiv:2505.23683. Reading depth: F. † Re-found via: OpenAlex lookup, OpenAlex topical search, arXiv abstract page.
- [2506.05188] *Counterfactual reasoning: an analysis of in-context emergence* (2025). arXiv:2506.05188. Reading depth: F.
- [2507.02199†] *Latent Chain-of-Thought? Decoding the Depth-Recurrent Transformer* (2025). arXiv:2507.02199. Reading depth: F. † Re-found via: arXiv abstract page.
- [2510.14095] *Unlocking Out-of-Distribution Generalization in Transformers via Recursive Latent Space Reasoning* (2025). arXiv:2510.14095. Reading depth: F.
- [2510.19753] *Transformers Provably Learn Algorithmic Solutions for Graph Connectivity, But Only with the Right Data* (2025). arXiv:2510.19753. Reading depth: A.
- [2603.21676] *Thinking Deeper, Not Longer: Memory-Efficient Latent Chain-of-Thought with Depth-Recurrent Transformers for Compositional Generalization* (2026). arXiv:2603.21676. Reading depth: F.
- [2604.07822] *Loop, Think, & Generalize: Implicit Reasoning in Recurrent-Depth Transformers* (2026). arXiv:2604.07822. Reading depth: F.
- [2604.21106] *How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models* (2026). arXiv:2604.21106. Reading depth: A.
- [2604.21632] *To See the Unseen: on the Generalization Ability of Transformers in Symbolic Reasoning* (2026). arXiv:2604.21632. Reading depth: F.
- [2605.18820†] *Emergence of Frontier Superposition: Möbius attractor and Cascade Supervision* (2026). arXiv:2605.18820. Reading depth: A. † Re-found via: OpenAlex lookup, OpenAlex topical search, arXiv abstract page.
- [2606.18524] *Loop-μP: Residual Scaling and Hyperparameter Transfer in Looped Transformers* (2026). arXiv:2606.18524. Reading depth: A.
- [2606.29983] *Stabilizing Extrapolation in Looped Transformers via Learned Stochastic Stopping* (2026). arXiv:2606.29983. Reading depth: F.
- [2607.20594] *When Does Recurrence Become an Algorithm? Convergence Selection in Weight-Tied Looped Transformers* (2026). arXiv:2607.20594. Reading depth: F.
- [2609.35643] *Not All Thinking is Created Equal: Latent Reasoning Discovers a Recurrent Search Algorithm for Depth Generalization* (2026). arXiv:2609.35643. Reading depth: F.
- [2609.39892] *Shared Weights, Selected Computations: How Looped Transformers Route What Each Loop Does* (2026). arXiv:2609.39892. Reading depth: A.
- [2610.22796] *Causal Latent Workspaces for Looped Transformers* (2026). arXiv:2610.22796. Reading depth: A.
- [2610.24135] *Inside the Loop: A Mechanistic Study of Looped Transformers on Permutation Traversal* (2026). arXiv:2610.24135. Reading depth: F.
- [2610.31522] *Beyond Causal Masks: Auditing and Localizing Hidden Future-Token Leakage in Adaptive Sequence Models* (2026). arXiv:2610.31522. Reading depth: A.
- [2611.29171] *What Makes Recurrence Generalize Across Lengths?* (2026). arXiv:2611.29171. Reading depth: A.
- [2611.35712] *Looped Transformers: Architecture, Training, and Inference* (2026). arXiv:2611.35712. Reading depth: F.
