# Findings

*Status at commit `9b7507d`, 2 December 2026. Full account: `paper_draft_v1.2.md`. Every number is computed from committed files by `paper_numbers.py` (sources in `paper_numbers.csv`). Accuracies are value [Wilson 95% interval]; seeds are never pooled.*

## The task

A transformer reads a causal graph over 12 variables in Z_5, their observed values, an intervention do(X = v) and a query variable Y, and outputs Y's value under the intervention. With unit edge weights the answer is exactly z_y + P·(v − z_x) mod 5, with P the number of directed paths from X to Y (5,013/5,013 evaluation examples). The task is path counting mod 5. Answering as if P = 1 ("single shift") scores 0.818 / 0.690 / 0.722 on the usual hop strata, so results are read on a multi-path set (n = 1,215, single shift 0.225).

<!-- source: results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv -->

## Two audits that withdrew all earlier results

- **Answer leak.** The original slot workspace was not causally masked. Trained workspace arms followed a corrupted answer token on 1,188/1,188 examples and fell to 0.221 with the token blanked.
- **Unidentifiable task.** Edge weights were sampled but never shown. The Bayes ceiling was 0.390 [0.369, 0.412] (n=2024) on hop1, and earlier dense runs sat at or below it.

<!-- source: results/r3/logs/leak_audit_r3.csv; verification/bayes_ceiling_hidden.json -->

Every run now passes an exact causality probe, a token-only oracle and a copy gate.

## Results (unit weights, N=12, 6.1M training examples, one learning rate)

| run | parameters | multi-path accuracy |
|---|---|---|
| looped_clean, seed 0 | 22,576,640 | 0.834 [0.812, 0.854] |
| looped_clean, seed 1 | 22,576,640 | 0.343 [0.317, 0.370] |
| dense_flops, 24 layers, seed 0 | 116,099,584 | 0.334 [0.308, 0.361] |
| looped_clean + sum memory, seed 0 | 22,675,458 | 0.799 [0.776, 0.821] |
| looped_clean + mean memory, seed 0 | 22,675,458 | 0.795 [0.771, 0.817] |

<!-- source: results/v9_a1_looped_unit_12k/logs/summary_toy.json; results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv; results/v93_loop_seed1/logs/summary_toy.json; results/v93_loop_seed1/logs/eval_toy_looped_clean_seed1_w-unit.csv; results/v9_d3_unit_12k/logs/summary_toy.json; results/rescore_dense/rescore_v9.2/examples_toy_dense_flops_seed0_L24_w-unit.csv; results/v93_d2_sum/logs/summary_toy.json; results/v93_d2_sum/logs/eval_toy_looped_clean_sum_seed0_w-unit.csv; results/v93_d2_mean/logs/summary_toy.json; results/v93_d2_mean/logs/eval_toy_looped_clean_mean_seed0_w-unit.csv -->

1. **One looped transformer learned to count paths.** Seed 0 is at 0.814–0.886 for one to four paths and 0.176 at seven or more; 175/224 of its multi-path errors are off by one, 99 under and 76 over, against 588 under and 58 over for the dense run.
2. **The dense run did not.** It answers two-path queries as one-path queries in 437/490 of its errors there.
3. **A second loop seed did not either.** Seed 1 learned a solution close to the single-shift solution and is level with the dense run. The loop-over-dense gap is a gap between two checkpoints.
4. **Per-pass readout** of seed 0: the answer is readable for 0.607 of multi-path queries after pass 1 and 0.834 after pass 4 (untrained control 0.210), with no one-edge-per-pass pattern.
5. **N=8 and N=20 are uninterpretable.** Both arms are at chance even on pure lookup (loop: 0.201 at N=8, 0.206 at N=20), because observed values are addressed by position only.
6. **Memory null (D2).** A sum-preserving read and its normalised control score the same.

<!-- source: results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv; results/rescore_dense/rescore_v9.2/examples_toy_dense_flops_seed0_L24_w-unit.csv; results/rescore_loop/rescore_v9.2.1/passes_toy_looped_clean_seed0_w-unit.csv -->

## Not claimed

- That looped transformers beat dense transformers here: one dense seed, one learning rate, and one of two loop seeds matches it.
- That weight tying causes anything: the arms differ in five ways (tying, sandwich norm, 1/R scale, loop embedding, mixture-of-experts layers in the dense arm only), with no untied control.
- That the workspace or any memory module of Anumana helps.
- That either model generalises across graph size, or that dense "cannot" learn the task.

## Known gaps

One or two seeds per arm; a single learning rate; no untied control; the D2 arms and loop seed 1 were not rescored (no per-L or δ ≠ 0 numbers); the D2 memory sits before a per-token normalisation that can wash out a count carried by magnitude. Planned: seed sweep, per-arm learning rates, untied control, clean out-of-distribution protocol.

## Files

`results/rescore_loop/`, `results/rescore_dense/` (per-example rescoring of the two seed-0 checkpoints); `results/v93_loop_seed1/`, `results/v93_d2_sum/`, `results/v93_d2_mean/` (training logs with multi-path rows); `results/r3/logs/leak_audit_r3.csv` and `methods_leak_note.md` (the audits).
