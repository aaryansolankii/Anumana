# Results (toy, harness v9)

Final evaluation of every run. One row per run (variant x lr x seed); seeds are never pooled. Cells: accuracy [Wilson 95%]. The `copy` row is the per-stratum copy-the-observed-value baseline (the floor; chance is 1/K). The `oracle ceiling` row is the accuracy of an oracle that reads only the model-input tokens, on the same examples: 1.000 when the task is identifiable, lower when it is not (no model can beat it in expectation).

## dense_flops

**answer**, eval N=12

| run | lr | seed | step | examples | all | nondesc | self | hop1 | hop2 | hop3plus |
|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.3934 | 1.0000 | 0.2078 | 0.2009 | 0.3095 | 0.2488 |
| oracle ceiling | | | | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| toy_dense_flops_seed0_only-hop1_L24 | 0.0003 | 0 | 3999 | 2048000 | 0.244 [0.221, 0.269] n=1258 | 0.231 [0.192, 0.275] n=398 | 0.264 [0.211, 0.324] n=231 | 0.262 [0.207, 0.324] n=214 | 0.290 [0.233, 0.355] n=210 | 0.180 [0.134, 0.239] n=205 |

**answer**, eval N=20

| run | lr | seed | step | examples | all | nondesc | self | hop1 | hop2 | hop3plus |
|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.4021 | 1.0000 | 0.2762 | 0.2129 | 0.2202 | 0.3014 |
| oracle ceiling | | | | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| toy_dense_flops_seed0_only-hop1_L24 | 0.0003 | 0 | 3999 | 2048000 | 0.231 [0.209, 0.255] n=1280 | 0.261 [0.222, 0.304] n=441 | 0.233 [0.181, 0.295] n=210 | 0.223 [0.171, 0.285] n=202 | 0.202 [0.154, 0.260] n=218 | 0.206 [0.157, 0.266] n=209 |

## Run outcomes

| run | exit | steps | examples | copy gate | CoT valid | steps to target | --gate |
|---|---|---|---|---|---|---|---|
| toy_dense_flops_seed0_only-hop1_L24 | completed | 4000 | 2048000 | FAILED nondesc 0.231 self 0.264 (>= 0.9) |  | {} |   |
