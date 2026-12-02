# Results (toy, harness v9)

Final evaluation of every run. One row per run (variant x lr x seed); seeds are never pooled. Cells: accuracy [Wilson 95%]. The `copy` row is the per-stratum copy-the-observed-value baseline (the floor; chance is 1/K). The `oracle ceiling` row is the accuracy of an oracle that reads only the model-input tokens, on the same examples: 1.000 when the task is identifiable, lower when it is not (no model can beat it in expectation).

## dense_flops

**answer**, eval N=12

| run | lr | seed | step | examples | all | nondesc | self | hop1 | hop2 | hop3plus |
|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.3934 | 1.0000 | 0.2078 | 0.2009 | 0.3095 | 0.2488 |
| oracle ceiling | | | | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| toy_dense_flops_seed0_L24 | 0.0003 | 0 | 3999 | 2048000 | 0.637 [0.611, 0.664] n=1258 | 0.877 [0.841, 0.906] n=398 | 1.000 [0.984, 1.000] n=231 | 0.308 [0.250, 0.373] n=214 | 0.381 [0.318, 0.448] n=210 | 0.371 [0.308, 0.439] n=205 |

**answer**, eval N=20

| run | lr | seed | step | examples | all | nondesc | self | hop1 | hop2 | hop3plus |
|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.4021 | 1.0000 | 0.2762 | 0.2129 | 0.2202 | 0.3014 |
| oracle ceiling | | | | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| toy_dense_flops_seed0_L24 | 0.0003 | 0 | 3999 | 2048000 | 0.341 [0.315, 0.367] n=1280 | 0.229 [0.192, 0.271] n=441 | 0.914 [0.869, 0.945] n=210 | 0.233 [0.180, 0.296] n=202 | 0.225 [0.174, 0.285] n=218 | 0.225 [0.173, 0.286] n=209 |

## Run outcomes

| run | exit | steps | examples | copy gate | CoT valid | steps to target | --gate |
|---|---|---|---|---|---|---|---|
| toy_dense_flops_seed0_L24 | converged_flat | 4000 | 2048000 | FAILED nondesc 0.877 self 1.000 (>= 0.9) |  | {'self': 2400} |   |
