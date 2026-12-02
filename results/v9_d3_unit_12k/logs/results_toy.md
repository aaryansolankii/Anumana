# Results (toy, harness v9)

Final evaluation of every run. One row per run (variant x lr x seed); seeds are never pooled. Cells: accuracy [Wilson 95%]. The `copy` row is the per-stratum copy-the-observed-value baseline (the floor; chance is 1/K). The `oracle ceiling` row is the accuracy of an oracle that reads only the model-input tokens, on the same examples: 1.000 when the task is identifiable, lower when it is not (no model can beat it in expectation).

## dense_flops

**answer**, eval N=12

| run | lr | seed | step | examples | all | nondesc | self | hop1 | hop2 | hop3plus |
|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.3566 | 1.0000 | 0.1861 | 0.1589 | 0.2429 | 0.1951 |
| oracle ceiling | | | | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| toy_dense_flops_seed0_L24_w-unit | 0.0003 | 0 | 11999 | 6144000 | 0.798 [0.775, 0.819] n=1258 | 0.925 [0.894, 0.947] n=398 | 1.000 [0.984, 1.000] n=231 | 0.654 [0.588, 0.715] n=214 | 0.591 [0.523, 0.655] n=210 | 0.688 [0.621, 0.747] n=205 |

**answer**, eval N=20

| run | lr | seed | step | examples | all | nondesc | self | hop1 | hop2 | hop3plus |
|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.3835 | 1.0000 | 0.2571 | 0.2277 | 0.1743 | 0.2584 |
| oracle ceiling | | | | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| toy_dense_flops_seed0_L24_w-unit | 0.0003 | 0 | 11999 | 6144000 | 0.284 [0.260, 0.309] n=1280 | 0.200 [0.165, 0.239] n=441 | 0.738 [0.675, 0.793] n=210 | 0.228 [0.175, 0.290] n=202 | 0.142 [0.102, 0.195] n=218 | 0.206 [0.157, 0.266] n=209 |

## Run outcomes

| run | exit | steps | examples | copy gate | CoT valid | steps to target | --gate |
|---|---|---|---|---|---|---|---|
| toy_dense_flops_seed0_L24_w-unit | completed | 12000 | 6144000 | pass nondesc 0.925 self 1.000 (>= 0.9) |  | {'self': 5000} |   |
