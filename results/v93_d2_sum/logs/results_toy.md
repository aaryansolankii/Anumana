# Results (toy, harness v9.3; rows written by v9 / v9.1 / v9.2 / v9.2.1 / v9.3)

Final evaluation of every run. One row per run (variant x lr x seed); seeds are never pooled. Cells: accuracy [Wilson 95%]. The `copy` row is the per-stratum copy-the-observed-value baseline (the floor; chance is 1/K). The `single shift` row (v9.2 rows only) is the accuracy of answering z_y + (v - z_x) for every descendant, which ignores path multiplicity: a model at that level has not shown path counting. The `oracle ceiling` row is the accuracy of an oracle that reads only the model-input tokens, on the same examples: 1.000 when the task is identifiable, lower when it is not (no model can beat it in expectation).

## looped_clean_sum

**answer**, eval N=12, loops=4

| run | lr | seed | step | examples | all | nondesc | self | hop1 | hop2 | hop3plus | P=0 | P=1 | P=2 | P>=3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.3566 | 1.0000 | 0.1861 | 0.1589 | 0.2429 | 0.1951 | 1.0000 | 0.1933 | 0.1416 | 0.2778 |
| single shift | | | | | 0.8720 | 1.0000 | 1.0000 | 0.8178 | 0.6905 | 0.7220 | 1.0000 | 1.0000 | 0.1416 | 0.2889 |
| oracle ceiling | | | | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| toy_looped_clean_sum_seed0_w-unit | 0.0003 | 0 | 11999 | 6144000 | 0.961 [0.949, 0.970] n=1258 | 0.990 [0.974, 0.996] n=398 | 1.000 [0.984, 1.000] n=231 | 0.977 [0.947, 0.990] n=214 | 0.914 [0.869, 0.945] n=210 | 0.893 [0.843, 0.928] n=205 | 0.990 [0.974, 0.996] n=398 | 0.991 [0.980, 0.996] n=657 | 0.938 [0.878, 0.970] n=113 | 0.644 [0.541, 0.736] n=90 |

**answer_multipath**, eval N=12, loops=4

| run | lr | seed | step | examples | all | hop1 | hop2 | hop3plus | P=2 | P>=3 |
|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.2410 | 0.2438 | 0.2801 | 0.1990 | 0.1822 | 0.3122 |
| single shift | | | | | 0.2247 | 0.2414 | 0.2457 | 0.1866 | 0.1822 | 0.2759 |
| oracle ceiling | | | | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| toy_looped_clean_sum_seed0_w-unit | 0.0003 | 0 | 11999 | 6144000 | 0.799 [0.776, 0.821] n=1215 | 0.862 [0.825, 0.892] n=406 | 0.771 [0.728, 0.810] n=407 | 0.764 [0.720, 0.803] n=402 | 0.907 [0.882, 0.926] n=664 | 0.670 [0.629, 0.708] n=551 |

**answer**, eval N=20, loops=4

| run | lr | seed | step | examples | all | nondesc | self | hop1 | hop2 | hop3plus | P=0 | P=1 | P=2 | P>=3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.3835 | 1.0000 | 0.2571 | 0.2277 | 0.1743 | 0.2584 | 1.0000 | 0.2248 | 0.1776 | 0.3333 |
| single shift | | | | | 0.8875 | 1.0000 | 1.0000 | 0.8317 | 0.7064 | 0.7799 | 1.0000 | 1.0000 | 0.1776 | 0.2821 |
| oracle ceiling | | | | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| toy_looped_clean_sum_seed0_w-unit | 0.0003 | 0 | 11999 | 6144000 | 0.306 [0.282, 0.332] n=1280 | 0.181 [0.148, 0.220] n=441 | 0.900 [0.852, 0.934] n=210 | 0.183 [0.136, 0.242] n=202 | 0.220 [0.170, 0.280] n=218 | 0.182 [0.135, 0.240] n=209 | 0.181 [0.148, 0.220] n=441 | 0.422 [0.385, 0.460] n=654 | 0.159 [0.102, 0.240] n=107 | 0.244 [0.162, 0.349] n=78 |

## Run outcomes

| run | exit | steps | examples | copy gate | CoT valid | steps to target | --gate |
|---|---|---|---|---|---|---|---|
| toy_looped_clean_sum_seed0_w-unit | completed | 12000 | 6144000 | pass nondesc 0.990 self 1.000 (>= 0.9) |  | {'self': 2000} |   |
