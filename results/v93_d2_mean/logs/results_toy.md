# Results (toy, harness v9.3; rows written by v9 / v9.1 / v9.2 / v9.2.1 / v9.3)

Final evaluation of every run. One row per run (variant x lr x seed); seeds are never pooled. Cells: accuracy [Wilson 95%]. The `copy` row is the per-stratum copy-the-observed-value baseline (the floor; chance is 1/K). The `single shift` row (v9.2 rows only) is the accuracy of answering z_y + (v - z_x) for every descendant, which ignores path multiplicity: a model at that level has not shown path counting. The `oracle ceiling` row is the accuracy of an oracle that reads only the model-input tokens, on the same examples: 1.000 when the task is identifiable, lower when it is not (no model can beat it in expectation).

## looped_clean_mean

**answer**, eval N=12, loops=4

| run | lr | seed | step | examples | all | nondesc | self | hop1 | hop2 | hop3plus | P=0 | P=1 | P=2 | P>=3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.3566 | 1.0000 | 0.1861 | 0.1589 | 0.2429 | 0.1951 | 1.0000 | 0.1933 | 0.1416 | 0.2778 |
| single shift | | | | | 0.8720 | 1.0000 | 1.0000 | 0.8178 | 0.6905 | 0.7220 | 1.0000 | 1.0000 | 0.1416 | 0.2889 |
| oracle ceiling | | | | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| toy_looped_clean_mean_seed0_w-unit | 0.0003 | 0 | 11999 | 6144000 | 0.963 [0.951, 0.972] n=1258 | 0.993 [0.978, 0.997] n=398 | 1.000 [0.984, 1.000] n=231 | 0.977 [0.947, 0.990] n=214 | 0.924 [0.880, 0.953] n=210 | 0.888 [0.837, 0.924] n=205 | 0.993 [0.978, 0.997] n=398 | 0.988 [0.976, 0.994] n=657 | 0.947 [0.889, 0.975] n=113 | 0.667 [0.564, 0.755] n=90 |

**answer_multipath**, eval N=12, loops=4

| run | lr | seed | step | examples | all | hop1 | hop2 | hop3plus | P=2 | P>=3 |
|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.2410 | 0.2438 | 0.2801 | 0.1990 | 0.1822 | 0.3122 |
| single shift | | | | | 0.2247 | 0.2414 | 0.2457 | 0.1866 | 0.1822 | 0.2759 |
| oracle ceiling | | | | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| toy_looped_clean_mean_seed0_w-unit | 0.0003 | 0 | 11999 | 6144000 | 0.795 [0.771, 0.817] n=1215 | 0.884 [0.850, 0.912] n=406 | 0.759 [0.715, 0.798] n=407 | 0.741 [0.696, 0.782] n=402 | 0.896 [0.871, 0.917] n=664 | 0.673 [0.633, 0.711] n=551 |

**answer**, eval N=20, loops=4

| run | lr | seed | step | examples | all | nondesc | self | hop1 | hop2 | hop3plus | P=0 | P=1 | P=2 | P>=3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.3835 | 1.0000 | 0.2571 | 0.2277 | 0.1743 | 0.2584 | 1.0000 | 0.2248 | 0.1776 | 0.3333 |
| single shift | | | | | 0.8875 | 1.0000 | 1.0000 | 0.8317 | 0.7064 | 0.7799 | 1.0000 | 1.0000 | 0.1776 | 0.2821 |
| oracle ceiling | | | | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| toy_looped_clean_mean_seed0_w-unit | 0.0003 | 0 | 11999 | 6144000 | 0.323 [0.298, 0.349] n=1280 | 0.197 [0.163, 0.237] n=441 | 0.886 [0.836, 0.922] n=210 | 0.218 [0.167, 0.280] n=202 | 0.197 [0.150, 0.255] n=218 | 0.254 [0.199, 0.317] n=209 | 0.197 [0.163, 0.237] n=441 | 0.447 [0.409, 0.485] n=654 | 0.187 [0.124, 0.271] n=107 | 0.179 [0.110, 0.279] n=78 |

## Run outcomes

| run | exit | steps | examples | copy gate | CoT valid | steps to target | --gate |
|---|---|---|---|---|---|---|---|
| toy_looped_clean_mean_seed0_w-unit | completed | 12000 | 6144000 | pass nondesc 0.992 self 1.000 (>= 0.9) |  | {'self': 1500, 'nondesc': 10500} |   |
