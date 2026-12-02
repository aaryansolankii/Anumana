# Results (toy, harness v9.3; rows written by v9 / v9.1 / v9.2 / v9.2.1 / v9.3)

Final evaluation of every run. One row per run (variant x lr x seed); seeds are never pooled. Cells: accuracy [Wilson 95%]. The `copy` row is the per-stratum copy-the-observed-value baseline (the floor; chance is 1/K). The `single shift` row (v9.2 rows only) is the accuracy of answering z_y + (v - z_x) for every descendant, which ignores path multiplicity: a model at that level has not shown path counting. The `oracle ceiling` row is the accuracy of an oracle that reads only the model-input tokens, on the same examples: 1.000 when the task is identifiable, lower when it is not (no model can beat it in expectation).

## looped_clean

**answer**, eval N=12, loops=4

| run | lr | seed | step | examples | all | nondesc | self | hop1 | hop2 | hop3plus | P=0 | P=1 | P=2 | P>=3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.3566 | 1.0000 | 0.1861 | 0.1589 | 0.2429 | 0.1951 | 1.0000 | 0.1933 | 0.1416 | 0.2778 |
| single shift | | | | | 0.8720 | 1.0000 | 1.0000 | 0.8178 | 0.6905 | 0.7220 | 1.0000 | 1.0000 | 0.1416 | 0.2889 |
| oracle ceiling | | | | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| toy_looped_clean_seed1_w-unit | 0.0003 | 1 | 11999 | 6144000 | 0.851 [0.831, 0.870] n=1258 | 0.909 [0.877, 0.934] n=398 | 1.000 [0.984, 1.000] n=231 | 0.813 [0.755, 0.860] n=214 | 0.733 [0.670, 0.789] n=210 | 0.732 [0.667, 0.788] n=205 | 0.909 [0.877, 0.934] n=398 | 0.985 [0.972, 0.992] n=657 | 0.319 [0.240, 0.409] n=113 | 0.289 [0.205, 0.390] n=90 |

**answer_multipath**, eval N=12, loops=4

| run | lr | seed | step | examples | all | hop1 | hop2 | hop3plus | P=2 | P>=3 |
|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.2410 | 0.2438 | 0.2801 | 0.1990 | 0.1822 | 0.3122 |
| single shift | | | | | 0.2247 | 0.2414 | 0.2457 | 0.1866 | 0.1822 | 0.2759 |
| oracle ceiling | | | | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| toy_looped_clean_seed1_w-unit | 0.0003 | 1 | 11999 | 6144000 | 0.343 [0.317, 0.370] n=1215 | 0.372 [0.326, 0.420] n=406 | 0.351 [0.307, 0.399] n=407 | 0.306 [0.263, 0.353] n=402 | 0.398 [0.361, 0.435] n=664 | 0.278 [0.242, 0.317] n=551 |

**answer**, eval N=20, loops=4

| run | lr | seed | step | examples | all | nondesc | self | hop1 | hop2 | hop3plus | P=0 | P=1 | P=2 | P>=3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.3835 | 1.0000 | 0.2571 | 0.2277 | 0.1743 | 0.2584 | 1.0000 | 0.2248 | 0.1776 | 0.3333 |
| single shift | | | | | 0.8875 | 1.0000 | 1.0000 | 0.8317 | 0.7064 | 0.7799 | 1.0000 | 1.0000 | 0.1776 | 0.2821 |
| oracle ceiling | | | | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| toy_looped_clean_seed1_w-unit | 0.0003 | 1 | 11999 | 6144000 | 0.273 [0.249, 0.298] n=1280 | 0.206 [0.171, 0.247] n=441 | 0.648 [0.581, 0.709] n=210 | 0.223 [0.171, 0.285] n=202 | 0.156 [0.114, 0.210] n=218 | 0.206 [0.157, 0.266] n=209 | 0.206 [0.171, 0.247] n=441 | 0.347 [0.312, 0.384] n=654 | 0.178 [0.117, 0.261] n=107 | 0.154 [0.090, 0.250] n=78 |

## Run outcomes

| run | exit | steps | examples | copy gate | CoT valid | steps to target | --gate |
|---|---|---|---|---|---|---|---|
| toy_looped_clean_seed1_w-unit | completed | 12000 | 6144000 | pass nondesc 0.910 self 1.000 (>= 0.9) |  | {'self': 2500} |   |
