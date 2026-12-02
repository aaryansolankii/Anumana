# Results (toy, harness v9)

Final evaluation of every run. One row per run (variant x lr x seed); seeds are never pooled. Cells: accuracy [Wilson 95%]. The `copy` row is the per-stratum copy-the-observed-value baseline (the floor; chance is 1/K). The `oracle ceiling` row is the accuracy of an oracle that reads only the model-input tokens, on the same examples: 1.000 when the task is identifiable, lower when it is not (no model can beat it in expectation).

## looped_clean

**answer**, eval N=12, loops=4

| run | lr | seed | step | examples | all | nondesc | self | hop1 | hop2 | hop3plus |
|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.3566 | 1.0000 | 0.1861 | 0.1589 | 0.2429 | 0.1951 |
| oracle ceiling | | | | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| toy_looped_clean_seed0_w-unit | 0.0003 | 0 | 11999 | 6144000 | 0.916 [0.900, 0.931] n=1258 | 0.998 [0.986, 1.000] n=398 | 1.000 [0.984, 1.000] n=231 | 0.785 [0.725, 0.835] n=214 | 0.838 [0.782, 0.882] n=210 | 0.883 [0.832, 0.920] n=205 |

**answer**, eval N=20, loops=4

| run | lr | seed | step | examples | all | nondesc | self | hop1 | hop2 | hop3plus |
|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.3835 | 1.0000 | 0.2571 | 0.2277 | 0.1743 | 0.2584 |
| oracle ceiling | | | | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| toy_looped_clean_seed0_w-unit | 0.0003 | 0 | 11999 | 6144000 | 0.301 [0.276, 0.327] n=1280 | 0.206 [0.171, 0.247] n=441 | 0.781 [0.720, 0.832] n=210 | 0.198 [0.149, 0.258] n=202 | 0.225 [0.174, 0.285] n=218 | 0.196 [0.148, 0.255] n=209 |

## Run outcomes

| run | exit | steps | examples | copy gate | CoT valid | steps to target | --gate |
|---|---|---|---|---|---|---|---|
| toy_looped_clean_seed0_w-unit | completed | 12000 | 6144000 | pass nondesc 0.997 self 1.000 (>= 0.9) |  | {'self': 2000, 'nondesc': 10000} |   |
