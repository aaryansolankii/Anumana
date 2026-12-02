# Results (toy, harness v9.2; rows written by v9 / v9.1 / v9.2)

Final evaluation of every run. One row per run (variant x lr x seed); seeds are never pooled. Cells: accuracy [Wilson 95%]. The `copy` row is the per-stratum copy-the-observed-value baseline (the floor; chance is 1/K). The `single shift` row (v9.2 rows only) is the accuracy of answering z_y + (v - z_x) for every descendant, which ignores path multiplicity: a model at that level has not shown path counting. The `oracle ceiling` row is the accuracy of an oracle that reads only the model-input tokens, on the same examples: 1.000 when the task is identifiable, lower when it is not (no model can beat it in expectation).

## dense_flops

**answer**, eval N=12

| run | lr | seed | step | examples | all | nondesc | self | hop1 | hop2 | hop3plus | P=0 | P=1 | P=2 | P>=3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.3566 | 1.0000 | 0.1861 | 0.1589 | 0.2429 | 0.1951 | 1.0000 | 0.1933 | 0.1416 | 0.2778 |
| single shift | | | | | 0.8720 | 1.0000 | 1.0000 | 0.8178 | 0.6905 | 0.7220 | 1.0000 | 1.0000 | 0.1416 | 0.2889 |
| oracle ceiling | | | | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| toy_dense_flops_seed0_L24_w-unit | 0.0003 | 0 | 11999 | 6144000 | 0.798 [0.775, 0.819] n=1258 | 0.925 [0.894, 0.947] n=398 | 1.000 [0.984, 1.000] n=231 | 0.654 [0.588, 0.715] n=214 | 0.591 [0.523, 0.655] n=210 | 0.688 [0.621, 0.747] n=205 | 0.925 [0.894, 0.947] n=398 | 0.872 [0.844, 0.895] n=657 | 0.336 [0.256, 0.427] n=113 | 0.278 [0.196, 0.378] n=90 |

**answer_multipath**, eval N=12

| run | lr | seed | step | examples | all | hop1 | hop2 | hop3plus | P=2 | P>=3 |
|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.2410 | 0.2438 | 0.2801 | 0.1990 | 0.1822 | 0.3122 |
| single shift | | | | | 0.2247 | 0.2414 | 0.2457 | 0.1866 | 0.1822 | 0.2759 |
| oracle ceiling | | | | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| toy_dense_flops_seed0_L24_w-unit | 0.0003 | 0 | 11999 | 6144000 | 0.334 [0.308, 0.361] n=1215 | 0.360 [0.314, 0.407] n=406 | 0.324 [0.281, 0.371] n=407 | 0.318 [0.275, 0.365] n=402 | 0.372 [0.336, 0.409] n=664 | 0.289 [0.252, 0.328] n=551 |

**answer**, eval N=20

| run | lr | seed | step | examples | all | nondesc | self | hop1 | hop2 | hop3plus | P=0 | P=1 | P=2 | P>=3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.3835 | 1.0000 | 0.2571 | 0.2277 | 0.1743 | 0.2584 | 1.0000 | 0.2248 | 0.1776 | 0.3333 |
| single shift | | | | | 0.8875 | 1.0000 | 1.0000 | 0.8317 | 0.7064 | 0.7799 | 1.0000 | 1.0000 | 0.1776 | 0.2821 |
| oracle ceiling | | | | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| toy_dense_flops_seed0_L24_w-unit | 0.0003 | 0 | 11999 | 6144000 | 0.284 [0.260, 0.309] n=1280 | 0.200 [0.165, 0.239] n=441 | 0.738 [0.675, 0.793] n=210 | 0.228 [0.175, 0.290] n=202 | 0.142 [0.102, 0.195] n=218 | 0.206 [0.157, 0.266] n=209 | 0.200 [0.165, 0.239] n=441 | 0.368 [0.332, 0.406] n=654 | 0.224 [0.156, 0.312] n=107 | 0.128 [0.071, 0.220] n=78 |

**answer**, eval N=8

| run | lr | seed | step | examples | all | nondesc | self | hop1 | hop2 | hop3plus | P=0 | P=1 | P=2 | P>=3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.3552 | 1.0000 | 0.1826 | 0.2149 | 0.1754 | 0.2030 | 1.0000 | 0.1871 | 0.1909 | 0.2558 |
| single shift | | | | | 0.8762 | 1.0000 | 1.0000 | 0.8223 | 0.6919 | 0.7624 | 1.0000 | 1.0000 | 0.1909 | 0.2209 |
| oracle ceiling | | | | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| toy_dense_flops_seed0_L24_w-unit | 0.0003 | 0 | 11999 | 6144000 | 0.347 [0.321, 0.373] n=1260 | 0.234 [0.193, 0.280] n=364 | 0.913 [0.871, 0.942] n=241 | 0.198 [0.153, 0.253] n=242 | 0.199 [0.151, 0.258] n=211 | 0.208 [0.158, 0.269] n=202 | 0.234 [0.193, 0.280] n=364 | 0.443 [0.406, 0.480] n=700 | 0.218 [0.151, 0.304] n=110 | 0.209 [0.137, 0.307] n=86 |
