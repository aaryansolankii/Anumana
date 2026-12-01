# Results (toy, harness v8)

Final evaluation of every run. One row per run (variant x lr x seed); seeds are never pooled. Cells: accuracy [Wilson 95%]. The `copy` row is the per-stratum copy-the-observed-value baseline (the floor; chance is 1/K).

## dense_flops

**answer**, eval N=12

| run | lr | seed | step | examples | all | nondesc | self | hop1 | hop2 | hop3plus |
|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.3934 | 1.0000 | 0.2078 | 0.2009 | 0.3095 | 0.2488 |
| toy_dense_flops_seed0_lr0.0001_L24 | 0.0001 | 0 | 5999 | 3072000 | 0.673 [0.647, 0.699] n=1258 | 0.975 [0.954, 0.986] n=398 | 1.000 [0.984, 1.000] n=231 | 0.322 [0.263, 0.388] n=214 | 0.424 [0.359, 0.491] n=210 | 0.342 [0.280, 0.409] n=205 |
| toy_dense_flops_seed0_lr0.0003_L24 | 0.0003 | 0 | 5999 | 3072000 | 0.634 [0.607, 0.660] n=1258 | 0.874 [0.838, 0.903] n=398 | 1.000 [0.984, 1.000] n=231 | 0.313 [0.255, 0.378] n=214 | 0.405 [0.341, 0.472] n=210 | 0.327 [0.266, 0.394] n=205 |
| toy_dense_flops_seed0_lr0.001_L24 | 0.0010 | 0 | 5999 | 3072000 | 0.625 [0.598, 0.651] n=1258 | 0.867 [0.830, 0.897] n=398 | 0.996 [0.976, 0.999] n=231 | 0.327 [0.268, 0.393] n=214 | 0.386 [0.323, 0.453] n=210 | 0.293 [0.235, 0.358] n=205 |

**answer**, eval N=20

| run | lr | seed | step | examples | all | nondesc | self | hop1 | hop2 | hop3plus |
|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.4021 | 1.0000 | 0.2762 | 0.2129 | 0.2202 | 0.3014 |
| toy_dense_flops_seed0_lr0.0001_L24 | 0.0001 | 0 | 5999 | 3072000 | 0.297 [0.273, 0.323] n=1280 | 0.220 [0.184, 0.261] n=441 | 0.729 [0.665, 0.784] n=210 | 0.228 [0.175, 0.290] n=202 | 0.216 [0.166, 0.275] n=218 | 0.177 [0.131, 0.234] n=209 |
| toy_dense_flops_seed0_lr0.0003_L24 | 0.0003 | 0 | 5999 | 3072000 | 0.245 [0.223, 0.270] n=1280 | 0.191 [0.157, 0.230] n=441 | 0.514 [0.447, 0.581] n=210 | 0.203 [0.153, 0.264] n=202 | 0.183 [0.138, 0.240] n=218 | 0.196 [0.148, 0.255] n=209 |
| toy_dense_flops_seed0_lr0.001_L24 | 0.0010 | 0 | 5999 | 3072000 | 0.287 [0.263, 0.312] n=1280 | 0.206 [0.171, 0.247] n=441 | 0.738 [0.675, 0.793] n=210 | 0.144 [0.102, 0.199] n=202 | 0.211 [0.162, 0.270] n=218 | 0.220 [0.169, 0.281] n=209 |

## Run outcomes

| run | exit | steps | examples | copy gate | CoT valid | steps to target |
|---|---|---|---|---|---|---|
| toy_dense_flops_seed0_lr0.0001_L24 | completed | 6000 | 3072000 | pass nondesc 0.975 self 1.000 (>= 0.9) |  | {'nondesc': 1500, 'self': 1500} |
| toy_dense_flops_seed0_lr0.0003_L24 | completed | 6000 | 3072000 | FAILED nondesc 0.874 self 1.000 (>= 0.9) |  | {'nondesc': 1500, 'self': 2500} |
| toy_dense_flops_seed0_lr0.001_L24 | completed | 6000 | 3072000 | FAILED nondesc 0.867 self 0.996 (>= 0.9) |  | {'self': 5999} |
