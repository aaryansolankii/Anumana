# Results (toy, harness v8)

Final evaluation of every run. One row per run (variant x lr x seed); seeds are never pooled. Cells: accuracy [Wilson 95%]. The `copy` row is the per-stratum copy-the-observed-value baseline (the floor; chance is 1/K).

## dense_flops

**answer**, eval N=12

| run | lr | seed | step | examples | all | nondesc | self | hop1 | hop2 | hop3plus |
|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.3934 | 1.0000 | 0.2078 | 0.2009 | 0.3095 | 0.2488 |
| toy_dense_flops_seed0_lr0.0003_only-hop1_L24 | 0.0003 | 0 | 1999 | 1024000 | 0.213 [0.191, 0.236] n=1258 | 0.226 [0.188, 0.270] n=398 | 0.238 [0.188, 0.297] n=231 | 0.182 [0.136, 0.239] n=214 | 0.229 [0.177, 0.290] n=210 | 0.176 [0.130, 0.234] n=205 |
| toy_dense_flops_seed0_lr0.001_only-hop1_L24 | 0.0010 | 0 | 1600 | 819712 | 0.210 [0.188, 0.233] n=1258 | 0.203 [0.167, 0.246] n=398 | 0.199 [0.153, 0.255] n=231 | 0.182 [0.136, 0.239] n=214 | 0.257 [0.203, 0.320] n=210 | 0.215 [0.164, 0.276] n=205 |

**answer**, eval N=20

| run | lr | seed | step | examples | all | nondesc | self | hop1 | hop2 | hop3plus |
|---|---|---|---|---|---|---|---|---|---|---|
| copy baseline | | | | | 0.4021 | 1.0000 | 0.2762 | 0.2129 | 0.2202 | 0.3014 |
| toy_dense_flops_seed0_lr0.0003_only-hop1_L24 | 0.0003 | 0 | 1999 | 1024000 | 0.239 [0.216, 0.263] n=1280 | 0.272 [0.233, 0.316] n=441 | 0.243 [0.190, 0.305] n=210 | 0.208 [0.158, 0.269] n=202 | 0.183 [0.138, 0.240] n=218 | 0.254 [0.199, 0.317] n=209 |
| toy_dense_flops_seed0_lr0.001_only-hop1_L24 | 0.0010 | 0 | 1600 | 819712 | 0.216 [0.194, 0.239] n=1280 | 0.227 [0.190, 0.268] n=441 | 0.214 [0.164, 0.275] n=210 | 0.183 [0.136, 0.242] n=202 | 0.220 [0.170, 0.280] n=218 | 0.220 [0.169, 0.281] n=209 |

## Run outcomes

| run | exit | steps | examples | copy gate | CoT valid | steps to target |
|---|---|---|---|---|---|---|
| toy_dense_flops_seed0_lr0.0003_only-hop1_L24 | converged_flat | 2000 | 1024000 | FAILED nondesc 0.226 self 0.238 (>= 0.9) |  | {} |
| toy_dense_flops_seed0_lr0.001_only-hop1_L24 | converged_flat | 1601 | 819712 | FAILED nondesc 0.204 self 0.199 (>= 0.9) |  | {} |
