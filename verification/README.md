# Verification of harness v9.3 (CPU only; nothing trained beyond smoke scale)

Run on 2 Dec 2026 on the final `train.py` (sha256 6282f9590d0090ec...) and `tests/test_invariants.py` (sha256 f25766ece868c393...).

v9.3 adds the D2 arms `looped_clean_sum` and `looped_clean_mean`: `looped_clean` plus one `KeyMemory`, with a sum read and a normalised read. It also adds `--args-from CKPT` and longest-path cells plus headline cells to `--rescore`. Every earlier arm, the task, the eval sets and the CSV columns are unchanged.

| file | what it shows |
|---|---|
| `suite.log`, `verification_report.md`, `verification_results.json` | **230 of 230 checks pass** (v9.2.1: 209). Section L gains 12 checks: both new arms, exactly 0.0, on toy `shown`, the `hidden` format, `unit`, maze, sudoku and arith. Section P (new) has 9: gamma = 0 gives `looped_clean`'s logits exactly, also on noise-perturbed weights (P1); shared parameters, the RNG stream and the initial function are `looped_clean`'s, and sum and mean draw identical memory weights (P2); the module equals an explicit float64 recurrence F_t = Σ β v kᵀ to 2e-7, and the arms differ in one source line (P3); the sum read is linear in the number of identical writes and the mean read is constant (P4); the module is causal and an unmasked memory is detected by the probe (P5); gradient reaches W_o from zero init (P6); the budget line against `looped_clean` is printed (P7); `--args-from` takes the saved flags and the memory arms reproduce the source run's step-0 loss (P8); `--rescore` works on both arms, with L-strata and headline cells consistent with the per-example CSV (P9). `section_P_first_run.log` is the first run of section P alone. |
| `arm_fingerprints_v93.json` | **48 of 48 earlier fingerprints identical**; 56 entries with the two new arms. |
| `smoke_toy_unit_regression_v93.log`, `smoke_toy_unit_regression_v921.log` | the same unit-weight smoke (`looped_clean`, `looped_clean_ws`, `dense_flops`, `--eval-multipath`) in both trees: training rows and the 300 eval rows per arm identical apart from timing and the `harness` column. |
| `flops_v93.json` | real `small` preset, `unit`, T=69, R=4: looped_clean 22,576,640 parameters / 7.785 GFLOP per example; looped_clean_sum and looped_clean_mean 22,675,458 / 7.843 (x1.0044 parameters, x1.0075 FLOPs; matrix products only, as for every arm). `shown` (T=93) figures are in the file. |
| `smoke_toy_part1.log`, `smoke_toy_part2.log` | `--smoke --task toy`, all 14 arms, `shown`, as two calls (6 + 8 arms). Exit 0; 36 + 48 causality probes, all 0.0. |
| `smoke_toy_unit_memory_arms.log`, `smoke_maze_memory_arms.log` | both new arms on `unit` with `--eval-multipath`, and on maze. Exit 0. The log lines carry `mem-write … read … gamma …`. |
| `smoke_rescore_memory_arms.log`, `rescore_example/` | `--rescore` of both unit smoke checkpoints: exit 0, own eval reproduced (19 of 19 rows), readout control passes, `[cells]` headline lines. The numbers describe a 20-step model. |
| `args_from_source_run_v9_tree.log`, `args_from_v9_checkpoint.log` | `--args-from` on a checkpoint written by the **v9** tree (as the existing seed-0 run was): 76 options taken; both memory arms train, and their step-0 loss equals the v9 source run's (3.483601). |
| `d2_criterion_strata.json` | sizes of the D2 criterion cells: on the standard N=12 set only 37 queries with L>=5 (34 with delta != 0) and 90 with P>=3 (72); on the multi-path set 186 / 147 and 551 / 435. |
| `v93_build/` | the patch scripts (v9.2.1 to v9.3) and the measurement scripts. |

Not verified: anything on a GPU, the Modal wrapper, any training beyond 20 smoke steps. Files below this line describe earlier versions.

---

# Verification of harness v9.2.1 (CPU only; no real checkpoint rescored)

Run on 2 Dec 2026, same machine, on the final `train.py` (sha256 687d887dbf526127...) and `tests/test_invariants.py` (sha256 a5d689108d6be377...).

v9.2.1 changes the `--rescore` controls only. Under v9.2, a Modal rescore stopped on the per-pass readout control: the gap between last-pass readout and model logits was 1.9e-3 to 2.8e-3 (bound 1e-4), while the readout gave the model's answer on 1.000 of examples. The readout control now runs in strict fp32 (autocast off, TF32 off) against a separate eager forward. It passes at <= 1e-4; otherwise only at <= 1e-2 with last-pass readout = model answer on every example. Causality, oracle, path-identity and readout failures are recorded, every output file is written, and only then does the process exit with status 4. The output directory is `rescore_v9.2.1/`.

| file | what it shows |
|---|---|
| `suite.log`, `verification_report.md`, `verification_results.json` | **209 of 209 checks pass** (v9.2: 208). O9 now checks the strict-fp32 control and `last_pass_equals_model_answer == 1.0`. O12: a model made non-causal is scored, all files are written, the failure is in the JSON and the WARNING line, then the rescore fails. O13 (new): the two tiers (gap 2.8e-3 passes only with 1.0 agreement; 1.1e-2 fails), `strict_fp32` turns TF32 off and restores it, the relaxed tier passes when the strict bound is forced below the gap, and with both bounds forced below, a two-checkpoint call writes all 10 files for both checkpoints, records the failure and exits 4. `section_O_v921.log` is the first run of section O alone. |
| `arm_fingerprints_v921.json` | 48 of 48 arm fingerprints identical to v9.2 (and so to v9.1). |
| `smoke_toy_part1.log`, `smoke_toy_part2.log` | `--smoke --task toy`, all 12 arms, `shown`, run as two calls of six arms (the single 12-arm call exceeded a 40-minute limit while the machine was out of free memory; the first half alone took 2,710 s, against 650 s for all 12 under v9.2). Exit 0 both; 72 causality probes, all 0.0. |
| `smoke_toy_unit_multipath.log` | `looped_clean`, `looped_clean_ws`, `dense_flops`, unit weights, `--eval-multipath`. Exit 0. The same command run in the v9.2 tree gives identical training rows and identical eval rows (300 per arm) apart from timing and the `harness` column. |
| `smoke_maze.log`, `smoke_maze_ws.log` | maze smokes. Exit 0. |
| `smoke_rescore.log`, `rescore_example/` | `--rescore` of the three unit smoke checkpoints, `--eval-vars 4 --multipath-per-stratum 40`. Exit 0, no WARNING; 19 of 19 rows of each run's own eval reproduced; readout gap 0.0 and last-pass = model answer 1.0000 on every set (on CPU the strict tier always applies). |
| `v921_build/` | the patch scripts that turn the v9.2 files into the v9.2.1 files. |

Not verified: the GPU path. Whether strict fp32 brings the gap under 1e-4 on a GPU is measured only by the Modal rerun; if it does not, the relaxed tier applies. The real-size CPU dry run (`rescore_real_scale_cpu.log`) is from v9.2 and was not repeated; the readout change does not alter CPU numerics.

---

# Verification of harness v9.2 (CPU only; nothing trained beyond smoke scale; no real checkpoint rescored)

Machine: Windows, 4 cores, torch 2.14.1+cpu, Python 3.11.17. Run on 2 Dec 2026 on the final `train.py` (sha256 cc7a9eac552cc044...) and `tests/test_invariants.py` (sha256 a1b1e4ea462a10ff...).

v9.2 adds per-example path-count scoring, the multi-path evaluation set, `--rescore` and the per-pass readout. No arm, loss or training step changed.

| file | what it shows |
|---|---|
| `suite.log`, `verification_report.md`, `verification_results.json` | `tests/test_invariants.py`: **208 of 208 checks pass** (v9.1: 196). Sections A to N are the v9.1 checks, unchanged in number (L=70, M=32, N=15). Section O (new) has 12. |
| `arm_fingerprints_v92.json`, `regression_v91_vs_v92.json` | **48 of 48 v9.1 arm fingerprints are identical under v9.2** (logits hash on a fixed batch, parameter count, RNG state after the build, run tag; 12 arms x `shown`/`unit` x `--out-init zero`/`scaled`). Paired smoke, `looped_clean` and `dense_flops`, unit weights, v9.1 tree against v9.2 tree: training CSV rows identical apart from timing columns; all 72 v9.1 eval rows are present and identical in the v9.2 file; both CSV headers unchanged. The v9.2 run had `looped_clean_ws` and `--eval-multipath` switched on as well, so neither disturbs the other arms. |
| `smoke_toy.log` (replaced in v9.2.1 by the two part logs) | `--smoke --task toy`, all 12 arms, `shown`: 10 steps, checkpoint, resume, 10 more. Exit 0. 24 causality probes, all 0.0. ("copy-gate FAILED" on every arm is the gate doing its job on a 20-step run.) |
| `smoke_toy_unit_multipath.log` | the same for `looped_clean`, `looped_clean_ws`, `dense_flops` on `unit` weights with `--eval-multipath --multipath-per-stratum 8`. Exit 0. |
| `smoke_maze.log`, `smoke_maze_ws.log` | maze smoke for `looped_clean` + `dense_flops`, and for `looped_clean_ws`. Exit 0. |
| `smoke_rescore.log`, `rescore_example/` | `--rescore` on the three unit smoke checkpoints with `--eval-vars 4 --multipath-per-stratum 40`. Exit 0. For each, the run's own final eval is reproduced (19 of 19 `answer` rows). `rescore_example/` holds the files written for `looped_clean`, to show the formats; the numbers in them describe a 20-step model and mean nothing. |
| `rescore_real_scale_cpu.log` | **Dry run at real size, not a result.** A `small`-preset `looped_clean` (22,576,640 parameters, the size of the 12k-step checkpoint) was trained for one step, checkpointed and rescored with `--eval-vars 8 --multipath-per-stratum 40 --no-untrained-control --eval-batch 64`. Exit 0 in 857 s on 4 CPU cores. The run's own eval is reproduced (20 of 20 rows). Last-pass readout logits differ from the model's by at most 6.6e-07, which is why the readout control is a bound of 1e-4 and not exact equality. The dense L24 model (116M parameters) was not dry-run at real size. |
| `rescore_of_v9_written_checkpoints.log` | smoke checkpoints written by the **v9** tree (`looped_clean`, and `dense_flops --dense-layers 3`, whose tag carries `_L3` as the real run's carries `_L24`) rescored by v9.2: exit 0, each run's own eval reproduced (12 of 12 rows). |
| `rescore_with_wrapper_style_flags.log` | a v9.1-written checkpoint rescored with training flags a wrapper might add (`--task`, `--arms`, `--preset`, `--batch`, `--ckpt-dir`, `--log-dir`, `--bf16`, `--compile`, ...): exit 0; they are listed as ignored and the checkpoint's own values are used. |
| `multipath_set_N12.json` | the multi-path set as built by default: 1,215 examples (hop1 406, hop2 407, hop3plus 402; P=2: 664, P>=3: 551; P up to 17), 129,536 draws, 10 s, identical on rebuild, no example shared with the standard N=12 set. Single shift scores 0.241 / 0.246 / 0.187, copy 0.244 / 0.280 / 0.199, the token oracle 1.0. The same file has the standard N=12 set: 1,258 examples, single shift 0.818 / 0.690 / 0.722 on hop1 / hop2 / hop3plus. |
| `eval_set_N20.json` | the standard N=20 set under unit weights (1,280 examples). |
| `v92_build/` | the three patch scripts that turn the v9.1 files into the v9.2 files (exact-string substitutions with count checks), and the helper scripts behind the JSON files above. |

Not verified here: anything on a GPU (bf16, `torch.compile`, TF32), the Modal wrapper (`modal_run.py` was not available to this build), and the two real checkpoints. On a GPU the rescored `answer` rows may differ from the training-time rows by an example or two (compiled against eager kernels); `--rescore` prints the comparison and does not fail on it.

Files below this line that are not named above (`arm_fingerprints_v9.json`, `arm_fingerprints_v91.json`, `flops_*.json`, `budget_v9.json`, `audit_real_v8_checkpoints.*`, `bayes_*.json`, `cli_*.log`, `procedural_oracle.json`, `pilot_hop1_shown_INCOMPLETE.txt`, `v91_build/`) were produced under v9.1 or earlier and were not re-run. The v9.1 smoke logs were replaced by the v9.2 ones.

---

# Verification of harness v9.1 (CPU only; nothing trained beyond smoke scale)

Machine: Windows, 4 cores, torch 2.14.1+cpu, Python 3.11.17. Run on 2 Dec 2026.

v9.1 adds the arm `looped_clean_ws` and changes nothing else. Files re-run under v9.1:

| file | what it shows |
|---|---|
| `suite.log`, `verification_report.md`, `verification_results.json` | `tests/test_invariants.py`: **196 of 196 checks pass** (v9: 173). Section L has 70 checks (v9: 62): the new arm on toy `shown`, the `hidden` edge format, `unit`, maze, sudoku and arith, all exactly 0.0, plus a negative control (a non-causal workspace swapped into the arm is detected). Section N (new) has 15. |
| `arm_fingerprints_v9.json`, `arm_fingerprints_v91.json` | for every arm, on `shown` and `unit`, under `--out-init zero` and `scaled`: sha256 of the logits on a fixed batch, parameter count, torch RNG state after the build, run tag. **44 of 44 v9 fingerprints are identical under v9.1**: no existing arm changed. Under `--out-init zero` the new arm's logits hash equals `looped_clean`'s. |
| `flops_v91.json` | parameters and measured forward FLOPs on the real `small` preset. `unit`, T=69, R=4: looped_clean 22,576,640 parameters, 7.785 GFLOP/example; looped_clean_ws 25,466,880, 13.321 (x1.128 parameters, x1.711 FLOPs). The looped_clean figures equal those recorded for v9 in `flops_measured.json`. |
| `smoke_toy.log` | `--smoke --task toy`, all 12 arms, seed 0, `--edge-weights shown`: 10 steps, checkpoint, resume, 10 more. Exit 0. 24 causality-guard lines, all OK. |
| `smoke_toy_unit_ws.log` | the same for `looped_clean` and `looped_clean_ws` on `--edge-weights unit`. Exit 0. Both arms print the same step-0 loss (3.4836): same initial function, same first batch. |
| `smoke_maze_ws.log` | the same pair on `--task maze`. Exit 0. |
| `v91_build/` | the three patch scripts that turn the v9 `train.py`, `tests/test_invariants.py` and `run_plan_v9.md` into v9.1 (exact-string substitutions with count asserts), and the two measurement scripts. |

The copy gate reads FAILED in every smoke run of both loop arms. That is expected after 20 steps at batch 2 and says nothing about either arm.

Not verified here (no GPU): bf16 autocast, `torch.compile`, memory at batch 512, and every step time in `run_plan_v9.md`, phase W included. No accuracy of `looped_clean_ws` has been measured.

Everything below is the v9 verification record, unchanged. Its files were not re-run; the code paths they cover are untouched by v9.1.

---

# Verification of harness v9 (CPU only; nothing trained beyond smoke scale)

Machine: Windows, 4 cores, torch 2.14.1+cpu, Python 3.11.17. Run on 1 Dec 2026.

| file | what it shows |
|---|---|
| `suite.log`, `verification_report.md`, `verification_results.json` | `tests/test_invariants.py`: **173 of 173 checks pass** (v8: 108). Section L has 62 checks, section M (new) has 32. |
| `smoke_toy.log` | `--smoke --task toy`, all 11 arms, seed 0, `--edge-weights shown`: 10 steps, checkpoint, resume, 10 more. Exit 0. 22 causality-guard lines, all OK. |
| `smoke_maze.log` | the same for `--task maze`. Exit 0. |
| `smoke_toy_unit.log` | `--edge-weights unit`, dense_flops. Exit 0; T=29 and vocab 22 at smoke scale, as in v8. |
| `audit_real_v8_checkpoints.log`, `.csv` | two checkpoints written by the **unmodified v8 code**, audited by v9. They load as `hidden`, the eval sets match v8's (N=6: 521 examples), and each row now carries the oracle ceiling. |
| `cli_gate_exit3.log` | `--gate hop1:0.99` on an untrained smoke model: process exit status 3. |
| `cli_hidden_refused.log`, `cli_cot_hideorder_refused.log` | `--edge-weights hidden` without `--allow-unidentifiable`, and `dense_cot --hide-order`: exit status 1 before any model is built. |
| `procedural_oracle.json` | prompt-only oracle accuracy per stratum for arithmetic (4 and 8 digits), maze (5, 7, 11) and Sudoku (4×4 pooled and from scratch, 9×9 pooled): 1.0 everywhere. |
| `bayes_ceiling_hidden.json`, `bayes_ce_hidden.json` | Monte Carlo Bayes ceiling and Bayes-optimal cross-entropy under hidden weights. |
| `flops_measured.json`, `flops_table.json`, `budget_v9.json` | measured forward FLOPs at the v8 and v9 input lengths, and the run-plan budget arithmetic. |
| `pilot_hop1_shown_INCOMPLETE.txt` | a tiny CPU learnability pilot that was stopped at step 1,500 of 3,000. It is not evidence either way. |

Not verified here (no GPU): bf16 autocast, `torch.compile`, the two GPU-only fixes (carried over unchanged from v8), and every step time in `run_plan_v9.md`.
