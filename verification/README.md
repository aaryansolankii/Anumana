# Verification of harness v9.2 (CPU only; nothing trained beyond smoke scale; no real checkpoint rescored)

Machine: Windows, 4 cores, torch 2.14.1+cpu, Python 3.11.17. Run on 2 Dec 2026 on the final `train.py` (sha256 cc7a9eac552cc044...) and `tests/test_invariants.py` (sha256 a1b1e4ea462a10ff...).

v9.2 adds per-example path-count scoring, the multi-path evaluation set, `--rescore` and the per-pass readout. No arm, loss or training step changed.

| file | what it shows |
|---|---|
| `suite.log`, `verification_report.md`, `verification_results.json` | `tests/test_invariants.py`: **208 of 208 checks pass** (v9.1: 196). Sections A to N are the v9.1 checks, unchanged in number (L=70, M=32, N=15). Section O (new) has 12. |
| `arm_fingerprints_v92.json`, `regression_v91_vs_v92.json` | **48 of 48 v9.1 arm fingerprints are identical under v9.2** (logits hash on a fixed batch, parameter count, RNG state after the build, run tag; 12 arms x `shown`/`unit` x `--out-init zero`/`scaled`). Paired smoke, `looped_clean` and `dense_flops`, unit weights, v9.1 tree against v9.2 tree: training CSV rows identical apart from timing columns; all 72 v9.1 eval rows are present and identical in the v9.2 file; both CSV headers unchanged. The v9.2 run had `looped_clean_ws` and `--eval-multipath` switched on as well, so neither disturbs the other arms. |
| `smoke_toy.log` | `--smoke --task toy`, all 12 arms, `shown`: 10 steps, checkpoint, resume, 10 more. Exit 0. 24 causality probes, all 0.0. ("copy-gate FAILED" on every arm is the gate doing its job on a 20-step run.) |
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
