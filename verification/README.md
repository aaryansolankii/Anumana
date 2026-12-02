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
