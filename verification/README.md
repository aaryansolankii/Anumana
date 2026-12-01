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
