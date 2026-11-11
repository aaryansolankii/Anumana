# run_plan_v8.md: about 8 A100-hours

Harness v8 (`carma_source.tar.gz` v8). This plan launches nothing. Each block below is one command, so each can run in its own Modal container. The runs are ordered by how much each one decides.

## Budget basis

| quantity | value | source |
|---|---|---|
| GPU | A100-80GB, $2.50/h on Modal (A100-40GB is $2.10/h) | Modal rate card. CPU and memory are billed separately, so treat $ as a lower bound |
| dense step, batch 512 | 0.29 s | measured (brief) |
| CoT step / eval | 0.40 s / 52 s | measured (brief); 60 s planned to cover the extra gold-chain pass and the monitor |
| causal dense+workspace step, 8 slots | **0.80 s planned (0.55–0.80)** | estimated, not measured (see below) |
| Perceiver control step, 8 slots | 0.82 s planned | estimated: FLOPs within 1.3% of the workspace arm |
| looped_clean step | 0.35 s planned (0.25–0.57) | estimated: 7.88 GFLOP/ex vs dense 9.30; no MoE, no workspace, but full BPTT |
| dense_registers, 41 layers | 0.55 s planned | estimated: FLOP-scaled from dense |
| per-run overhead | 150 s | estimated: eval-set build, CPU causality probe, FLOP probe, `torch.compile` |
| non-CoT eval | 5 s | estimated: about 2.2k examples plus a 200-example monitor, one forward each |

**Why the workspace step time is an estimate.** The measured 0.36 s was for the v7 **non-causal** write. The causal write keeps one slot state per position. At the round-3 shape (small preset, T = 69 at the ANS cue, D = 512) its forward cost per example, at 24 layers, is:

| arm (24 dense layers, 6 workspace visits) | GFLOP / example |
|---|---|
| dense_flops | 9.30 |
| dense_workspace, v7 non-causal (8 slots) | 10.44 |
| dense_workspace, v8 causal, 8 slots (`--ws-mlp slot`, default) | 17.60 |
| dense_workspace, v8 causal, 16 slots | 24.61 |
| dense_workspace, v8 causal, 8 slots, `--ws-mlp token` | 11.53 |
| dense_perceiver, 8 slots | 17.83 |
| dense_registers, 8 registers, 24 / 41 layers | 10.39 / 17.75 |
| dense_cot (mean input 75.4 tokens) | 10.12 |
| looped_clean (2 + 4x4 + 2 blocks, no MoE) | 7.88 |

These are analytic counts from `carma.budget`. The default `slot` placement of the write MLP acts on every (position, slot) state. It costs 8·T·S·D² per visit, which is the cost of keeping v7's module unchanged apart from the masking.

There are two ways to scale from the measured times:

- At dense efficiency: 0.29 s × 17.60 / 9.30 = 0.55 s.
- At the v7 workspace's observed efficiency (+0.07 s for +1.14 GFLOP): 0.29 + 8.31 × 0.061 = 0.80 s.

**Check in the first 5 minutes of run 2.** Every log line prints `tok/s`. Divide 512 × 69 tokens by it to get seconds per step. If the step takes more than 1.0 s, stop and choose one of:

- `--ws-mlp token` (11.53 GFLOP), recorded as a variant;
- halving the batch with `--batch 256 --accum 2`.

**Memory.** One causal visit at batch 512 and 8 slots holds about 10 bf16 tensors of B·T·S·D = 0.29 GB each (state, fp32 cumulative numerator, write-MLP hidden), so roughly 3 GB per visit and roughly 17 GB over 6 visits, on top of the dense activations. Use A100-80GB. 16 slots double the 3 GB per visit.

**Matching caveat (state it in the paper).** v8's looped CARMA arm costs much more than v7's (18.98 GFLOP/ex at 16 slots, 14.29 at 8), because its workspace is now per position. Auto FLOP-matching would therefore size `dense_flops` to **37 layers (8 slots) / 49 layers (16 slots)** instead of round 3's 24. Every dense arm below **pins `--dense-layers 24`** so that the dense baseline under repair is the round-3 model. As a result, dense+workspace at 24 layers runs at **1.89×** the dense FLOPs. That is why the registers control (run 5b) is depth-matched to **FLOPs**, at 41 layers.

**Slot count.** `claims_v2.md` describes the round-3 workspace as 8 slots, but the `small` preset default is 16. Every bottleneck run passes **`--n-slots 8`**. Check this against your round-3 launch line; if round 3 used 16, change `--n-slots`, and note that it also sets the register count.

**Data scale (logged).** Every training row, eval row and summary now carries `examples_seen`:

- runs capped at 6,000 steps × 512 = **3.07M examples**;
- runs capped at 4,000 steps = 2.05M;
- runs capped at 2,000 steps = 1.02M.

For comparison with 2412.04703: the brief gives about 1e8. Our earlier full-text read of that paper (project notes) gives **883M streamed examples**, with a lookahead-balanced generator. That is about 290× run 1c, not about 30×. Re-check the figure before quoting it.

## Common flags

```bash
COMMON="--task toy --preset small --batch 512 --toy-vars 12 --toy-values 5 --toy-max-edges 24 \
        --eval-vars 20 --eval-per-stratum 200 --residual-init match --weight-decay 0.1 --warmup 300 \
        --ckpt-dir ckpt_v8 --log-dir logs_v8"
```

These v8 defaults apply to every run unless overridden:

- `--out-init zero`;
- `--toy-supervision answer` (input truncated at the ANS cue, CE at the cue only);
- `--converge-patience 5 --converge-delta 0.005`. The monitor is a separate fixed set drawn from the hardest trained stratum under its own seed. `--steps` is a cap.
- `--target-acc 0.99`, recorded as `steps_to_target`;
- `--copy-gate 0.9`;
- `--causality-guard cpu`, a hard error before step 0;
- the eval-set fill fix (hop3+ now reaches 200 at N=12).

`--converge-min-steps` (below) stops the monitor from ending a run during an early plateau.

## The runs

Hours and cost are per row (all runs in the row) and assume every run reaches its cap. Convergence stopping usually ends flat runs earlier.

| # | what | step | runs | cap | examples / run | h / run | h (row) | $ (row) | cumulative h |
|---|---|---|---|---|---|---|---|---|---|
| 1a | dense_flops L24, **hop1-only** stream, lr 3e-4 and 1e-3 | 0.29 s | 2 | 2,000 | 1.02M | 0.22 | 0.44 | 1.09 | 0.44 |
| 1b | dense_flops L24, hop1-only, best 1a lr: `--toy-supervision lm`; `--pos-enc nope` | 0.29 s | 2 | 2,000 | 1.02M | 0.22 | 0.44 | 1.09 | 0.87 |
| 1c | dense_flops L24, rebalanced mix, **LR sweep** 1e-4 / 3e-4 / 1e-3 | 0.29 s | 3 | 6,000 | 3.07M | 0.54 | 1.63 | 4.07 | 2.50 |
| 2 | **causal dense+workspace** L24, 8 slots, best 1c lr, seeds 0, 1 | 0.80 s | 2 | 4,000 | 2.05M | 0.94 | 1.89 | 4.72 | 4.39 |
| 3 | **dense_cot** L24, compact chain, best 1c lr | 0.40 s + 60 s/eval | 1 | 6,000 | 3.07M | 0.93 | 0.93 | 2.31 | 5.31 |
| 4a | **looped_clean**, lr 1e-3, then 3e-4 | 0.35 s | 2 | 4,000 | 2.05M | 0.44 | 0.89 | 2.22 | 6.20 |
| 4b | looped_clean, lr 1e-4 (**first cut**) | 0.35 s | 1 | 4,000 | 2.05M | 0.44 | 0.44 | 1.11 | 6.64 |
| 5a | **dense_perceiver** L24, 8 slots | 0.82 s | 1 | 4,000 | 2.05M | 0.97 | 0.97 | 2.41 | 7.61 |
| 5b | **dense_registers**, 8 registers, L41 (FLOP-matched to run 2) | 0.55 s | 1 | 4,000 | 2.05M | 0.67 | 0.67 | 1.66 | 8.27 |

The full table comes to 8.27 h ($20.7 of GPU). Without 4b it is **7.83 h ($19.6)**. If run 2 measures at 0.55 s rather than 0.80 s, run 2 drops from 1.89 h to 1.33 h and 4b fits.

### Phase 1: dense baseline (decides whether "dense fails" was a training problem)

```bash
# 1a  hop-1-only diagnostic: steps-to-99% (summary JSON `steps_to_target`, results table)
python train.py $COMMON --arms dense_flops --dense-layers 24 --seeds 0 --train-strata hop1 \
    --lr-sweep 3e-4,1e-3 --steps 2000 --eval-every 200 --converge-min-steps 1000

# 1b  same stream at the better 1a lr (LR below): answer-only vs LM loss, and RoPE vs NoPE
python train.py $COMMON --arms dense_flops --dense-layers 24 --seeds 0 --train-strata hop1 \
    --lr $LR --steps 2000 --eval-every 200 --converge-min-steps 1000 --toy-supervision lm
python train.py $COMMON --arms dense_flops --dense-layers 24 --seeds 0 --train-strata hop1 \
    --lr $LR --steps 2000 --eval-every 200 --converge-min-steps 1000 --pos-enc nope

# 1c  LR sweep on the hop-rebalanced mix (round-3 stream)
python train.py $COMMON --arms dense_flops --dense-layers 24 --seeds 0 --train-rebalance \
    --lr-sweep 1e-4,3e-4,1e-3 --steps 6000 --eval-every 500 --converge-min-steps 3000
```

How to read phase 1:

- **1a reaches 0.99 on hop1 quickly.** A one-step lookup is learnable, so the round-3 hop-1 failure came from the training mix, the loss or the LR, not from the format.
- **1a fails at both LRs, but 1b with `nope` learns.** Position encoding is the obstacle (the brief cites 2510.14095).
- **1a fails, but 1b with `lm` learns.** The answer-only signal is too sparse at this budget.
- **All three fail.** Suspect the token format. Re-run 1a with `--edge-order topological` (an existing format control) before anything else.
- **Choosing LR for phases 2, 3 and 5.** Take the 1c LR with the highest **lower Wilson bound** on hop1 at its final eval, **per seed**. Do not take the best mean.

### Phase 2: the causal workspace (the claim-bearing run)

```bash
python train.py $COMMON --arms dense_workspace --dense-layers 24 --n-slots 8 --seeds 0,1 \
    --train-rebalance --lr $LR --steps 4000 --eval-every 500 --converge-min-steps 2000
```

The workspace claim survives only if both seeds' hop-stratum lower Wilson bounds clear the copy baseline **and** the phase 1 dense arm does not. Even then it is preliminary: `claims_v2.md` asks for 5 seeds or more.

### Phase 3: CoT at published strength

```bash
python train.py $COMMON --arms dense_cot --dense-layers 24 --seeds 0 --train-rebalance \
    --lr $LR --steps 6000 --eval-every 500 --converge-min-steps 3000
```

- The eval CSV metrics are `answer` (free-running chain), `answer_gold_chain` (upper bound), `chain_step_tf`, `chain_step_free` and `chain_exact_free`.
- **The arm is valid only if `cot_valid` is true**, meaning `answer_gold_chain` is at least 0.95 on every stratum. This is printed at the end and recorded in `summary_toy.json`.
- If the arm is invalid, report it as a failed baseline, not as "dense+CoT fails".
- The v8 chain layout is compact (ANS immediately after the chain). The v7 layout padded the chain block with PAD tokens up to a fixed ANS position, so the model had to learn to emit runs of PAD before answering. That may explain round 3's 0.35–0.43.

### Phase 4: clean loop-only arm

```bash
python train.py $COMMON --arms looped_clean --seeds 0 --train-rebalance \
    --lr-sweep 1e-3,3e-4 --steps 4000 --eval-every 500 --converge-min-steps 2000
python train.py $COMMON --arms looped_clean --seeds 0 --train-rebalance \
    --lr-sweep 1e-4 --steps 4000 --eval-every 500 --converge-min-steps 2000      # 4b, first cut
```

Pass gate: `gate_copy` must be `pass` (nondesc and self both at least 0.9). A run that fails it is a **failed run** and is never evidence about recurrence. The training CSV logs `loop_cos_final` and `loop_state_rms` / `loop_update_rms` per pass. A `loop_cos_final` near 1 is the token-collapse signature (Geiping 2502.05171, Bad Run 1).

### Phase 5: bottleneck controls (matched slot count; FLOPs matched in 5b)

```bash
python train.py $COMMON --arms dense_perceiver --dense-layers 24 --n-slots 8 --seeds 0 \
    --train-rebalance --lr $LR --steps 4000 --eval-every 500 --converge-min-steps 2000
python train.py $COMMON --arms dense_registers --dense-layers 41 --n-registers 8 --seeds 0 \
    --train-rebalance --lr $LR --steps 4000 --eval-every 500 --converge-min-steps 2000
```

- `dense_perceiver` has the same parameters as the workspace arm and FLOPs within 1.3%.
- `dense_registers` at 41 layers is 17.75 vs 17.60 GFLOP/ex, but it is parameter-rich (about 198M).
- Claim "requires write competition" only if 5a and 5b both fail where run 2 succeeds (claims_v2.md).

## Not in the 8-hour budget (next month)

1. Slot-count sweep `--n-slots 1,2,4,8,16` for `dense_workspace`, one invocation per value, tagged `_S<n>`. At 16 slots expect about 1.2 s/step and twice the memory.
2. Seeds 2 to 4 for runs 1c (best LR), 2 and 3. The harness default is 3 seeds, and these runs use 1 or 2 only to fit the budget.
3. A dense arm FLOP-matched to run 2 without registers (`--dense-layers 41`).
4. Re-running the looped CARMA arms (grounded / ablated) with the causal workspace. The engine runs per position from the DO-value token; budget about 0.9 s/step.
5. `--moe-compute exact` replicates of the decisive run, if a reviewer asks for bitwise causality during training. The sparse MoE path is bounded at < 1e-4 by the start-up probe; observed values are 0 to 1.5e-6.

## After the runs

```bash
python train.py --report logs_v8        # logs_v8/results_toy.md: per arm, per run, per seed
python train.py --audit ckpt_v8/toy_dense_workspace_seed0_S8_L24_latest.pt --audit-out audit_v8.csv
```

- Every table cell is accuracy [Wilson 95%] with n, and the copy-baseline row sits above it. Seeds are never pooled.
- `--audit` is also the tool for the round-3 checkpoints. It rebuilds the pre-v8 non-causal architecture and its exact eval sets, using the 400-draw budget and the early stop.
