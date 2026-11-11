# Methods note: answer-token leakage through a non-causal slot workspace, and the fix

**Mechanism.**

- The workspace write in harnesses up to v7 was the Slot Attention update. For each token, attention logits from slot queries were softmax-normalised over the slots. Each slot then became the attention-weighted mean of **all T** token values. The resulting slot set was broadcast back to **every** position through cross-attention.
- Within a decoder, every position therefore received a function of every later token.
- The toy task was scored teacher-forced. The full sequence `… QRY VAR_y ANS VAL_a EOS`, including the answer value at `ans_pos`, was fed to the model, and the logit at the ANS cue (`ans_pos − 1`) was read.
- Any arm containing the workspace could therefore copy the answer: dense+workspace, the looped core, its untied variant, and the engine-ablated loop.
- This is a known leak class:
  - ABC (2110.02488, app. A.5) documents it for Goyal's shared workspace and for Luna;
  - Luna (2106.01540) states it for its pack attention;
  - Perceiver AR (2202.07765) is the causal-masking template;
  - 2610.31522 audits summary-broadcast modules for false teacher-forced gains.

**Audit 1: perturbation at initialisation** (v7 code; only the answer token is changed).

| arm | max \|Δ logit\| at ANS cue | max \|Δ logit\| at any position before the answer | causal |
|---|---|---|---|
| dense+workspace | 0.259 | 0.755 | no |
| looped core (grounded) | 0.163 | 0.163 | no |
| looped, untied | 0.037 | 0.061 | no |
| looped, engine ablated | 0.033 | 0.096 | no |
| dense, params-matched / FLOP-matched | 0.0 / 0.0 | 0.0 / 0.0 | yes |
| looped, stripped (no workspace) | 0.0 | 0.0 | yes |

**Audit 2: trained models, with the answer token true, corrupted to a different value, or replaced by PAD.**

| model | true | corrupted | follows the corrupted value | PAD |
|---|---|---|---|---|
| CPU probe (tiny, 600 steps, batch 32, lr 1e-3, 512 ex): dense_flops | 0.229 | 0.229 | 0.178 | 0.229 |
| CPU probe: dense+workspace | 0.789 | 0.072 | 0.791 | 0.211 |
| Round-3 GPU checkpoints (A100, 6,000 steps, batch 512): dense+workspace, looped core | — | — | 1.00 | 0.22 / 0.25 |
| Round-3 GPU checkpoints: dense, stripped loop | invariant | invariant | — | invariant |

The round-3 row restates the summary in the v8 build brief. Insert its per-stratum table, with Wilson intervals, from the audit output before submission.

Every arm that reported 1.00 in round 3 was a leaking arm. With the answer blanked, the workspace arms fall to chance (1/K = 0.20 with K = 5), which is below the per-stratum copy baseline.

**The fix (harness v8).**

1. **No answer in the input.** Toy inputs are truncated at the ANS cue, which is the last input position, and its logit is read. The harness asserts this on the first batch.
   - Supervision is cross-entropy at the cue only, for every arm. There is no LM loss over the prefix, so no arm can gain from pooling within the prefix either.
   - CoT is supervised on its chain tokens plus the answer. Its chain is generated freely at evaluation.
2. **A causal workspace.**
   - Queries come from the position-independent initial slots, with one write iteration. The competition softmax over slots is then a per-token quantity, and position t gets its own slot state, `slots_t = Σ_{j≤t} w_j v_j / Σ_{j≤t} w_j`.
   - The broadcast at t reads `slots_t`. The per-position state carries across loops and layers.
   - The GRU gate and extra write iterations are disabled. Queries from the carried state would make the competition depend on the reading position, so an exact version would cost O(T²·S·D).
   - Memory is O(T·S·D) per visit. Decoders refuse to construct the non-causal module; only the checkpoint audit may rebuild it.
3. **Two further leak paths found while building v8.**
   - CARMA's causal engine received the graph and do() parsed from the *whole* sequence at every position. It now runs per position, and only from the DO-value token onward.
   - The PonderNet halting probability was mean-pooled over all T positions, so the per-depth loss weighting read future tokens. This affected training only; logits were not affected. Halting is now per position.
4. **A test that fails on any leak.** Tests section L perturbs every token after position p, for every p, and requires the logits at positions ≤ p (and p_halt) to move by **exactly 0.0** in fp32.
   - This holds for all 11 arms on both the toy task (with the answer and gold chain present) and maze, with noise-perturbed weights. Zero-initialised branches would hide a leak at init.
   - The same probe flags the rebuilt pre-v8 arms: max |Δ| is 2.26 (dense+workspace), 0.89 (grounded) and 0.62 (untied).
   - The probe also runs before step 0 of every training run and is a hard error.
   - Sparse MoE is not bitwise invariant. Its expert GEMMs process a routing-dependent set of rows, which gives rounding differences of up to 1.5e-6 (0.0 in the final suite run). The probe therefore runs MoE in an exact mode, and it bounds the sparse path separately.
5. **Denominators.** The v7 fixed-eval builder stopped drawing at the first 512-example batch that contained no member of an under-filled stratum. That is why N=12 hop3+ held 135 examples rather than 200; the v7 rule reproduces 135 exactly. v8 reaches 205, and every accuracy is printed next to its stratum's copy baseline.

**What this licenses.** The leak audit is a methods contribution. No workspace or loop result from round 3 or earlier may be cited. Results from v8 count only for checkpoints whose `causal_probe_dlogit` is 0.0. The `--audit` table, read alongside the copy baseline, is the evidence a reviewer should be shown.
