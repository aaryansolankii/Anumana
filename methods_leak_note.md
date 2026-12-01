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

---

# Second artefact: an unidentifiable task (hidden edge weights), and the oracle guard

*Added with harness v9, 1 Dec 2026. This section is independent of the leak above: the leak let some arms read the answer; this artefact made the answer impossible to compute for every arm.*

**Mechanism.**

- The toy world is an additive-noise SCM over Z_K: `z_j = (Σ_i w_ij z_i + u_j) mod K`, with each edge weight `w_ij` drawn uniformly from {1..K−1} and each noise `u_j` uniformly from {0..K−1}.
- Through harness v8 the generator sampled W but the token sequence listed each edge as `(VAR_i, VAR_j)` only. The weights never reached the model.
- For any choice of W there is exactly one U that reproduces the observed values, and U is uniform. The likelihood of the observed values is therefore the same for every W, so the posterior over W given the input equals the prior. The input carries no information about the weights.
- The queried counterfactual is `z_y + T_xy · (v − z_x) mod K`, where `T_xy` is the sum over directed paths x→y of the products of their weights. Without W, `T_xy` is undetermined whenever y is a proper descendant of x.
- Two strata are unaffected: non-descendant queries (answer = observed value) and self queries (answer = the do-value). Every hop ≥ 1 stratum is unidentifiable.
- The chain-of-thought arm was affected in the same way: its chain lists post-intervention values, which depend on W.

**Bayes ceiling.** An oracle that reads only the model input can do no better than predict the posterior mode. It is estimated by Monte Carlo: W is resampled from its prior, U is re-abducted to fit the observed values, the query is answered, and the most frequent answer is returned. Accuracy [Wilson 95%], 256 weight draws per example, fresh sets:

| world | nondesc | self | hop1 | hop2 | hop3+ |
|---|---|---|---|---|---|
| N=12, K=5, E≤24 | 1.000 (n=2398) | 1.000 (n=2025) | 0.390 [0.369, 0.412] (n=2024) | 0.396 [0.375, 0.417] (n=2019) | 0.404 [0.382, 0.425] (n=2002) |
| N=20, K=5, E≤40 | 1.000 (n=891) | 1.000 (n=512) | 0.359 [0.319, 0.402] (n=504) | 0.378 [0.337, 0.420] (n=516) | 0.373 [0.332, 0.416] (n=501) |

- On the harness's own fixed N=12 evaluation set (seed 12345; 214 / 210 / 205 hop examples; 64 draws) the ceilings are 0.379 / 0.390 / 0.361.
- A closed form for a single path at K=5 agrees: the do-value equals the observed value with probability 1/K, in which case the answer is certain; otherwise it is uniform over K−1 values. That gives 0.2 + 0.8/4 = 0.40.
- The build brief's own estimate was about 0.42 / 0.38 / 0.45. Its hop2 figure is inside this table's interval; hop1 is 0.01 and hop3+ 0.025 above the upper bounds. The brief's sample size and number of weight draws are not known here, so quote the table above or re-run the brief's estimate at this sample size.
- The copy baseline on these strata is 0.23–0.27, so the ceiling sits only 0.13–0.16 above the floor.

**What the earlier runs measured.**

| run (as reported in the v9 build brief) | hop1 | hop2 | hop3+ |
|---|---|---|---|
| dense, 5× run | 0.39 | 0.43 | 0.39 |
| dense, v8, lr 1e-4 | 0.32 | 0.42 | 0.34 |
| Bayes ceiling (table above, N=12) | 0.39 | 0.40 | 0.40 |

- **Every earlier dense accuracy plateau on a hop stratum was the task's ceiling, not a baseline weakness.** No training recipe, depth, learning rate or data scale could have moved it. This applies to every harness version through v8 and to every arm, including chain of thought.
- It also changes the reading of the first artefact. An arm that scored 1.00 on hop strata was not solving a task the dense arms failed; it was exceeding a ceiling of about 0.4, which is possible only by reading the answer.
- One observation is **not** explained by the ceiling. The brief reports that dense trained on hop1 only stayed at a loss of ln 5 = 1.609 nats under four settings. The Bayes-optimal hop1 loss under hidden weights is 1.17 nats (n=522; single-path closed form 0.8·ln 4 = 1.11). A loss of ln 5 is a uniform guess. Those runs had not learned even the learnable part of the task (when the do-value equals the observed value, answer with the observed value), whereas the mixed-stream runs in the table above did reach the ceiling. A hop1-only stream has no copy strata from which to learn value retrieval first. Whether dense learns hop1 from that stream once the task is identifiable is what phase 0 of `run_plan_v9.md` tests; it is not established here.

**The fix (harness v9).**

1. **Weights in the tokens.** `--edge-weights shown` (default) writes each edge as the triple `(VAR_i, VAR_j, WGT_w)`, with K−1 new weight tokens. The input grows by one token per edge slot (69 → 93 tokens at N=12, E=24).
   - `unit` sets every weight to 1 and keeps the v8 format.
   - `hidden` is the v8 task. It is kept so that v8 checkpoints load and can be audited, and the harness refuses to train on it without `--allow-unidentifiable`.
   - The generator's random stream is the same in all three modes. `hidden` reproduces v8 sequences token for token, and `shown` with its weight column deleted equals `hidden`.
2. **An oracle that reads only the model input.** `toy_oracle` is pure Python. It receives a list of token ids and the token-id layout, parses the sequence by its marker tokens, sorts the edge list topologically, abducts U, applies the intervention and propagates. It receives no generator array.
   - Its per-stratum accuracy on the fixed evaluation sets is printed at start-up and beside the copy baseline at every evaluation, and logged as `oracle_ceiling`.
   - For `shown` and `unit` it must be exactly 1.0 on every stratum. Anything less is a hard error before step 0, like the causality guard.
   - For `hidden` it is the Monte Carlo Bayes ceiling above.
3. **The same check on every other task.** Maze, Sudoku and arithmetic each have a prompt-only solver, which reads the tokens before the first scored position. The maze solver counts shortest paths and the Sudoku solver counts solutions, so an ambiguous target scores as a miss. All three score 1.0 on every stratum: none has a hidden parameter.
4. **A further case found by the oracle.** With `--hide-order`, the chain-of-thought targets list the affected variables in true topological order, which relabelled tokens do not determine. The answer stays identifiable (oracle 1.000), but the oracle reproduces only 42% of gold chains. The harness refuses `dense_cot` with `--hide-order`.
5. **Tests (section M, 32 checks).** They cover:
   - oracle accuracy of exactly 1.0 on every stratum for `shown` and `unit`, across six format variants (default, hidden order, topological edge order, the N=20 world, K=8, chain of thought);
   - the `hidden` ceiling;
   - two negative controls: rewriting every weight token to 1 in the input drops the oracle to 0.34–0.39 on hop strata, and a world that hides its weights under a `unit` label is refused before step 0;
   - loading and auditing a checkpoint whose saved arguments predate the flag.

**What this licenses.**

- No toy accuracy from harness v8 or earlier may be cited as evidence about any architecture, in either direction. That includes the "dense fails on hop-1" observation and the dense-plus-chain-of-thought result.
- Results count only from runs whose log shows `causal_probe_dlogit` of 0.0 **and** an oracle ceiling of 1.000 on every stratum.
- A reported accuracy should be read against two numbers from the same examples: the copy baseline (floor) and the oracle ceiling.
- The general check is cheap and task-agnostic: before training, score a solver that sees exactly what the model sees.
