#!/usr/bin/env python3
"""CARMA training harness -- single-GPU GCP VM, Spot-safe.

THIS SCRIPT LAUNCHES NOTHING BY ITSELF. It is the runnable artifact; starting a
run is a deliberate act (`python train.py --task text ...`).

=============================================================================
v9.3 -- DESIGN D2 OF research_v10.md: TWO KEY-ADDRESSED MEMORY ARMS. Every
existing arm, the task, the eval sets and the CSV columns are unchanged.
  * looped_clean_sum and looped_clean_mean are looped_clean plus ONE module,
    KeyMemory, visited once per loop pass where looped_clean_ws visits its
    workspace: on the core output, inside the loop branch, before N_post and
    the 1/R scale. With h = the core output at each position:
        beta_j = sigmoid(w_beta . h_j)          k_j = W_k h_j / ||W_k h_j||
        v_j    = W_v h_j                        q_t = W_q h_t / ||W_q h_t||
        F_t    = sum_{j<=t} beta_j v_j k_j^T    (d_k = 32, d_v = 64)
        o_t    = F_t q_t                        (sum: NO normalisation)
        h_t   <- h_t + gamma * W_o o_t          (gamma a learned scalar, init 1)
    looped_clean_mean differs in one line: o_t = F_t q_t / (eps + sum_{j<=t}
    beta_j |k_j . q_t|), eps = 1e-6. The memory is recomputed from the current
    states on every pass (no state carried between passes). Computed as
    S[t, j] = beta_j (k_j . q_t) for j <= t (exact zeros above the diagonal)
    and o = S v, which equals F_t q_t without materialising F.
  * Init: LoopedClean's parameters and the global RNG stream are those of
    looped_clean (the memory is drawn from a private generator); W_o is zero
    under --out-init zero, so both arms start as looped_clean's function.
    close_memory_() sets gamma = 0: the logits are then looped_clean's.
  * Budget: about +0.4% parameters and about +0.7% FLOPs at the small preset
    (measured and printed against looped_clean at start-up), so looped_clean
    at the same R is the fair control.
  * --rescore: cells_<tag>.csv gains longest-path strata (column L_stratum;
    rows L=0..L>=5 x delta), and the log and rescore_<tag>.json carry the
    headline cells P>=3 and L>=5 (delta != 0 and all) with Wilson intervals.
  * --args-from CKPT: take every run setting from a checkpoint's saved
    arguments except --arms, --seeds, --ckpt-dir, --log-dir and --device;
    options given explicitly on the command line win. For running a new arm
    with the exact flags of an existing run.

=============================================================================
v9.2.1 -- --rescore CONTROLS ONLY. No model, task, eval-set or training change.
  * The per-pass readout control runs in strict fp32: autocast off and TF32
    matmuls off (on cuda the rest of --rescore keeps the training evals' TF32
    numerics). The last-pass readout is compared with a separate EAGER fp32
    forward of the same model. Pass if max |readout logits - model logits| <=
    READOUT_STRICT_BOUND (1e-4). Otherwise pass only if it is <=
    READOUT_RELAXED_BOUND (1e-2) AND the last-pass readout gives the model's
    answer on every example (last_pass_equals_model_answer == 1.0, both read
    with the model's own rule: full-vocabulary argmax, clamped to the value
    range). On a GPU under v9.2 the gap was 1.9e-3 to 2.8e-3 with TF32 on.
  * Controls never stop a rescore before its files exist. The causality probe,
    the oracle guard, the path-identity check and the readout control are
    evaluated, every output file is written, failures go into
    rescore_<tag>.json ("control_failures") and a WARNING line, and only then
    does the process exit non-zero (status 4; after all checkpoints of the
    call). Incompatible inputs (not a toy checkpoint, pre-v8 checkpoint,
    world larger than the vocabulary) are still refused before scoring.
  * Output directory default: rescore_v9.2.1/ beside checkpoints/.

=============================================================================
v9.2 -- PER-EXAMPLE SCORING AND --rescore (experiment 1 of research_v10.md).
No model, task, loss or training-stream change; every v9.1 arm is bit-identical.

  * Under unit weights the toy answer is z_y + P(x->y) * (v - z_x) mod K, P =
    the number of directed x->y paths: the task is path counting. `path_stats`
    computes, from the MODEL-INPUT TOKENS of one example (label space, pure
    Python, nothing after the queried variable is read): P, the longest path
    L, the shortest path (the hop stratum), delta = v - z_x, the copy answer
    z_y, the SINGLE-SHIFT answer z_y + delta for any descendant ("reachable,
    so shift once": ignores multiplicity), and the truncated answers
    z_y + P_{<=k} * delta for k = 1..6 (paths of at most k edges). With shown
    weights P_{<=k} is the weighted path sum, so the identity still holds.
    P counts the empty path, so a self query has P = 1, L = 0.
  * Every fixed eval set carries these per example. Eval rows gain the strata
    P=0, P=1, P=2, P>=3 beside the hop strata (metric `answer` only) and a
    `single_shift` metric: the heuristic's accuracy on each stratum, printed
    and reported beside the copy baseline and the oracle ceiling. The CSV
    COLUMNS are unchanged (new rows, not new columns), so v9.2 appends to
    v9 / v9.1 eval files and --report reads all three.
  * MultiPathEvalSet: a fixed set (own seed) with >= 400 queries of P >= 2 in
    each of hop1 / hop2 / hop3plus, where the single-shift answer is wrong
    unless P = 1 mod K or delta = 0. Metrics `answer_multipath` /
    `single_shift_multipath`. Scored by --rescore; --eval-multipath adds it
    to the evals of a training run.
  * --rescore CKPT...: evaluation only. Rebuilds the checkpoint's model from
    its saved arguments, runs the causality probe and the oracle guard, scores
    the run's own fixed sets (so the `answer` rows reproduce its final eval,
    which is checked against the run's eval CSV when that is found), the
    multi-path set and any further --eval-vars worlds that fit the checkpoint's
    vocabulary (--eval-vars 8: a smaller world, every token trained, every
    positional offset moved), and writes eval rows, a per-example CSV, an
    error-decomposition table and, for the clean looped arms, a per-pass
    readout table with an untrained-model control. Nothing is trained and
    the checkpoint and its run directory are not written to.
  * Per-pass readout (looped_clean, looped_clean_ws): coda + final norm + head
    applied to the state after each pass of the SAME R-pass forward, scored
    against the gold answer, the truncated answers, single shift and copy.
    This is not --eval-loops r, which runs r passes with the branch scaled by
    1/r: a different computation for r < R. --rescore reports both.

=============================================================================
v9.1 -- ONE NEW ARM, NOTHING ELSE CHANGES. looped_clean_ws is looped_clean
plus the v8 causal prefix-cumulative slot workspace (the module dense_workspace
uses; --n-slots defaults to 8 for this arm), visited once per loop pass on the
shared core's output, inside the sandwich-normed 1/R branch. The loop is ONE
forward shared by both arms (LoopedClean.forward; LoopedCleanWS only fills two
hooks), the shared parameters are bit-identical under the same seed, and with
the workspace's broadcast gate forced to zero the logits are looped_clean's.
The task, the eval sets, the CSV columns and every v9 arm are untouched, so v9
and v9.1 rows are comparable and --report reads both (REPORT_HARNESS_VERSIONS).
run_plan_v9.md, "Phase W".

=============================================================================
v9 -- IDENTIFIABLE TOY TASK (supersedes every v8 and earlier toy number; see
methods_leak_note.md, "Second artefact"). The models are those of v8; the
TASK changed:

  * Up to v8, SCMWorld sampled edge weights W ~ U{1..K-1} and never wrote them
    into the tokens. u_j absorbs any W, so the posterior over W given the
    input is the prior, and every hop>=1 stratum had a Bayes ceiling near 0.4
    (K=5). Every earlier dense "plateau" was that ceiling, not a baseline
    weakness; the chain-of-thought targets depended on W in the same way.
  * --edge-weights shown (default): each edge is the triple (VAR_i, VAR_j,
    WGT_w) with K-1 new weight tokens; unused slots are PAD PAD PAD; T grows
    by --toy-max-edges (N=12, E=24: 71 -> 95 tokens, model input 69 -> 93).
    unit: W = A, v8 format. hidden: the v8 task, kept only so v8 checkpoints
    load; training on it requires --allow-unidentifiable.
  * IDENTIFIABILITY GUARD. `toy_oracle` is pure Python and reads only the
    model-input tokens (a list of ints, parsed by its marker tokens; no
    generator array, no offsets). Its per-stratum accuracy on the fixed eval
    sets is printed at start-up and beside the copy baseline at every eval,
    logged as `oracle_ceiling`, and must be exactly 1.0 on every stratum for
    shown / unit or the run is refused. For hidden it is the Monte Carlo
    Bayes ceiling (--oracle-samples draws of W from the prior, U re-abducted).
    maze / sudoku / arith carry the same guard through tasks.oracle_exact
    (prompt-only solvers that COUNT shortest paths and Sudoku solutions).
    dense_cot's gold chain is checked the same way; under --hide-order its
    order is not determined by the tokens and that combination is refused.
  * --gate hop1:0.99 makes a run a pass/fail gate (process exit status 3).
  * Kept from v8, unchanged: answer-free input, causal workspace, per-position
    engine and halting, the causality guard, both GPU fixes, every v8 flag.
  * v8 checkpoints: --audit loads them as hidden (its table gains
    `oracle_ceiling`); --resume continues one only under --edge-weights hidden
    --allow-unidentifiable. Tags gain _w-unit / _w-hidden; shown is untagged.
    A CSV left by an earlier harness is never appended to (a _v9 file is
    written beside it).

v9 recipes (run_plan_v9.md, ~8 A100-hours). Phase 0 is a SANITY GATE: nothing
else is launched until dense L24 reaches >= 0.99 on hop1.

    COMMON="--task toy --preset small --batch 512 --toy-vars 12 --toy-values 5 \
            --toy-max-edges 24 --edge-weights shown --eval-vars 20 --eval-per-stratum 200 \
            --residual-init match --weight-decay 0.1 --warmup 300 \
            --ckpt-dir ckpt_v9 --log-dir logs_v9"
    # 0. gate (exit status 3 = stop and diagnose)
    python train.py $COMMON --arms dense_flops --dense-layers 24 --seeds 0 \
        --train-strata hop1 --lr 3e-4 --steps 4000 --eval-every 200 \
        --converge-min-steps 4000 --gate hop1:0.99
    # 1-5. the v8 recipes below with this $COMMON (run_plan_v9.md re-budgets
    # them for the longer input and pins dense_registers at 42 layers)
    python train.py --report logs_v9
    python train.py --audit ckpt_v9/*_latest.pt --audit-out audit_v9.csv
=============================================================================

=============================================================================
v8 -- LEAK-PROOF HARNESS (supersedes every earlier toy result; see
methods_leak_note.md). What changed, for every arm and every task:

  * Toy input is TRUNCATED AT THE ANS CUE: the answer token is never in the
    model input (asserted on the first batch). --toy-supervision answer (the
    default, all arms) is CE at the cue only -- no LM loss over the prefix.
    dense_cot: loss on the chain tokens + the answer; compact layout (ANS
    right after the chain). --toy-supervision lm is the diagnostic prefix LM.
  * Causal workspace (workspace.causal=True, the default; decoders refuse the
    old one): per-position slot states from a prefix-cumulative write,
    slots_t = cumsum_{j<=t}(w v) / cumsum_{j<=t}(w), one write iteration,
    queries from the position-independent initial slots, no GRU (carma/
    workspace.py says why). Slots carry across loops per position. Memory
    O(T*S*D) per visit. --ws-mlp token is a cheaper write-MLP placement.
  * CARMA's causal engine receives the parsed graph/do() only from the DO
    value token onward (world.causal_from); halting is per position (the
    pooled v7 halting made the PonderNet weighting read future tokens).
  * A CAUSALITY GUARD runs before step 0 of every run: tokens after p are
    perturbed and logits at <= p (and p_halt) must move by exactly 0.0 in
    fp32, on a noise-perturbed CPU copy (zero-initialised branches would hide
    a leak at init). Failure is a hard error. Sparse MoE kernel rounding
    (~1e-6, routing-dependent GEMM row sets) is bounded separately at 1e-4;
    --moe-compute exact is bitwise.
  * Eval: the fixed-set builder no longer stops at the first batch lacking an
    under-filled stratum (why N=12 hop3plus held 135, not 200); per-stratum
    copy baseline printed beside every accuracy; long-format CSV gains
    `metric`, `examples_seen`, `lr`, `n_slots`; `--report` writes per-arm,
    per-seed tables with Wilson intervals, never pooled.
  * Baseline repairs: --lr-sweep, --out-init zero (default), convergence
    stopping on a SEPARATE monitor set (--converge-patience/-delta/-min-steps,
    --steps is the cap), --train-strata hop1 + --target-acc (steps-to-99%),
    --pos-enc nope, --dense-layers, examples_seen logged everywhere.
  * New arms: looped_clean (plain CE, full BPTT, loop branch x 1/R, sandwich
    norm, copy-strata pass gate), dense_perceiver (causal Perceiver/ISAB
    bottleneck, softmax over tokens, no competition), dense_registers (causal
    register tokens; default count = slot count).
  * --audit CKPT... (ported from leak_audit.py): any harness version, true /
    corrupted / PAD answer / truncated input, per-stratum Wilson intervals.
  Pre-v8 checkpoints cannot be resumed (aborts with a pointer to --audit).

v8 recipes (run_plan_v8.md sized them for ~8 A100-hours on the 69-token v8
input; with v9's $COMMON they are phases 1-5 of run_plan_v9.md):

    COMMON="--task toy --preset small --batch 512 --toy-vars 12 --toy-values 5 \
            --toy-max-edges 24 --eval-vars 20 --eval-per-stratum 200 \
            --residual-init match --weight-decay 0.1 --warmup 300 \
            --ckpt-dir ckpt_v8 --log-dir logs_v8"
    # 1. dense diagnostics (round-3 depth pinned)
    python train.py $COMMON --arms dense_flops --dense-layers 24 --seeds 0 \
        --train-strata hop1 --lr-sweep 3e-4,1e-3 --steps 2000 --eval-every 200 \
        --converge-min-steps 1000
    python train.py $COMMON --arms dense_flops --dense-layers 24 --seeds 0 \
        --train-strata hop1 --lr $LR --steps 2000 --eval-every 200 --toy-supervision lm
    python train.py $COMMON --arms dense_flops --dense-layers 24 --seeds 0 \
        --train-strata hop1 --lr $LR --steps 2000 --eval-every 200 --pos-enc nope
    python train.py $COMMON --arms dense_flops --dense-layers 24 --seeds 0 --train-rebalance \
        --lr-sweep 1e-4,3e-4,1e-3 --steps 6000 --eval-every 500 --converge-min-steps 3000
    # 2. causal dense+workspace, 8 slots, 2 seeds
    python train.py $COMMON --arms dense_workspace --dense-layers 24 --n-slots 8 --seeds 0,1 \
        --train-rebalance --lr $LR --steps 4000 --eval-every 500 --converge-min-steps 2000
    # 3. CoT (valid only if the gold-chain upper bound >= 0.95: `cot_valid`)
    python train.py $COMMON --arms dense_cot --dense-layers 24 --seeds 0 --train-rebalance \
        --lr $LR --steps 6000 --eval-every 500 --converge-min-steps 3000
    # 4. clean loop (a run that fails the copy gate is a FAILED run)
    python train.py $COMMON --arms looped_clean --seeds 0 --train-rebalance \
        --lr-sweep 1e-3,3e-4,1e-4 --steps 4000 --eval-every 500 --converge-min-steps 2000
    # 5. bottleneck controls: matched slots; registers depth-matched to run 2's FLOPs
    python train.py $COMMON --arms dense_perceiver --dense-layers 24 --n-slots 8 --seeds 0 \
        --train-rebalance --lr $LR --steps 4000 --eval-every 500
    python train.py $COMMON --arms dense_registers --dense-layers 41 --n-registers 8 --seeds 0 \
        --train-rebalance --lr $LR --steps 4000 --eval-every 500
    # slot-count sweep (outside the 8-hour budget): one call per S in 1 2 4 8 16
    python train.py $COMMON --arms dense_workspace --dense-layers 24 --n-slots $S --seeds 0,1,2 \
        --train-rebalance --lr $LR --steps 4000 --eval-every 500
    # afterwards
    python train.py --report logs_v8
    python train.py --audit ckpt_v8/*_latest.pt --audit-out audit_v8.csv

FLOP note: with per-position slot states the looped CARMA arm costs more
than in v7, so auto FLOP-matching sizes dense_flops to 37 (8 slots) / 49
(16 slots) layers instead of 24; the recipes pin --dense-layers 24 and say so.
=============================================================================

Eleven arms. The first four are the original comparison; the rest are the
attribution controls a reviewer demands before "dense cannot, looped can".

  grounded         full looped model, causal engine on, graph read from TOKENS.
  ablated          same, engine REMOVED (not built and zeroed; its loss columns
                   are absent, never 0.0). --match-params widens its FFN to the
                   engine arm's parameter count so "faster without the engine"
                   is separable from "lighter".
  dense_params     dense transformer, same primitives, PARAMETER-matched.
  dense_flops      dense transformer, forward-FLOP-matched (deeper).
  dense_cot        dense_flops architecture, trained with the ORACLE CHAIN as
                   extra targets: every affected variable's post-intervention
                   value in topological order, as tokens, before the answer.
                   At evaluation the chain is GENERATED greedily and the token
                   the model emits after its own ANS cue is scored. Its token
                   budget per example is printed beside the other arms' and
                   logged as `tokens_per_example` / `chain_tokens`.
  dense_workspace  dense_flops plus the slot-competition workspace, visited
                   every n_core_layers blocks (Niu 2606.20737's control: if a
                   dense model with a re-readable shared memory closes the gap,
                   the loop was not the operative factor).
  looped_stripped  the loop with workspace, MoE and PonderNet OFF; loop-index
                   embedding kept. Attributes the gain to the loop alone.
  looped_untied    same effective depth, weights UNTIED per loop (R copies of
                   the core). The only control separating recurrence from depth.
  looped_clean     (v8) the clean loop-only control: plain CE, no auxiliary
                   losses, full backprop through all R passes, loop branch
                   scaled by 1/R, sandwich norm; logs token-wise cosine of the
                   final loop state and per-pass residual RMS; must pass the
                   copy-strata gate or it is reported as a failed run.
  looped_clean_sum / looped_clean_mean (v9.3) looped_clean + a key-addressed
                   memory visited once per pass (sum read / normalised read);
                   one module differs from looped_clean, one line between them.
  looped_clean_ws  (v9.1) looped_clean + the causal slot-competition workspace
                   (dense_workspace's module, 8 slots unless --n-slots), visited
                   once per loop pass. The ONLY difference from looped_clean is
                   the workspace; same copy-strata gate. It costs parameters and
                   FLOPs, printed against looped_clean at start-up.
  dense_perceiver  (v8) dense_flops + a causal Perceiver/ISAB bottleneck at the
                   same slot count: softmax over tokens <= t, no competition.
  dense_registers  (v8) dense trunk + causal register tokens (count = slots).

Every arm prints its parameter count, MEASURED forward FLOPs per example
(torch FlopCounterMode on one real example -- the same instrument for every
arm) and tokens per example at start-up, and logs them per row.

FORMAT CONTROLS, applied identically to all arms:
  --edge-weights shown|unit|hidden    (v9) whether the SCM's edge weights are
                                      in the tokens; see the v9 block above
  --edge-order shuffled|topological   edge-list token order (default shuffled,
                                      the behaviour of every earlier run)
  --hide-order                        variables relabelled by a random
                                      permutation per example, so topological
                                      order is not readable from the indices

TRAINING-DISTRIBUTION AND INITIALISATION CONTROLS (all default OFF = earlier runs):
  --train-rebalance        toy TRAINING stream rebalanced by rejection sampling
                           to ~25% each of {non-descendant/null, hop1, hop2,
                           hop>=3} (native mix: 78-85% non-descendant, 1-2%
                           hop>=3 -- the skew arXiv:2412.04703 shows blocks a
                           dense model from learning deep search). Evaluation
                           is UNCHANGED (fixed sets still drawn natively). The
                           realised mix is printed on the first batch and
                           logged as `train_mix`; an under-fillable stratum
                           warns and is topped up with native draws. Cost
                           ~40-50 ms CPU per batch of 32 (a ~600-900 draw pool),
                           hidden by --sampler-workers (default 4) processes that
                           generate batches ahead of the step over an
                           authenticated localhost connection, --sampler-depth (4)
                           batches in flight each. Batch i is seeded from
                           SeedSequence(seed, spawn_key=(i,)), so the stream is a
                           function of (seed, step) only: identical for every
                           worker count including 0 (in-process), identical for
                           every arm, and resumed from the checkpoint step without
                           replay. Workers are spawn-started daemons closed after
                           the loop and at exit.
  --residual-init          n_res in the 1/sqrt(2 n_res) damping of residual
                           output projections.
      param_depth          each arm's own layer count (earlier runs: looped
                           1/sqrt(2*8)=0.25, dense_flops 1/sqrt(2*24)=0.14 --
                           an uncontrolled asymmetry favouring the loop)
      effective_depth      blocks actually traversed: looped arms use
                           prelude + R*core + coda (also looped_untied, whose
                           base class counts one core); dense arms unchanged
      match                the looped arm's effective depth for EVERY arm, so
                           the init scale is identical across the matrix
  --loop-embed             learned (r_max-row table; earlier runs) or
                           sinusoidal (fixed code + one gain; defined for any
                           loop index, so the model can be RUN deeper than it
                           was trained). Only sinusoidal permits --eval-loops
                           above --r; a learned table clamps n_steps to r_max.
  --eval-loops 4 8 12      looped arms are scored at each depth; one eval row
                           per (step, eval_vars, n_loops, stratum). Dense arms
                           get a single pass with n_loops blank.
  --preset small_r6        the reference shape at R=6 (--r defaults to 6 for the
                           *_r6 presets, 4 otherwise). arXiv:2604.07822 finds
                           depth extrapolation only for training R > 4.
Every arm prints `residual init <mode>: n_res <n> scale <s>` and its loop
embedding kind beside params/FLOPs; all four settings are stamped into every
training and eval row. Resuming a checkpoint written under a different value of
any of them (or of --r/--preset/--d-model/--n-core/--match-params/--edge-order/
--hide-order/--toy-vars/--edge-weights) aborts with the offending flag named.

EVALUATION. A FIXED held-out set per world with >= --eval-per-stratum (200)
examples in every hop stratum, oversampled at generation under --eval-seed
(independent of the training seed, so every arm and seed is scored on the same
examples). Written in LONG format to logs/eval_<tag>.csv, one row per
(step, eval_vars, stratum) with columns

    n, acc, wilson_lo, wilson_hi, copy_baseline, chance, oracle_ceiling,
    tokens_per_example, chain_tokens, params, flops_per_example, ood,
    n_loops, train_loops, train_rebalance, residual_init, loop_embed,
    edge_weights

`copy_baseline` is the accuracy of answering with the queried node's observed
value (21-51% on multi-hop strata -- the real floor); `chance` is 1/K;
`oracle_ceiling` (v9) is the accuracy, on the same examples, of an oracle that
reads only the model-input tokens -- 1.0 when the task is identifiable.
--eval-vars 20 adds an out-of-distribution world (ood=1) evaluated with the
same vocabulary; the training CSV carries only the per-world totals as
eval_acc_N<n>. The old per-batch toy_acc_* columns remain for continuity but
are superseded by the eval file.

INFORMATION PARITY. Every arm sees exactly one thing: the token sequence. On the
toy task the reference graph and the intervention are encoded IN the tokens, and
CARMA's a_given / do_mask / do_values are PARSED BACK OUT of them by
`SCMWorld.graph_tokens` / `intervention_tokens` -- the generator's own arrays
never reach the model. `SCMWorld.assert_parity` checks the decode against the
generator on the first batch of every run and aborts on mismatch. The edge count
is drawn uniformly from [0, --toy-max-edges] so every edge fits in the sequence
and nothing is withheld -- since v9 that includes the edge WEIGHTS, which
`SCMWorld.weight_tokens` parses back and assert_parity compares with the
generator's. a_given stays the binary adjacency for every CARMA arm: the
weights reach all arms the same way, as tokens. The single exception is --causal-supervision effect,
which adds oracle effect-magnitude labels the other arms structurally cannot
receive; it is OFF by default and stamped into every CSV row when on.

Tasks:
  --task toy      synthetic SCM world, freshly sampled every batch (no corpus to
                  overfit), with oracle counterfactual answers and hop-distance
                  strata so mean exit depth can be reported per stratum.
  --task text     memory-mapped uint16 token corpus. Build it with
                  `python prepare_data.py` (TinyStories, 8k byte-level BPE,
                  300M tokens by default). train.py cross-checks its --vocab
                  against data/meta.json and refuses to start on a mismatch.
  --task arith    multi-digit addition; stratified by CARRY COUNT, which is the
                  depth of the sequential dependency the model must resolve.
  --task maze     shortest path through a randomised-DFS perfect maze. The maze
                  is a spanning tree, so the shortest path is UNIQUE and an
                  exact-match metric is well defined.
  --task sudoku   4x4 or 9x9 with a verified-unique solution; only the cells
                  that were blank are scored, since copying the givens is not
                  reasoning.

The three procedural tasks live in tasks.py and generate fresh examples every
batch, like the SCM world. They are NOT part of the text suite -- that is a
language-modelling run -- and they take no side inputs at all, so information
parity across arms is automatic for them. Each reports token accuracy, exact-
match accuracy and mean exit depth per difficulty stratum.

Spot preemption: a checkpoint is written every --ckpt-minutes (default 20) and
immediately on SIGTERM/SIGINT, atomically via a temp file plus os.replace, with
model, optimiser, scheduler, step, token count, the data cursor and every RNG
state. `--resume auto` picks up the newest checkpoint for (task, arm, seed).

Smoke test (CPU, no GPU needed):
    python train.py --smoke --task toy
    python train.py --smoke --task text
Each runs 20 steps (10, checkpoint, resume, 10 more), then exits.

Data for the text suite:

    python prepare_data.py                      # 300M tokens, 8k vocab
    python prepare_data.py --sample-bytes 1048576 --out-dir data/sample \
        --tokenizer-bytes 1048576               # 1 MB smoke sample

Registered text suite -- 300M tokens, 8k vocab, R=4, PonderNet per-depth loss on
a 25% token subsample, bf16, torch.compile, fused attention:

    python train.py --task text --data data/train.bin \
        --tokens 300000000 --vocab 8192 --block 1024 --r 4 --subsample 0.25 \
        --batch 16 --accum 2 --arms grounded,ablated,dense --seeds 0,1,2

Full control matrix on the easy world (12 vars, K=5, <=24 edges), evaluated
in-distribution and on 20-variable graphs, 3 seeds. One line per arm so each
can be its own Spot VM; identical flags so the eval sets are identical:

    COMMON="--task toy --steps 50000 --batch 32 --toy-vars 12 --toy-values 5 \
            --toy-max-edges 24 --eval-vars 20 --eval-per-stratum 200 --eval-every 1000 \
            --seeds 0,1,2"
    python train.py $COMMON --arms grounded
    python train.py $COMMON --arms ablated --match-params
    python train.py $COMMON --arms dense_params
    python train.py $COMMON --arms dense_flops
    python train.py $COMMON --arms dense_cot
    python train.py $COMMON --arms dense_workspace
    python train.py $COMMON --arms looped_stripped
    python train.py $COMMON --arms looped_untied

    # format controls: rerun the two headline arms under each
    python train.py $COMMON --arms grounded,dense_flops --hide-order
    python train.py $COMMON --arms grounded,dense_flops --edge-order topological
    python train.py $COMMON --arms grounded,dense_flops --hide-order --edge-order topological

Strongest-fair-dense recipe (next_experiment.md Q1): identical init scale for
every arm, hop-rebalanced stream for BOTH arms, 5x the steps for the dense arm,
2% warm-up, evaluated on the native distribution. Use a fresh --ckpt-dir: these
checkpoints are not resume points for the matrix above.

    RECIPE="--task toy --batch 32 --toy-vars 12 --toy-values 5 --toy-max-edges 24 \
            --eval-vars 20 --eval-per-stratum 200 --eval-every 2000 --seeds 0,1,2 \
            --train-rebalance --residual-init match --lr 3e-4 --weight-decay 0.1 \
            --ckpt-dir checkpoints_recipe --log-dir logs_recipe"
    python train.py $RECIPE --arms grounded,ablated --steps 50000  --warmup 1000
    python train.py $RECIPE --arms dense_flops     --steps 250000 --warmup 5000
    python train.py $RECIPE --arms dense_flops     --steps 250000 --warmup 5000 --weight-decay 1.0 \
        --log-dir logs_recipe_wd1 --ckpt-dir checkpoints_recipe_wd1

Depth-extrapolation run (next_experiment.md Q2 pre-requisite): train the loop at
R=6 with the extrapolable embedding and score it at R, 2R and 3R on the
in-distribution and OOD worlds. The dense arms are re-sized to the R=6 budget.

    python train.py --task toy --preset small_r6 --loop-embed sinusoidal --eval-loops 6 12 18 \
        --batch 32 --toy-vars 12 --toy-values 5 --toy-max-edges 24 --eval-vars 20 24 \
        --eval-per-stratum 200 --eval-every 2000 --steps 50000 --seeds 0,1,2 \
        --arms grounded,ablated,dense_params,dense_flops \
        --ckpt-dir checkpoints_r6 --log-dir logs_r6

analyse.py (not yet written) should read logs/eval_*.csv with dtype=str, key on
(arm, seed, train_vars, eval_vars, n_loops, stratum), plot acc with the Wilson
band against copy_baseline (the floor; never 1/K), and treat rows with
different residual_init / train_rebalance / loop_embed as different arms.

Causal grounding suite:

    python train.py --task toy --steps 50000 --batch 32 \
        --toy-vars 12 --toy-values 5 --toy-max-edges 24 \
        --arms grounded,ablated,dense_params,dense_flops --seeds 0,1,2 \
        --align-every 500 --align-batches 8

Procedural suites:

    python train.py --task arith  --steps 50000 --batch 64 --arith-digits 4
    python train.py --task maze   --steps 50000 --batch 64 --maze-size 7
    python train.py --task sudoku --steps 50000 --batch 64 --sudoku-size 9 \
        --sudoku-pool 256

Resume after a Spot preemption is automatic -- rerun the identical command.
Arms and seeds run sequentially in one process; to shard across VMs, pass a
single --arms/--seeds pair per VM.

Two cautions that are properties of the design, not bugs:
  * `loss_total` is NOT comparable across arms (the dense arm optimises plain
    CE; the CARMA arms add ten auxiliary terms). Compare `eval_lm`/`eval_ppl`,
    which are computed identically for every arm.
  * dense_params and dense_flops cannot be the same model. At d_model=512 /
    vocab 8192 / R=4 / T=1024, dense_params is 10 layers (52.6M params,
    76 GFLOP/seq) and dense_flops is 23 layers (113.4M params, 163.9 GFLOP/seq),
    against CARMA's 50.1M params and 163.1 GFLOP/seq. Beating only one of them
    is not a result; say which.
  * align_* is a LINEAR PROBE. A high slot-to-variable correlation does not show
    the engine uses the alignment -- this project's own rule is that decodability
    near 0.9 can coexist with zero causal effect under patching. Read align_gap
    (best minus the chance floor from random permutations), never the raw
    correlation: with n slots the best of n! permutations is far above zero by
    selection alone.
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import heapq
import multiprocessing as mp
import csv
import json
import math
import os
import pathlib
import random
import signal
import sys
import time
from dataclasses import asdict
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# --- the architecture package ---------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from carma.config import CarmaConfig, BackboneConfig, PRESETS, PRESET_DEFAULT_R
    from carma.model import CarmaModel
    from carma.primitives import RMSNorm, RotaryCache, build_stack, causal_mask
    from carma.workspace import GlobalWorkspace
    from carma.budget import count_parameters, count_flops, workspace_flops
    from tasks import build_task, procedural_metrics, oracle_exact as procedural_oracle_exact
except ImportError as exc:  # pragma: no cover
    sys.exit(f"cannot import the `carma` package ({exc}).\n"
             "Put train.py next to the carma/ directory, or set PYTHONPATH to it.")

HARNESS_VERSION = "v9.3"
# harness versions built with the causal workspace and per-position halting:
# their checkpoints are not "legacy" (v8 ones load under --edge-weights hidden)
CAUSAL_HARNESS_VERSIONS = ("v8", "v9", "v9.1", "v9.2", "v9.2.1", "v9.3")
# harness versions whose toy rows are comparable with this one's and are read
# together by --report: v9.1 adds an arm and changes no task, eval set, CSV
# column or existing arm
REPORT_HARNESS_VERSIONS = ("v9", "v9.1", "v9.2", "v9.2.1", "v9.3")   # v9.2 adds rows (strata, baselines), no column; v9.2.1 changes --rescore controls only
# how the toy SCM's edge weights reach the tokens (see SCMWorld)
EDGE_WEIGHT_MODES = ("shown", "unit", "hidden")
PROCEDURAL = ("sudoku", "maze", "arith")      # fresh-generated, no corpus
ARMS = ("grounded", "ablated", "dense_params", "dense_flops",
        "dense_cot", "dense_workspace", "looped_stripped", "looped_untied",
        # v8
        "looped_clean", "dense_perceiver", "dense_registers",
        # v9.1
        "looped_clean_ws",
        # v9.3
        "looped_clean_sum", "looped_clean_mean")
# every dense-architecture arm and the budget it is sized against
DENSE_MATCH = {"dense_params": "params", "dense_flops": "flops",
               "dense_cot": "flops", "dense_workspace": "flops",
               "dense_perceiver": "flops", "dense_registers": "flops"}
# arms built on CarmaModel (take a_given / do(), CARMA's auxiliary objective)
CARMA_ARMS = ("grounded", "ablated", "looped_stripped", "looped_untied")
# arms with a loop-count knob (n_steps; scored at every --eval-loops depth)
# the plain-CE, full-BPTT, sandwich-normed 1/R loop, without and with the workspace
CLEAN_LOOP_ARMS = ("looped_clean", "looped_clean_ws", "looped_clean_sum", "looped_clean_mean")
# v9.3: the key-addressed memory arms -> does the read normalise? (the one line)
MEMORY_ARMS = {"looped_clean_sum": False, "looped_clean_mean": True}
MEM_DK, MEM_DV, MEM_EPS = 32, 64, 1e-6
LOOPED_ARMS = CARMA_ARMS + CLEAN_LOOP_ARMS
# looped_clean_ws: slot count when --n-slots is not given (the preset default is 16)
LOOPED_WS_DEFAULT_SLOTS = 8
# v9.2: path-count strata (P counts the empty path: self queries have P = 1),
# truncated-path targets z_y + P_{<=k} * delta for k = 1..PATH_K_MAX, and the
# fixed multi-path eval set
P_STRATA = ("P=0", "P=1", "P=2", "P>=3")
L_STRATA = ("L=0", "L=1", "L=2", "L=3", "L=4", "L>=5")
PATH_K_MAX = 6
MULTIPATH_PER_STRATUM = 400
MULTIPATH_SEED = 92_000_001
# arms whose dense trunk carries a slot bottleneck, and its write rule
BOTTLENECK_ARMS = {"dense_workspace": "competition", "dense_perceiver": "perceiver"}


def arm_n_slots(arm: str, args) -> Optional[int]:
    """Slot count an arm is BUILT and TAGGED with. --n-slots when given; for
    looped_clean_ws otherwise LOOPED_WS_DEFAULT_SLOTS, so its tag always
    carries _S<n>; None = the preset's count, untagged (every v9 arm)."""
    n = getattr(args, "n_slots", None)
    if arm == "looped_clean_ws":
        return int(n or LOOPED_WS_DEFAULT_SLOTS)
    return int(n) if n else None


# ===========================================================================
# reproducibility
# ===========================================================================
def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        # costs throughput; on by request only
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def load_rng_state(st: dict) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"].cpu() if torch.is_tensor(st["torch"]) else st["torch"])
    if st.get("cuda") is not None and torch.cuda.is_available():
        # checkpoints are loaded with map_location=device, which puts these
        # ByteTensors ON the GPU; set_rng_state_all requires them on the CPU
        states = [s.cpu() if torch.is_tensor(s) else s for s in st["cuda"]]
        torch.cuda.set_rng_state_all(states[: torch.cuda.device_count()])


# ===========================================================================
# Task A -- the synthetic SCM world
# ===========================================================================
class SCMWorld:
    """Additive-noise SCM over Z_K, resampled fresh for every batch.

    z_j = ( sum_{i in pa(j)} w_ij * z_i + u_j )  mod K

    Additive noise over a finite field keeps abduction exact: u_j is recovered
    as z_j - sum(w_ij z_i) mod K, so the counterfactual is computed by holding u
    fixed, cutting the edges into the intervened node, and re-propagating. That
    is Pearl's three steps, carried out by the generator, which gives an oracle
    answer the model can be scored against.

    Variables are generated in a fixed topological order (0..N-1, edges only
    i<j). The ORDER IS NOT HIDDEN from the model, which makes this an easier
    world than the general case -- it is a grounding task, not a discovery task.

    Sequence layout (fixed length, so no padding logic downstream):
        BOS GRAPH (VAR_i VAR_j WGT_w) * E_max OBS (VAL_z0 .. VAL_zN) DO VAR_x VAL_v
        QRY VAR_y ANS VAL_a EOS
    Unused edge slots are filled with PAD PAD PAD.

    EDGE WEIGHTS (v9). Up to v8 the weights w_ij ~ U{1..K-1} were sampled but
    never written into the tokens: the edge list carried (VAR_i, VAR_j) only.
    Because u_j is uniform on Z_K and absorbs any weight, every W is consistent
    with the observed values through exactly one U, so the posterior over W
    given the input equals the prior and the answer on every hop>=1 stratum is
    NOT a function of the input (Bayes ceiling ~0.4 at K=5; see
    methods_leak_note.md, second artefact). `edge_weights` selects:
      shown   (default) each edge is the triple (VAR_i, VAR_j, WGT_w); K-1
              weight tokens are appended to the vocabulary after the values.
              The sequence grows by E_max tokens.
      unit    every weight is 1 (W = A). Token format and vocabulary = v8.
      hidden  the v8 behaviour (weights sampled, not shown), kept ONLY so v8
              checkpoints load and can be audited. Unidentifiable; train.py
              refuses to train on it without --allow-unidentifiable.
    W is drawn from the generator in all three modes, so one seed gives the
    same graphs, interventions, queries and hop strata in each; `shown` and
    `hidden` also share the observed values and the answers.

    INFORMATION PARITY. The edge count is drawn uniformly from [0, E_max] and
    the edges are then sampled without replacement, so every edge of the true
    graph fits in the token sequence. Nothing about the graph is withheld from
    the tokens and nothing is handed to any arm outside them: `graph_tokens()`
    and `intervention_tokens()` recover A, the intervened node and its value by
    parsing the sequence, and that parse -- not the generator's own arrays -- is
    what feeds CARMA's a_given / do_mask / do_values. An earlier version passed
    the generator's uncapped adjacency directly, which gave the grounded arm
    strictly more than the tokens contained; `assert_parity()` now guards that.
    """

    def __init__(self, n_vars: int = 12, n_values: int = 5, max_edges: int = 24,
                 vocab_vars: Optional[int] = None, edge_order: str = "shuffled",
                 hide_order: bool = False, cot: bool = False, cot_layout: str = "compact",
                 edge_weights: str = "shown"):
        """
        vocab_vars  size of the VARIABLE token block. Defaults to n_vars. Pass the
                    LARGEST world you will evaluate on so that a model trained on
                    12 variables can be evaluated on 20 without a vocab change.
        edge_order  "shuffled" (default; the behaviour of every earlier run) or
                    "topological" (edges sorted by (src, dst) in TRUE order).
        hide_order  relabel variables by a random permutation per example, so the
                    topological order is no longer readable from the indices.
                    Values, do(), query and answer all use the new labels; the
                    oracle is computed in true order and is unaffected.
        cot         append the oracle chain -- every AFFECTED variable's post-
                    intervention value, in true topological order -- between
                    QRY and ANS. Used by the dense_cot arm only. The chain is
                    the inductive `var=value` trace: each step's value is a
                    function of the graph, the observed values and EARLIER
                    steps only, emitted as the token pair (VAR_i, VAL_v).
        cot_layout  "compact" (v8): CHAIN (VAR VAL)*n ANS VAL EOS, then PAD, so
                    the ANS cue sits right after the chain and its position
                    varies per example (batch["ans_cue"]). "fixed" (<= v7):
                    the chain block is PAD-filled to 2N tokens and ANS sits at
                    a fixed offset -- a model trained on it had to learn to
                    emit runs of PAD before answering. Kept for old checkpoints.
        """
        assert edge_order in ("shuffled", "topological"), edge_order
        assert cot_layout in ("compact", "fixed"), cot_layout
        assert edge_weights in EDGE_WEIGHT_MODES, edge_weights
        self.cot_layout = cot_layout
        self.edge_weights = edge_weights
        self.edge_width = 3 if edge_weights == "shown" else 2      # tokens per edge slot
        self.N, self.K, self.E = n_vars, n_values, max_edges
        self.NV = vocab_vars or n_vars
        assert self.NV >= n_vars, "vocab_vars must cover n_vars"
        self.edge_order, self.hide_order, self.cot = edge_order, hide_order, cot
        self.PAD, self.BOS, self.EOS = 0, 1, 2
        self.GRAPH, self.OBS, self.DO, self.QRY, self.ANS, self.CHAIN = 3, 4, 5, 6, 7, 8
        self.VAR0 = 9
        self.VAL0 = 9 + self.NV
        # weight tokens: WGT_w = WGT0 + w - 1 for w in 1..K-1. The block exists
        # only when weights are shown, so `unit` and `hidden` keep the v8
        # vocabulary and v8 checkpoints keep their embedding shape.
        self.WGT0 = 9 + self.NV + n_values
        self.n_wgt = (n_values - 1) if edge_weights == "shown" else 0
        self.vocab_size = 9 + self.NV + n_values + self.n_wgt
        # explicit offsets so the decoders cannot drift from the encoder; every
        # later offset derives from off_obs, so the E extra tokens shift them all
        self.off_graph = 2                                   # after BOS, GRAPH
        self.off_obs = self.off_graph + self.edge_width * max_edges + 1   # after OBS marker
        self.off_do = self.off_obs + n_vars                   # the DO marker
        self.off_qry = self.off_do + 3                        # the QRY marker
        # chain block: CHAIN marker + up to N (VAR, VAL) pairs, PAD-filled
        self.chain_len = (1 + 2 * n_vars) if cot else 0
        self.off_chain = self.off_qry + 2
        self.off_ans = self.off_chain + self.chain_len        # the ANS marker
        self.seq_len = self.off_ans + 3                       # ANS VAL EOS
        self.ans_pos = self.off_ans + 1
        self.ans_cue_pos = self.off_ans                       # the ANS cue predicts it
        # (compact CoT: off_ans/ans_cue_pos are the LATEST possible cue; the
        # per-example cue is batch["ans_cue"])
        self.compact_cot = cot and cot_layout == "compact"
        # first position at which graph AND do() are fully in the prefix: the
        # earliest position CARMA's engine may receive the parsed side inputs
        self.causal_from = self.off_do + 2
        upper = np.triu_indices(n_vars, 1)
        self._pairs = np.stack(upper, axis=1)                 # (P, 2)
        self.max_possible_edges = len(self._pairs)

    # ------------------------------------------------------------------
    def sample(self, rng: np.random.Generator, batch: int):
        N, K, B = self.N, self.K, batch
        # exactly m <= E_max edges, so the token sequence can carry all of them
        cap = min(self.E, self.max_possible_edges)
        m = rng.integers(0, cap + 1, size=B)
        A = np.zeros((B, N, N), dtype=bool)
        for b in range(B):
            if m[b]:
                sel = rng.choice(self.max_possible_edges, size=int(m[b]), replace=False)
                A[b, self._pairs[sel, 0], self._pairs[sel, 1]] = True
        W = rng.integers(1, K, size=(B, N, N)) * A
        if self.edge_weights == "unit":
            # the draw above is kept so the random stream is mode-independent
            W = A.astype(W.dtype)

        U = rng.integers(0, K, size=(B, N))
        Z = np.zeros((B, N), dtype=np.int64)
        for j in range(N):
            Z[:, j] = (np.einsum("bi,bi->b", W[:, :, j], Z) + U[:, j]) % K

        x = rng.integers(0, N, size=B)                       # intervened node
        v = rng.integers(0, K, size=B)                       # intervened value
        Wc = W.copy()
        Wc[np.arange(B), :, x] = 0                           # graph surgery
        Zc = np.zeros_like(Z)
        for j in range(N):
            upd = (np.einsum("bi,bi->b", Wc[:, :, j], Zc) + U[:, j]) % K
            Zc[:, j] = np.where(j == x, v, upd)

        y = rng.integers(0, N, size=B)                       # queried node
        ans = Zc[np.arange(B), y]
        hop = self._hop_distance(A, x, y)                    # -1 = not a descendant
        affected = self._descendants(A, x)                   # (B, N) incl. x itself

        # --- labels: identity, or a fresh permutation per example -----------
        if self.hide_order:
            lab = np.stack([rng.permutation(N) for _ in range(B)])        # true -> label
        else:
            lab = np.tile(np.arange(N), (B, 1))
        inv = np.argsort(lab, axis=1)                                     # label -> true

        ids = np.full((B, self.seq_len), self.PAD, dtype=np.int64)
        c = 0
        ids[:, c] = self.BOS; c += 1
        ids[:, c] = self.GRAPH; c += 1
        for b in range(B):      # every edge fits by construction
            src, dst = np.nonzero(A[b])
            if self.edge_order == "topological":
                order = np.lexsort((dst, src))                # sorted by TRUE (src, dst)
            else:
                order = rng.permutation(len(src))
            ew = self.edge_width
            for s_, idx in enumerate(order):
                ids[b, c + ew * s_] = self.VAR0 + lab[b, src[idx]]
                ids[b, c + ew * s_ + 1] = self.VAR0 + lab[b, dst[idx]]
                if ew == 3:                                   # the weight, in the tokens
                    ids[b, c + ew * s_ + 2] = self.WGT0 + W[b, src[idx], dst[idx]] - 1
        c += self.edge_width * self.E
        assert c == self.off_obs - 1, (c, self.off_obs)
        ids[:, c] = self.OBS; c += 1
        # observed values are listed in LABEL order: slot j holds the value of
        # the variable whose label is j
        Z_lab = np.take_along_axis(Z, inv, axis=1)
        ids[:, c:c + N] = self.VAL0 + Z_lab; c += N
        ids[:, c] = self.DO; c += 1
        ids[:, c] = self.VAR0 + lab[np.arange(B), x]; c += 1
        ids[:, c] = self.VAL0 + v; c += 1
        ids[:, c] = self.QRY; c += 1
        ids[:, c] = self.VAR0 + lab[np.arange(B), y]; c += 1
        if self.cot:
            ids[:, c] = self.CHAIN; c += 1
            chain_lens = np.zeros(B, dtype=np.int64)
            for b in range(B):
                nodes = np.nonzero(affected[b])[0]            # already in true topological order
                for s_, j in enumerate(nodes):
                    ids[b, c + 2 * s_] = self.VAR0 + lab[b, j]
                    ids[b, c + 2 * s_ + 1] = self.VAL0 + Zc[b, j]
                chain_lens[b] = len(nodes)
            if self.compact_cot:
                cue = c + 2 * chain_lens                      # ANS right after the chain
                ar = np.arange(B)
                ids[ar, cue] = self.ANS
                ids[ar, cue + 1] = self.VAL0 + ans
                ids[ar, cue + 2] = self.EOS
                c = self.seq_len
            else:
                c += 2 * N
        else:
            chain_lens = np.zeros(B, dtype=np.int64)
        if not self.compact_cot:
            assert c == self.off_ans, (c, self.off_ans)
            cue = np.full(B, self.off_ans, dtype=np.int64)
            ids[:, c] = self.ANS; c += 1
            ids[:, c] = self.VAL0 + ans; c += 1
            ids[:, c] = self.EOS; c += 1
        assert c == self.seq_len, (c, self.seq_len)

        # ground truth handed to the causal engine (label space, like the tokens)
        effect = np.abs(Zc - Z).astype(np.float32) / max(1, K - 1)   # (B, N) true order
        A_lab = np.zeros_like(A)
        W_lab = np.zeros_like(W)
        for b in range(B):
            A_lab[b] = A[b][inv[b]][:, inv[b]]
            W_lab[b] = W[b][inv[b]][:, inv[b]]
        return {
            "input_ids": torch.from_numpy(ids),
            "A": torch.from_numpy(A_lab.astype(np.float32)),            # LABEL space
            "W": torch.from_numpy(W_lab.astype(np.int64)),              # LABEL space, 0 = no edge
            "A_true": torch.from_numpy(A.astype(np.float32)),           # true order
            "labels": torch.from_numpy(lab),
            "obs_values": torch.from_numpy(Z_lab),                      # label order
            "cf_values": torch.from_numpy(np.take_along_axis(Zc, inv, axis=1)),
            "do_node": torch.from_numpy(lab[np.arange(B), x]),          # label
            "do_value": torch.from_numpy(v),
            "query": torch.from_numpy(lab[np.arange(B), y]),            # label
            "answer": torch.from_numpy(ans),
            "effect": torch.from_numpy(np.take_along_axis(effect, inv, axis=1)),
            "hop": torch.from_numpy(hop),
            "n_edges": torch.from_numpy(A.sum((1, 2)).astype(np.int64)),
            "n_affected": torch.from_numpy(affected.sum(1).astype(np.int64)),
            "chain_len": torch.from_numpy(chain_lens),
            "ans_cue": torch.from_numpy(cue.astype(np.int64)),
        }

    # ------------------------------------------------------------------
    # v8 leak-proof input: the answer token is NEVER part of the model input
    # ------------------------------------------------------------------
    def model_input(self, ids: torch.Tensor, ans_cue: Optional[torch.Tensor] = None) -> torch.Tensor:
        """The sequence truncated at the ANS cue (the cue is the LAST input
        position and its logit predicts the answer). Compact CoT: truncated at
        the latest cue in the batch, everything after each example's own cue
        blanked to PAD, so no example's answer is in the input."""
        if not self.compact_cot:
            return ids[:, :self.ans_cue_pos + 1]
        assert ans_cue is not None, "compact CoT needs the per-example cue"
        L = int(ans_cue.max()) + 1
        x = ids[:, :L].clone()
        after = torch.arange(L, device=ids.device)[None] > ans_cue.to(ids.device)[:, None]
        x[after] = self.PAD
        return x

    def assert_answer_absent(self, x: torch.Tensor, ans_cue: torch.Tensor) -> None:
        """Hard check: nothing after an example's ANS cue is in its input."""
        cue = ans_cue.to(x.device)
        if x.shape[1] > int(cue.max()) + 1:
            raise AssertionError(f"input length {x.shape[1]} extends past the last ANS cue {int(cue.max())}")
        after = torch.arange(x.shape[1], device=x.device)[None] > cue[:, None]
        if bool((x[after] != self.PAD).any()):
            raise AssertionError("a token after the ANS cue is present in the model input")

    def sample_strata(self, rng: np.random.Generator, batch: int, allowed: List[int],
                      max_rounds: int = 256) -> dict:
        """A training batch restricted to the strata indices in `allowed`
        (SCMWorld.stratum_names order), by rejection over the native generator.
        Used by the hop-1 diagnostic (--train-strata hop1)."""
        keep, have = [], 0
        chunk = max(256, 4 * batch)
        for _ in range(max_rounds):
            b = self.sample(rng, chunk)
            sel = torch.isin(SCMWorld.strata(b["hop"]), torch.tensor(allowed))
            if bool(sel.any()):
                keep.append({k: v[sel] for k, v in b.items()})
                have += int(sel.sum())
            if have >= batch:
                break
        if have < batch:
            raise RuntimeError(f"--train-strata: only {have}/{batch} examples of strata {allowed} "
                               f"in {max_rounds * chunk:,} draws")
        out = {k: torch.cat([p[k] for p in keep])[:batch] for k in keep[0]}
        self.last_mix = {"pool": int(have)}
        return out

    # ------------------------------------------------------------------
    # decoders: the ONLY channel by which any arm learns the graph or the
    # intervention. Everything here is recovered from `input_ids` alone and
    # is expressed in LABEL space, exactly as the tokens are.
    # ------------------------------------------------------------------
    def graph_tokens(self, ids: torch.Tensor, n_out: Optional[int] = None) -> torch.Tensor:
        """Parse the GRAPH section back into an adjacency matrix. (B, n_out, n_out)

        `n_out` >= N pads the matrix, so a model whose causal engine was sized
        for the largest world receives a consistently shaped input."""
        B = ids.shape[0]
        n_out = n_out or self.N
        src, dst, _, valid = self._edge_slots(ids)
        A = torch.zeros(B, n_out, n_out, device=ids.device, dtype=torch.float32)
        b_idx = torch.arange(B, device=ids.device)[:, None].expand_as(src)
        A[b_idx[valid], src[valid], dst[valid]] = 1.0
        return A

    def _edge_slots(self, ids: torch.Tensor):
        """The GRAPH block as (src, dst, weight, valid), each (B, E), label
        space. A slot is valid when its variable tokens -- and, when weights
        are shown, its weight token -- are in range (PAD slots are not)."""
        ew, N = self.edge_width, self.N
        seg = ids[:, self.off_graph:self.off_graph + ew * self.E]
        src = seg[:, 0::ew] - self.VAR0
        dst = seg[:, 1::ew] - self.VAR0
        valid = (src >= 0) & (src < N) & (dst >= 0) & (dst < N)
        if self.edge_weights == "shown":
            wgt = seg[:, 2::ew] - self.WGT0 + 1
            valid = valid & (wgt >= 1) & (wgt < self.K)
        else:
            wgt = torch.ones_like(src)                        # unit; meaningless for `hidden`
        return src, dst, wgt, valid

    def weight_tokens(self, ids: torch.Tensor, n_out: Optional[int] = None) -> torch.Tensor:
        """Parse the GRAPH section into the integer weight matrix (B, n_out,
        n_out), label space, 0 = no edge. `shown`: read from the WGT tokens;
        `unit`: the adjacency. `hidden`: the weights are not in the tokens, so
        there is nothing to parse and this raises."""
        if self.edge_weights == "hidden":
            raise ValueError("--edge-weights hidden: the weights are not in the tokens")
        B = ids.shape[0]
        n_out = n_out or self.N
        src, dst, wgt, valid = self._edge_slots(ids)
        W = torch.zeros(B, n_out, n_out, device=ids.device, dtype=torch.long)
        b_idx = torch.arange(B, device=ids.device)[:, None].expand_as(src)
        W[b_idx[valid], src[valid], dst[valid]] = wgt[valid]
        return W

    def intervention_tokens(self, ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Parse `DO VAR_x VAL_v` back into (node label, value). Both (B,)."""
        node = ids[:, self.off_do + 1] - self.VAR0
        value = ids[:, self.off_do + 2] - self.VAL0
        return node.clamp(0, self.N - 1), value.clamp(0, self.K - 1)

    def observed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        """The OBS block as values, label order. (B, N)"""
        return (ids[:, self.off_obs:self.off_obs + self.N] - self.VAL0).clamp(0, self.K - 1)

    def query_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        return (ids[:, self.off_qry + 1] - self.VAR0).clamp(0, self.N - 1)

    def assert_parity(self, batch: dict) -> None:
        """The decoded view must equal the generator's truth, exactly.

        If this ever fails, some arm is being fed something the tokens do not
        contain -- which is the failure mode this whole decode path exists to
        prevent, so it is an assertion and not a warning.
        """
        ids = batch["input_ids"]
        assert torch.equal(self.graph_tokens(ids), batch["A"]), "decoded graph != generator graph"
        n_dec, v_dec = self.intervention_tokens(ids)
        assert torch.equal(n_dec, batch["do_node"]), "decoded do-node mismatch"
        assert torch.equal(v_dec, batch["do_value"]), "decoded do-value mismatch"
        assert torch.equal(self.observed_tokens(ids), batch["obs_values"]), "decoded obs mismatch"
        assert torch.equal(self.query_tokens(ids), batch["query"]), "decoded query mismatch"
        if self.edge_weights != "hidden":
            assert torch.equal(self.weight_tokens(ids), batch["W"]), "decoded edge weights != generator weights"

    # ------------------------------------------------------------------
    # v9 identifiability guard: an oracle that reads the model input only
    # ------------------------------------------------------------------
    def token_spec(self) -> "TokenSpec":
        """The token-id layout -- all the oracle is told about this world."""
        return TokenSpec(PAD=self.PAD, GRAPH=self.GRAPH, OBS=self.OBS, DO=self.DO, QRY=self.QRY,
                         VAR0=self.VAR0, NV=self.NV, VAL0=self.VAL0, K=self.K, WGT0=self.WGT0,
                         edge_weights=self.edge_weights)

    def oracle_input(self, ids: torch.Tensor, ans_cue: torch.Tensor) -> torch.Tensor:
        """What the oracle may read: the MODEL INPUT. Non-CoT arms: the
        sequence truncated at the ANS cue (`model_input`). CoT: the free-running
        input, i.e. the prefix through the CHAIN marker -- the gold chain is a
        training target (it contains the answer whenever the queried node is
        affected), so the oracle must not see it."""
        x = self.model_input(ids, ans_cue)
        return x[:, :self.off_chain + 1] if self.cot else x

    def oracle_answers(self, batch: dict, n_samples: int = 64, seed: int = 0):
        """Run the token-only oracle on every example of `batch`.
        -> (predicted answer (B,) long, chain_ok (B,) bool or None).
        chain_ok (CoT worlds): the oracle's chain equals the gold chain token
        for token, i.e. the chain TARGETS are determined by the input too."""
        spec = self.token_spec()
        rows = self.oracle_input(batch["input_ids"], batch["ans_cue"]).tolist()
        gold = batch["input_ids"].tolist() if self.cot else None
        n_chain = batch["chain_len"].tolist() if self.cot else None
        pred, chain_ok = [], []
        for i, row in enumerate(rows):
            r = toy_oracle(spec, row, n_samples=n_samples, seed=seed * 1_000_003 + i)
            pred.append(r["answer"])
            if self.cot:
                g = gold[i][self.off_chain + 1:self.off_chain + 1 + 2 * n_chain[i]]
                mine = None if r["chain"] is None else \
                    [t for j, val in r["chain"] for t in (self.VAR0 + j, self.VAL0 + val)]
                chain_ok.append(mine == g)
        return (torch.tensor(pred, dtype=torch.long),
                torch.tensor(chain_ok, dtype=torch.bool) if self.cot else None)

    def path_stats(self, batch: dict, k_max: int = PATH_K_MAX) -> dict:
        """v9.2: per-example path statistics, read from the MODEL INPUT tokens
        only (the oracle's input; see `path_stats`). -> dict of (B,) long
        tensors, plus `trunc` and `p_le` of shape (B, k_max)."""
        spec = self.token_spec()
        rows = self.oracle_input(batch["input_ids"], batch["ans_cue"]).tolist()
        st = [path_stats(spec, r, k_max) for r in rows]
        out = {k: torch.tensor([s[k] for s in st], dtype=torch.long)
               for k in ("P", "L", "hop", "delta", "copy", "single", "exact", "S", "x", "y", "v", "z_x", "n_edges")}
        out["trunc"] = torch.tensor([s["trunc"] for s in st], dtype=torch.long).reshape(len(st), k_max)
        out["p_le"] = torch.tensor([s["p_le"] for s in st], dtype=torch.long).reshape(len(st), k_max)
        return out

    # ------------------------------------------------------------------
    @staticmethod
    def _descendants(A: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Boolean (B, N): x and everything reachable from it."""
        B, N, _ = A.shape
        reach = np.zeros((B, N), dtype=bool)
        reach[np.arange(B), x] = True
        Ai = A.astype(np.int64)
        for _ in range(N):
            nxt = reach | (np.einsum("bi,bij->bj", reach.astype(np.int64), Ai) > 0)
            if np.array_equal(nxt, reach):
                break
            reach = nxt
        return reach

    # ------------------------------------------------------------------
    @staticmethod
    def _hop_distance(A: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Shortest directed path length x->y, or -1 when y is not a descendant."""
        B, N, _ = A.shape
        out = np.full(B, -1, dtype=np.int64)
        same = x == y
        out[same] = 0
        frontier = np.zeros((B, N), dtype=bool)
        frontier[np.arange(B), x] = True
        seen = frontier.copy()
        for d in range(1, N):
            frontier = np.einsum("bi,bij->bj", frontier.astype(np.int64), A.astype(np.int64)) > 0
            frontier &= ~seen
            if not frontier.any():
                break
            hit = frontier[np.arange(B), y] & (out == -1) & ~same
            out[hit] = d
            seen |= frontier
        return out

    # ------------------------------------------------------------------
    # --train-rebalance: hop-balanced TRAINING stream
    # ------------------------------------------------------------------
    REBALANCE_BUCKETS = ("null", "hop1", "hop2", "hop3plus")   # null = nondesc + self

    @staticmethod
    def rebalance_bucket(hop: np.ndarray) -> np.ndarray:
        b = np.zeros_like(hop)
        b[hop == 1] = 1
        b[hop == 2] = 2
        b[hop >= 3] = 3
        return b

    def sample_rebalanced(self, rng: np.random.Generator, batch: int,
                          fractions=(0.25, 0.25, 0.25, 0.25), max_rounds: int = 64) -> dict:
        """A training batch with ~`fractions` of {non-descendant/null, hop1, hop2,
        hop>=3} queries. Rejection sampling over the NATIVE generator, so every
        example is still a legal draw of this world -- only the query mix
        changes. The native mix is 78-85% non-descendant and 1-2% hop>=3
        (arXiv:2412.04703 shows exactly this skew is what stops a dense model
        from learning deep search; its lookahead-uniform generator fixes it).

        Evaluation is untouched: StratifiedEvalSet draws from `sample`.
        Under-fill (a stratum the world cannot supply enough of within
        `max_rounds` chunks, e.g. hop>=3 at n_vars=6) is made up from the
        leftover pool and reported through `last_mix`, never silently.
        """
        assert abs(sum(fractions) - 1.0) < 1e-6 and len(fractions) == 4
        # largest-remainder apportionment of `batch` over the four buckets
        raw = np.array(fractions) * batch
        want = np.floor(raw).astype(int)
        order = rng.permutation(4)                              # random tie-break so a
        rem = (raw - want)[order]                               # small batch cycles strata
        for i in order[np.argsort(-rem, kind="stable")][: batch - int(want.sum())]:
            want[i] += 1
        pool, have = [], np.zeros(4, dtype=int)
        chunk = max(256, 4 * batch)
        for _ in range(max_rounds):
            b = self.sample(rng, chunk)
            bk = self.rebalance_bucket(b["hop"].numpy())
            pool.append((b, bk))
            have += np.bincount(bk, minlength=4)
            if (have >= want).all():
                break
        cat = {k: torch.cat([p[0][k] for p in pool]) for k in pool[0][0]}
        bk = np.concatenate([p[1] for p in pool])
        pick = []
        for i in range(4):
            idx = np.flatnonzero(bk == i)
            pick.extend(rng.choice(idx, size=min(want[i], len(idx)), replace=False).tolist())
        if len(pick) < batch:                                  # under-filled bucket
            rest = np.setdiff1d(np.arange(len(bk)), np.array(pick, dtype=int))
            pick.extend(rng.choice(rest, size=batch - len(pick), replace=False).tolist())
        pick = np.array(pick, dtype=int)
        rng.shuffle(pick)
        out = {k: v[torch.from_numpy(pick)] for k, v in cat.items()}
        got = np.bincount(bk[pick], minlength=4) / batch
        self.last_mix = {n: float(f) for n, f in zip(self.REBALANCE_BUCKETS, got)}
        self.last_mix["pool"] = int(len(bk))
        return out

    # ------------------------------------------------------------------
    @staticmethod
    def stratum_names() -> List[str]:
        return ["nondesc", "self", "hop1", "hop2", "hop3plus"]

    @staticmethod
    def strata(hop: torch.Tensor) -> torch.Tensor:
        s = torch.full_like(hop, 0)
        s[hop == -1] = 0
        s[hop == 0] = 1
        s[hop == 1] = 2
        s[hop == 2] = 3
        s[hop >= 3] = 4
        return s


# ===========================================================================
# v9: the identifiability oracle. PURE PYTHON, MODEL-INPUT TOKENS ONLY.
# ===========================================================================
class TokenSpec(NamedTuple):
    """Token ids of the toy format. The oracle receives this and a list of
    ints -- no generator array, no world object, no offsets."""
    PAD: int
    GRAPH: int
    OBS: int
    DO: int
    QRY: int
    VAR0: int
    NV: int
    VAL0: int
    K: int
    WGT0: int
    edge_weights: str


def oracle_parse(spec: TokenSpec, tokens) -> dict:
    """Parse one model input by its MARKER tokens (not by offsets, so the
    oracle is independent of SCMWorld's offset bookkeeping):
        ... GRAPH <edge slots, PAD-filled> OBS <one value per variable> DO VAR VAL QRY VAR ...
    Nothing after the queried variable is read. The world size is the number
    of observed values. Raises ValueError on a malformed input."""
    t = [int(v) for v in tokens]
    try:
        g, o, d, q = (t.index(m) for m in (spec.GRAPH, spec.OBS, spec.DO, spec.QRY))
    except ValueError:
        raise ValueError("a section marker is missing from the input")
    if not (g < o < d < q) or q + 1 >= len(t) or d + 2 >= q:
        raise ValueError("sections out of order")
    obs = [v - spec.VAL0 for v in t[o + 1:d]]
    n = len(obs)
    if n == 0 or any(not 0 <= v < spec.K for v in obs):
        raise ValueError("bad observed-value block")
    width = 3 if spec.edge_weights == "shown" else 2
    seg = [v for v in t[g + 1:o] if v != spec.PAD]
    if len(seg) % width:
        raise ValueError("edge block is not a whole number of slots")
    edges = []
    for i in range(0, len(seg), width):
        a, b = seg[i] - spec.VAR0, seg[i + 1] - spec.VAR0
        if not (0 <= a < n and 0 <= b < n):
            raise ValueError("edge endpoint out of range")
        if spec.edge_weights == "shown":
            w = seg[i + 2] - spec.WGT0 + 1
            if not 1 <= w < spec.K:
                raise ValueError("edge weight out of range")
        else:
            w = 1 if spec.edge_weights == "unit" else None    # hidden: not in the tokens
        edges.append((a, b, w))
    x, v, y = t[d + 1] - spec.VAR0, t[d + 2] - spec.VAL0, t[q + 1] - spec.VAR0
    if not (0 <= x < n and 0 <= y < n and 0 <= v < spec.K):
        raise ValueError("bad do()/query")
    return {"n": n, "edges": edges, "obs": obs, "x": x, "v": v, "y": y}


def oracle_solve(K: int, n: int, edges, obs, x: int, v: int, y: int):
    """Pearl's three steps over Z_K from parsed tokens: topological sort of the
    edge list (so hidden labels are handled), abduction u_j = z_j - sum w z_pa,
    surgery on x, propagation. -> (answer, chain) where chain lists (label,
    post-intervention value) for x and its descendants in ascending label."""
    parents = [[] for _ in range(n)]
    children = [[] for _ in range(n)]
    indeg = [0] * n
    for a, b, w in edges:
        parents[b].append((a, w))
        children[a].append(b)
        indeg[b] += 1
    ready = [j for j in range(n) if indeg[j] == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        j = heapq.heappop(ready)
        order.append(j)
        for c in children[j]:
            indeg[c] -= 1
            if indeg[c] == 0:
                heapq.heappush(ready, c)
    if len(order) != n:
        raise ValueError("the edge list is cyclic")
    u = [(obs[j] - sum(w * obs[i] for i, w in parents[j])) % K for j in range(n)]
    zc = [0] * n
    affected = [False] * n
    for j in order:
        if j == x:
            zc[j], affected[j] = v, True
        else:
            zc[j] = (sum(w * zc[i] for i, w in parents[j]) + u[j]) % K
            affected[j] = any(affected[i] for i, _ in parents[j])
    return zc[y], [(j, zc[j]) for j in range(n) if affected[j]]


def toy_oracle(spec: TokenSpec, tokens, n_samples: int = 64, seed: int = 0) -> dict:
    """The answer computed from ONE model input (a list of token ids).

    shown / unit: exact, so its accuracy is 1.0 on every stratum iff the task
    is identifiable from its tokens.
    hidden: the weights are not in the input. The oracle is then the Bayes
    predictor estimated by Monte Carlo: W is resampled from its prior
    U{1..K-1} `n_samples` times, U is re-abducted to fit the observed values
    each time, and the most frequent answer is returned (ties -> smallest).
    Its accuracy estimates the ceiling any model can reach."""
    p = oracle_parse(spec, tokens)
    if spec.edge_weights != "hidden":
        ans, chain = oracle_solve(spec.K, p["n"], p["edges"], p["obs"], p["x"], p["v"], p["y"])
        return {"answer": ans, "chain": chain, "p": 1.0}
    rnd = random.Random(seed)
    tally = [0] * spec.K
    for _ in range(max(1, n_samples)):
        e = [(a, b, rnd.randint(1, spec.K - 1)) for a, b, _ in p["edges"]]
        tally[oracle_solve(spec.K, p["n"], e, p["obs"], p["x"], p["v"], p["y"])[0]] += 1
    best = max(range(spec.K), key=lambda a: (tally[a], -a))
    return {"answer": best, "chain": None, "p": tally[best] / max(1, n_samples)}


def path_stats(spec: TokenSpec, tokens, k_max: int = PATH_K_MAX) -> dict:
    """v9.2. Path statistics of ONE model input (a list of token ids), in LABEL
    space: the variable indices are the ones written in the tokens, so it is
    valid under --hide-order. Pure Python; parses by marker tokens exactly as
    the oracle does and reads nothing after the queried variable.

    For a linear additive mechanism an intervention do(x = v) shifts y by
    delta = v - z_x times the sum, over directed x->y paths, of the product of
    the edge weights on the path. With unit weights that sum is the PATH COUNT:

        answer = z_y + P(x->y) * delta   (mod K).

    Returned (ints):
      P        number of directed x->y paths, counting the empty path when
               y == x (so self queries have P = 1 and non-descendants P = 0)
      L        longest x->y path in edges (0 for self, -1 when there is none):
               the number of sequential propagation rounds the query needs
      hop      shortest x->y path (-1 when there is none): the hop stratum
      delta    (v - z_x) mod K; 0 is a null intervention
      copy     z_y, the copy-the-observed-value answer
      single   the SINGLE-SHIFT answer: z_y + delta for any descendant (and
               self), z_y otherwise -- "reachable, so shift once"
      S        weighted path sum mod K (= P mod K under unit weights; -1 when
               the weights are hidden)
      exact    z_y + S * delta mod K (the answer; -1 when the weights are hidden)
      trunc    [z_y + S_{<=k} * delta mod K for k = 1..k_max]: the answer a
               computation limited to paths of at most k edges would give
      p_le     [number of x->y paths with at most k edges, k = 1..k_max]
      x, y, v, z_x, n_edges
    """
    p = oracle_parse(spec, tokens)
    n, K, x, y, v, obs = p["n"], spec.K, p["x"], p["y"], p["v"], p["obs"]
    weighted = spec.edge_weights != "hidden"
    children = [[] for _ in range(n)]
    indeg = [0] * n
    for a, b, w in p["edges"]:
        children[a].append((b, w if weighted else 1))
        indeg[b] += 1
    ready = [j for j in range(n) if indeg[j] == 0]
    order = []
    while ready:                                   # any topological order of the labelled graph
        j = ready.pop()
        order.append(j)
        for c, _ in children[j]:
            indeg[c] -= 1
            if indeg[c] == 0:
                ready.append(c)
    if len(order) != n:
        raise ValueError("the edge list is cyclic")
    # cnt[j][l]: number of x->j paths with exactly l edges; wsm[j][l]: the sum
    # over those paths of the product of their edge weights, mod K
    cnt = [[0] * n for _ in range(n)]
    wsm = [[0] * n for _ in range(n)]
    cnt[x][0] = wsm[x][0] = 1
    for j in order:
        cj, wj = cnt[j], wsm[j]
        if not any(cj):
            continue
        for c, w in children[j]:
            cc, wc = cnt[c], wsm[c]
            for l in range(n - 1):
                if cj[l]:
                    cc[l + 1] += cj[l]
                    wc[l + 1] = (wc[l + 1] + wj[l] * w) % K
    by_len = cnt[y]
    lengths = [l for l in range(n) if by_len[l]]
    P = sum(by_len)
    delta = (v - obs[x]) % K
    zy = obs[y]
    S = (sum(wsm[y]) % K) if weighted else -1
    return {"P": P, "L": max(lengths) if lengths else -1, "hop": min(lengths) if lengths else -1,
            "delta": delta, "copy": zy, "single": (zy + (delta if P > 0 else 0)) % K,
            "S": S, "exact": ((zy + S * delta) % K) if weighted else -1,
            "trunc": [((zy + (sum(wsm[y][:k + 1]) % K) * delta) % K) if weighted else -1
                      for k in range(1, k_max + 1)],
            "p_le": [sum(by_len[:k + 1]) for k in range(1, k_max + 1)],
            "x": x, "y": y, "v": v, "z_x": obs[x], "n_edges": len(p["edges"])}


def identifiability_report(world: "SCMWorld", seed: int = 12345, n: int = 2048,
                           n_samples: int = 64) -> Tuple[dict, dict]:
    """(per-stratum oracle accuracy, per-stratum n) on `n` native draws.
    Used when no fixed eval set exists; the eval sets carry their own."""
    b = world.sample(np.random.default_rng(seed), n)
    pred, _ = world.oracle_answers(b, n_samples=n_samples, seed=seed)
    hit = (pred == b["answer"]).float()
    strat = SCMWorld.strata(b["hop"])
    acc, cnt = {}, {}
    for i, nm in enumerate(SCMWorld.stratum_names()):
        m = strat == i
        cnt[nm] = int(m.sum())
        acc[nm] = float(hit[m].mean()) if cnt[nm] else float("nan")
    return acc, cnt


def wilson_interval(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion. Exact at k=n, unlike Wald."""
    if n == 0:
        return (float("nan"), float("nan"))
    p_ = k / n
    d = 1 + z * z / n
    c = p_ + z * z / (2 * n)
    h = z * math.sqrt(p_ * (1 - p_) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def rebalanced_batch(world: SCMWorld, seed: int, index: int, batch: int) -> Tuple[dict, dict]:
    """Rebalanced training batch number `index` of run `seed`.

    Seeded per BATCH from SeedSequence(seed, spawn_key=(index,)), so the stream
    is a pure function of (seed, index): the same whether it is drawn in-process
    or by any number of sampler workers, and resumable from any step without
    replaying the stream. Returns (batch, realised_mix).
    """
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(index,)))
    b = world.sample_rebalanced(rng, batch)
    return b, dict(world.last_mix)


def _sampler_worker(world: SCMWorld, seed: int, batch: int, worker_id: int, n_workers: int,
                    start_index: int, depth: int, address, authkey: bytes, stop) -> None:
    """Worker `worker_id` produces batch indices start+id, start+id+W, ... in
    order and streams them to the trainer over an authenticated localhost
    connection, keeping at most `depth` batches un-acknowledged (credit-based
    back-pressure). Tensors travel as numpy arrays."""
    from multiprocessing.connection import Client
    torch.set_num_threads(1)
    deadline = time.time() + 120.0
    while True:                                   # the listener may still be accepting siblings
        try:
            conn = Client(address, "AF_INET", authkey=authkey)
            break
        except (ConnectionRefusedError, TimeoutError, OSError):
            if time.time() > deadline or stop.is_set():
                raise
            time.sleep(0.2)
    conn.send(worker_id)
    i, outstanding = start_index + worker_id, 0
    try:
        while not stop.is_set():
            b, mix = rebalanced_batch(world, seed, i, batch)
            conn.send(({k: v.numpy() for k, v in b.items()}, mix, i))
            outstanding += 1
            i += n_workers
            while outstanding >= depth and not stop.is_set():
                if conn.poll(0.5):
                    conn.recv()                      # one ack = one credit
                    outstanding -= 1
    except (EOFError, OSError, BrokenPipeError, ConnectionError):
        pass
    finally:
        with contextlib.suppress(Exception):
            conn.close()


class RebalancedPrefetcher:
    """Runs `--sampler-workers` processes that generate rebalanced batches ahead
    of the training step, each keeping `depth` batches in flight. Batch `i` is
    produced by worker `(i - start) % W` from the per-batch seed, so the
    consumed stream is identical to the in-process path (`--sampler-workers 0`)
    and to every other worker count -- only the wall-clock changes.

    Transport: `multiprocessing.connection` over 127.0.0.1 with a random
    per-run HMAC authkey rather than mp.Queue -- the same code runs on Linux
    and on hosts where pipe/shared-memory primitives are restricted. Spawn start
    method everywhere (fork is unsafe once CUDA is initialised); daemon
    processes plus an atexit hook so no worker outlives the trainer.
    """

    def __init__(self, world: SCMWorld, seed: int, batch: int, start_index: int,
                 n_workers: int, depth: int = 4, connect_timeout: float = 180.0):
        from multiprocessing.connection import Listener
        import threading
        assert n_workers >= 1 and depth >= 1
        ctx = mp.get_context("spawn")
        self.W, self.start, self.next = n_workers, start_index, start_index
        self.stop = ctx.Event()
        authkey = os.urandom(32)
        # backlog must cover every worker connecting at once; the default (1)
        # makes simultaneous connects time out at the TCP level
        self.listener = Listener(("127.0.0.1", 0), "AF_INET", backlog=n_workers + 4, authkey=authkey)
        self.procs = [ctx.Process(target=_sampler_worker, daemon=True,
                                  args=(world, seed, batch, w, n_workers, start_index, depth,
                                        self.listener.address, authkey, self.stop))
                      for w in range(n_workers)]
        for p in self.procs:
            p.start()
        atexit.register(self.close)
        self.conns: List[Optional[object]] = [None] * n_workers

        def accept_all():
            try:
                for _ in range(n_workers):
                    c = self.listener.accept()
                    self.conns[c.recv()] = c
            except OSError:
                if not self.stop.is_set():
                    raise
        t = threading.Thread(target=accept_all, daemon=True)
        t.start()
        t.join(connect_timeout)
        if t.is_alive() or any(c is None for c in self.conns):
            codes = [p.exitcode for p in self.procs]
            self.close()
            raise RuntimeError(f"sampler workers did not all connect within {connect_timeout:.0f}s "
                               f"(exit codes {codes}); try --sampler-workers 0")

    def get(self) -> Tuple[dict, dict]:
        w = (self.next - self.start) % self.W
        conn = self.conns[w]
        while not conn.poll(5.0):
            if not self.procs[w].is_alive():
                raise RuntimeError(f"sampler worker {w} died (exit code {self.procs[w].exitcode})")
        arrays, mix, i = conn.recv()
        conn.send(1)                                     # return the credit
        assert i == self.next, f"sampler stream out of order: got batch {i}, expected {self.next}"
        self.next += 1
        return {k: torch.from_numpy(v) for k, v in arrays.items()}, mix

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        self.stop.set()
        for c in getattr(self, "conns", []):
            with contextlib.suppress(Exception):
                c.close()
        with contextlib.suppress(Exception):
            self.listener.close()
        for p in self.procs:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()


class StratifiedEvalSet:
    """A FIXED held-out set with at least `n_per` examples in every hop stratum.

    Why fixed and why oversampled: the generator's natural stratum mix is
    78-85% non-descendant queries and 1-2% hop>=3, so a 1,000-example batch
    holds ~10-18 three-hop examples and a "100%" on that stratum carries a
    Wilson 95% interval of roughly [72%, 100%]. This set keeps drawing until
    every stratum has >= n_per examples, under a seed that is INDEPENDENT of the
    training seed (so every arm and every training seed is scored on the same
    examples), and reports per stratum:

        acc, n, Wilson 95% interval,
        copy baseline  -- accuracy of answering with the queried node's OBSERVED
                          value (the floor a copying model achieves; 21-51% on
                          multi-hop strata, far above 1/K),
        oracle ceiling -- (v9) accuracy of `toy_oracle`, which reads ONLY the
                          model-input tokens. Exactly 1.0 on every stratum when
                          the task is identifiable (shown / unit); the Monte
                          Carlo Bayes ceiling (~0.4 on hop strata) for hidden,
        chance floor   -- 1/K.

    `n_per` is a floor; strata that are common in the generator will have more.
    """

    def __init__(self, world: "SCMWorld", n_per: int = 200, seed: int = 12345,
                 batch: int = 512, max_draws: int = 2000, only: Optional[List[str]] = None,
                 legacy_early_stop: bool = False, oracle_samples: int = 64):
        """max_draws (v8: 2000 batches, was 400) bounds generation; hop3plus is
        the scarce stratum. `only` restricts the set to the named strata (the
        convergence monitor keeps just the hardest one).

        v8 FIX: <= v7 stopped drawing the first time a batch contained no
        example of ANY under-filled stratum. Once only hop3plus (~1% of draws)
        was short, a single 512-draw batch without one ended generation, so
        the 200 floor was routinely missed whatever the budget.
        `legacy_early_stop=True` reproduces that, only so the audit can rebuild
        a pre-v8 run's exact eval set."""
        self.world = world
        self.names = SCMWorld.stratum_names()
        rng = np.random.default_rng(seed)
        keep = {k: [] for k in ("input_ids", "A", "obs_values", "query", "answer", "hop", "do_node",
                                "do_value", "ans_cue", "chain_len")}
        counts = np.zeros(len(self.names), dtype=np.int64)
        target = np.array([n_per if (only is None or nm in only) else 0 for nm in self.names])
        self.draws = 0
        for _ in range(max_draws):
            b = world.sample(rng, batch)
            self.draws += batch
            strat = SCMWorld.strata(b["hop"]).numpy()
            need = counts < target
            sel = need[strat]                       # keep examples from under-filled strata
            if not sel.any():
                if legacy_early_stop:
                    break
                continue
            for k in keep:
                keep[k].append(b[k][torch.from_numpy(sel)])
            counts += np.bincount(strat[sel], minlength=len(self.names))
            if (counts >= target).all():
                break
        if not keep["hop"]:
            raise RuntimeError(f"StratifiedEvalSet N={world.N}: no examples of {only or self.names} in "
                               f"{self.draws:,} draws")
        self.data = {k: torch.cat(v, 0) for k, v in keep.items()}
        self.strat = SCMWorld.strata(self.data["hop"])
        self.counts = {nm: int((self.strat == i).sum()) for i, nm in enumerate(self.names)}
        short = {nm: c for nm, c, t in zip(self.counts, self.counts.values(), target) if c < t}
        if short:
            print(f"  [eval] WARNING N={world.N}: strata below the {n_per} floor after "
                  f"{max_draws * batch:,} draws: {short}. Wilson intervals on these will be wide; "
                  f"raise --eval-per-stratum draws or accept the width.", flush=True)
        self.n = int(self.data["hop"].shape[0])
        self._baselines(oracle_samples, seed)

    def _baselines(self, oracle_samples: int, seed: int) -> None:
        """Per-stratum floors and ceilings of this fixed set (the v9.1 block,
        moved here unchanged so MultiPathEvalSet shares it) and, v9.2, the
        per-example path statistics, the P strata and the single-shift baseline."""
        world = self.world
        # analytic chance floor and empirical copy baseline per stratum
        obs_at_q = self.data["obs_values"][torch.arange(self.n), self.data["query"]]
        copy_hit = (obs_at_q == self.data["answer"]).float()
        self.copy_baseline = {nm: float(copy_hit[self.strat == i].mean()) if self.counts[nm] else float("nan")
                              for i, nm in enumerate(self.names)}
        self.chance = 1.0 / world.K
        # v9: what a perfect reader of the MODEL INPUT scores on this very set
        o_pred, chain_ok = world.oracle_answers(self.data, n_samples=oracle_samples, seed=seed)
        o_hit = (o_pred == self.data["answer"]).float()
        self.oracle_ceiling = {nm: float(o_hit[self.strat == i].mean()) if self.counts[nm] else float("nan")
                               for i, nm in enumerate(self.names)}
        self.oracle_ceiling_all = float(o_hit.mean())
        self.oracle_chain = None
        if chain_ok is not None:                    # CoT: are the chain TARGETS determined too?
            self.oracle_chain = {nm: float(chain_ok[self.strat == i].float().mean()) if self.counts[nm]
                                 else float("nan") for i, nm in enumerate(self.names)}
            self.oracle_chain_all = float(chain_ok.float().mean())
        # v9.2: path statistics from the model-input tokens; P strata; single shift
        self.path = world.path_stats(self.data)
        self.pnames = list(P_STRATA)
        self.pstrat = self.path["P"].clamp(max=len(P_STRATA) - 1)
        self.pcounts = {nm: int((self.pstrat == i).sum()) for i, nm in enumerate(self.pnames)}
        self.single_hit = (self.path["single"] == self.data["answer"]).float()

        def mean(hit, m):
            return float(hit[m].mean()) if bool(m.any()) else float("nan")
        self.single_shift = {nm: mean(self.single_hit, self.strat == i) for i, nm in enumerate(self.names)}
        self.single_shift_all = float(self.single_hit.mean())
        self.copy_baseline_p = {nm: mean(copy_hit, self.pstrat == i) for i, nm in enumerate(self.pnames)}
        self.oracle_ceiling_p = {nm: mean(o_hit, self.pstrat == i) for i, nm in enumerate(self.pnames)}
        self.single_shift_p = {nm: mean(self.single_hit, self.pstrat == i) for i, nm in enumerate(self.pnames)}

    def baselines(self, nm: str) -> Tuple[float, float, float]:
        """(copy baseline, oracle ceiling, single-shift accuracy) of the stratum
        `nm`: 'all', a hop stratum or a P stratum. 'all' keeps the v9.1 copy
        figure (the mean of the hop strata's copy baselines)."""
        if nm == "all":
            return (float(np.nanmean(list(self.copy_baseline.values()))), self.oracle_ceiling_all,
                    self.single_shift_all)
        if nm in self.copy_baseline:
            return self.copy_baseline[nm], self.oracle_ceiling[nm], self.single_shift[nm]
        return self.copy_baseline_p[nm], self.oracle_ceiling_p[nm], self.single_shift_p[nm]

    def batches(self, batch: int, device):
        for i in range(0, self.n, batch):
            yield {k: v[i:i + batch].to(device) for k, v in self.data.items()}, \
                  self.strat[i:i + batch].to(device)

    def summarise(self, correct: torch.Tensor, strat: torch.Tensor, prefix: str) -> dict:
        """correct: (n,) 0/1 over the whole set in order. Returns flat CSV columns."""
        row = {f"{prefix}n": int(correct.numel()),
               f"{prefix}acc": f"{float(correct.float().mean()):.4f}"}
        for i, nm in enumerate(self.names):
            m = strat == i
            n = int(m.sum())
            if n == 0:
                continue
            k = int(correct[m].sum())
            lo, hi = wilson_interval(k, n)
            row[f"{prefix}n_{nm}"] = n
            row[f"{prefix}acc_{nm}"] = f"{k / n:.4f}"
            row[f"{prefix}wilson_lo_{nm}"] = f"{lo:.4f}"
            row[f"{prefix}wilson_hi_{nm}"] = f"{hi:.4f}"
            row[f"{prefix}copy_{nm}"] = f"{self.copy_baseline[nm]:.4f}"
            row[f"{prefix}oracle_{nm}"] = f"{self.oracle_ceiling[nm]:.4f}"
            row[f"{prefix}chance_{nm}"] = f"{self.chance:.4f}"
        return row


class MultiPathEvalSet(StratifiedEvalSet):
    """v9.2: a FIXED set of MULTI-PATH queries: at least `n_per` examples with
    P >= 2 directed x->y paths in each of hop1 / hop2 / hop3plus, drawn from
    the world's own generator under a seed of its own (independent of the
    training seed and of --eval-seed).

    Why: on the standard set 61-78% of hop queries have exactly one path, and
    "reachable, so shift once" answers those without counting anything
    (single-shift accuracy 0.82 / 0.69 / 0.72 at N=12, unit weights). On this
    set that heuristic is right only when P = 1 mod K or the intervention is
    null, so accuracy here measures summation over paths. P is computed from
    the model-input tokens (`path_stats`), like every other statistic of the
    set. Strata are the hop strata; nondesc and self are empty by construction.
    """

    def __init__(self, world: "SCMWorld", n_per: int = MULTIPATH_PER_STRATUM, seed: int = MULTIPATH_SEED,
                 batch: int = 512, max_draws: int = 20000, oracle_samples: int = 64, p_min: int = 2):
        self.world = world
        self.names = SCMWorld.stratum_names()
        self.p_min = p_min
        rng = np.random.default_rng(seed)
        keep = {k: [] for k in ("input_ids", "A", "obs_values", "query", "answer", "hop", "do_node",
                                "do_value", "ans_cue", "chain_len")}
        counts = np.zeros(len(self.names), dtype=np.int64)
        target = np.array([0, 0, n_per, n_per, n_per])
        self.draws = 0
        for _ in range(max_draws):
            b = world.sample(rng, batch)
            self.draws += batch
            strat = SCMWorld.strata(b["hop"]).numpy()
            cand = np.nonzero((counts < target)[strat])[0]        # hop >= 1, stratum still short
            if len(cand) == 0:
                continue
            ci = torch.from_numpy(cand)
            P = world.path_stats({"input_ids": b["input_ids"][ci], "ans_cue": b["ans_cue"][ci]})["P"].numpy()
            sel = cand[P >= p_min]
            if len(sel) == 0:
                continue
            si = torch.from_numpy(sel)
            for k in keep:
                keep[k].append(b[k][si])
            counts += np.bincount(strat[sel], minlength=len(self.names))
            if (counts >= target).all():
                break
        if not keep["hop"]:
            raise RuntimeError(f"MultiPathEvalSet N={world.N}: no query with P >= {p_min} in {self.draws:,} draws")
        self.data = {k: torch.cat(v, 0) for k, v in keep.items()}
        self.strat = SCMWorld.strata(self.data["hop"])
        self.counts = {nm: int((self.strat == i).sum()) for i, nm in enumerate(self.names)}
        short = {nm: c for nm, c, tg in zip(self.counts, self.counts.values(), target) if c < tg}
        if short:
            print(f"  [eval] WARNING multi-path set N={world.N}: strata below the {n_per} floor after "
                  f"{self.draws:,} draws: {short}", flush=True)
        self.n = int(self.data["hop"].shape[0])
        self._baselines(oracle_samples, seed)
        assert int(self.path["P"].min()) >= p_min and int(self.path["hop"].min()) >= 1


def _hungarian(cost: List[List[float]]) -> List[int]:
    """Optimal square assignment, O(n^3), minimising total cost.

    Self-contained on purpose. scipy.optimize.linear_sum_assignment would do the
    same job, but importing scipy alongside torch pulls in a second OpenMP
    runtime, which on some platforms aborts the process outright. The matrix
    here is at most n_vars x n_vars (<= 96), so a plain implementation costs
    nothing measurable.
    """
    n = len(cost)
    INF = float("inf")
    u = [0.0] * (n + 1); v = [0.0] * (n + 1)
    p = [0] * (n + 1); way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, -1
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    out = [0] * n
    for j in range(1, n + 1):
        if p[j] > 0:
            out[p[j] - 1] = j - 1
    return out


@torch.no_grad()
def slot_variable_alignment(model, world: "SCMWorld", rng, args, device,
                            n_batches: int = 8) -> dict:
    """How well do the engine's latent slots line up with simulator variables?

    Nothing in the architecture ties latent slot j to simulator variable k; the
    mapping, if any, has to be learned. This measures it: reduce each slot to a
    scalar (its projection onto its own leading principal direction across the
    sample), correlate every slot against every variable's observed value, then
    take the permutation maximising total |correlation| -- an exact Hungarian
    assignment, so "best permutation" means optimal and not greedy.

    Reported against a chance floor computed by permuting the same matrix,
    because the best of n! permutations sits well above zero even for unrelated
    quantities and the raw number alone is unreadable.

    THIS IS A PROBE, NOT A CAUSAL CLAIM. This project's own evaluation rule is
    that a value can be linearly decodable at 0.9 and still have no causal
    effect under patching. A high alignment score licenses no statement about
    the engine *using* the alignment; only intervening on the slots would.

    All linear algebra stays in torch: numpy's MKL and torch's OpenMP runtime
    clash on Windows, and this routine runs inside the training process.
    """
    if getattr(model, "causal", None) is None:
        return {}
    was_training = model.training
    model.eval()
    Zs, Vs = [], []
    for _ in range(n_batches):
        b = world.sample(rng, args.batch)
        ids = b["input_ids"].to(device)
        out = model(ids, n_steps=args.r, a_given=world.graph_tokens(ids, n_out=model.cfg.causal.n_vars))
        cz = out.get("causal")
        if cz is None:
            if was_training:
                model.train()
            return {}
        Zs.append(cz["z_factual"].float().cpu())
        Vs.append(b["obs_values"])
    if was_training:
        model.train()

    Z = torch.cat(Zs, 0)                       # (n_samp, n_slot, d_v)
    V = torch.cat(Vs, 0).float()               # (n_samp, n_var)
    n_samp, n_slot, _ = Z.shape
    n_var = V.shape[1]
    if n_samp < 8:
        return {}

    # each slot -> a scalar via its own leading principal direction
    Zc = Z - Z.mean(0, keepdim=True)
    summ = torch.empty(n_samp, n_slot)
    for j in range(n_slot):
        try:
            _, _, vt = torch.linalg.svd(Zc[:, j, :], full_matrices=False)
            summ[:, j] = Zc[:, j, :] @ vt[0]
        except Exception:
            summ[:, j] = Zc[:, j, 0]

    sz = (summ - summ.mean(0, keepdim=True)) / (summ.std(0, keepdim=True) + 1e-9)
    vz = (V - V.mean(0, keepdim=True)) / (V.std(0, keepdim=True) + 1e-9)
    corr = (sz.t() @ vz / n_samp).abs()                      # (n_slot, n_var)

    n = min(n_slot, n_var)
    sub = corr[:n, :n]
    perm = _hungarian((-sub).tolist())
    best = float(torch.tensor([sub[i, perm[i]] for i in range(n)]).mean())
    g = torch.Generator().manual_seed(0)
    chance = float(torch.stack([
        sub[torch.arange(n), torch.randperm(n, generator=g)].mean() for _ in range(50)
    ]).mean())
    identity = float(np.mean([perm[i] == i for i in range(n)]))
    return {
        "align_mean_corr": f"{best:.4f}",
        "align_chance_corr": f"{chance:.4f}",
        "align_gap": f"{best - chance:.4f}",
        "align_identity_frac": f"{identity:.4f}",
        "align_n_samples": n_samp,
    }


class InterventionEncoder(nn.Module):
    """Maps a simulator intervention (node, value) to the engine's do() inputs.

    The causal engine intervenes on LATENT variables; the simulator intervenes
    on observed ones. Nothing makes latent slot i correspond to simulator
    variable i -- that alignment has to be learned, and the supervision that
    pushes it is `structure_proposal` (graph in the engine's own indexing) plus
    `effect_supervised`. This module is experiment scaffolding, not part of the
    architecture, which is why it lives here and not in carma/.
    """

    def __init__(self, n_vars: int, n_values: int, d_var: int):
        super().__init__()
        self.n_vars = n_vars
        self.value_embed = nn.Embedding(n_values, d_var)
        nn.init.normal_(self.value_embed.weight, std=d_var ** -0.5)

    def forward(self, node: torch.Tensor, value: torch.Tensor, d_var: int):
        B = node.shape[0]
        do_mask = torch.zeros(B, self.n_vars, dtype=torch.bool, device=node.device)
        do_mask[torch.arange(B, device=node.device), node] = True
        do_values = torch.zeros(B, self.n_vars, d_var, device=node.device,
                                dtype=self.value_embed.weight.dtype)
        do_values[torch.arange(B, device=node.device), node] = self.value_embed(value)
        return do_mask, do_values


# ===========================================================================
# Task B -- text corpus
# ===========================================================================
class TokenCorpus:
    """Memory-mapped uint16 token file with a resumable cursor.

    Sequential rather than random sampling, so that `cursor` alone restores the
    exact data position after a Spot preemption. Random sampling would need the
    sampler RNG restored instead, which is more state and more ways to be wrong.
    """

    def __init__(self, path: str, block: int, batch: int, vocab_size: int):
        self.path, self.block, self.batch = path, block, batch
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.cursor = 0

        # Cross-check against the tokeniser that produced this file. A BPE run on
        # a small corpus can stop short of its target vocabulary -- 1 MB of
        # TinyStories yields ~7.3k merges, not 8192 -- and launching at the
        # nominal size would waste an embedding block and hide the mismatch.
        # prepare_data.py writes meta.json beside the .bin for exactly this.
        meta_p = pathlib.Path(path).with_name("meta.json")
        if meta_p.exists():
            try:
                tok_vocab = json.loads(meta_p.read_text()).get("vocab_size")
            except Exception:
                tok_vocab = None
            if tok_vocab is not None and int(tok_vocab) != int(vocab_size):
                raise ValueError(
                    f"vocabulary mismatch: {meta_p} reports vocab_size={tok_vocab} but "
                    f"the model is configured for --vocab {vocab_size}. Rerun with "
                    f"--vocab {tok_vocab}, or rebuild the data at {vocab_size}.")

        n_bad = int((np.asarray(self.data[:65536]) >= vocab_size).sum())
        if n_bad:
            raise ValueError(f"{path}: {n_bad} of the first 65536 tokens are >= "
                             f"vocab_size={vocab_size}; retokenise or raise --vocab")
        need = batch * block + 1
        if len(self.data) < need:
            raise ValueError(f"{path} holds {len(self.data)} tokens, need >= {need}")

    def __len__(self) -> int:
        return len(self.data)

    def next_batch(self, device) -> Tuple[torch.Tensor, torch.Tensor]:
        span = self.batch * self.block + 1
        if self.cursor + span > len(self.data):
            self.cursor = 0                              # wrap; epoch boundary
        chunk = np.asarray(self.data[self.cursor:self.cursor + span]).astype(np.int64)
        self.cursor += self.batch * self.block
        x = torch.from_numpy(chunk[:-1]).view(self.batch, self.block)
        y = torch.from_numpy(chunk[1:]).view(self.batch, self.block)
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def write_synthetic_bin(path: str, n_tokens: int, vocab: int, seed: int = 0) -> None:
    """Only for the CPU smoke test. Not a substitute for a corpus."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, vocab, size=n_tokens, dtype=np.uint16)
    arr.tofile(path)


# ===========================================================================
# the dense control arm
# ===========================================================================
class DenseBaseline(nn.Module):
    """Plain pre-norm transformer from the same primitives as CARMA.

    No recurrence, no workspace, no causal engine, no halting. It exists to
    answer "would a plain transformer of the same size have done this?", which
    the evaluation plan requires at every scale.
    """

    def __init__(self, bb: BackboneConfig, n_layers: int,
                 workspace_cfg=None, workspace_every: int = 0, n_registers: int = 0,
                 allow_noncausal_legacy: bool = False):
        super().__init__()
        self.cfg = bb
        self.n_layers = n_layers
        self.embed = nn.Embedding(bb.vocab_size, bb.d_model)
        # dense_registers arm: `n_registers` learned tokens PREPENDED to every
        # sequence. Under the causal mask they can be read by every position
        # but can only attend to each other, so they add memory capacity and
        # attention-sink keys at a matched slot count WITHOUT a write path.
        self.n_registers = int(n_registers)
        self.registers = (nn.Parameter(torch.randn(self.n_registers, bb.d_model) * bb.init_embed_std)
                          if self.n_registers else None)
        self.rope = RotaryCache(bb.d_head, bb.max_seq_len + self.n_registers, bb.rope_theta)
        self.blocks = build_stack(bb, n_layers, moe_offset=0)
        # dense_workspace arm: the SAME slot-competition workspace the looped
        # core visits once per loop, visited here once every `workspace_every`
        # blocks (set to n_core_layers so the visit cadence per block matches).
        # This is Niu 2606.20737's control: if a dense model with a re-readable
        # shared memory closes the gap, the loop was not the operative factor.
        self.workspace = (GlobalWorkspace(bb.d_model, workspace_cfg, bb.norm_eps, decoder=True,
                                          allow_noncausal_legacy=allow_noncausal_legacy)
                          if workspace_cfg is not None else None)
        self.workspace_every = workspace_every
        self.final_norm = RMSNorm(bb.d_model, bb.norm_eps)
        self.lm_head = nn.Linear(bb.d_model, bb.vocab_size, bias=False)
        if bb.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        self._init_parameters()

    def _init_parameters(self) -> None:
        bb = self.cfg
        n_res = bb.init_n_res or max(1, self.n_layers)
        res_scale = (2.0 * n_res) ** -0.5
        self.init_n_res, self.res_scale = int(n_res), float(res_scale)
        # v8: the workspace broadcast's out_proj is a residual output projection
        # too (CarmaModel always counted it; v7's DenseBaseline did not)
        residual_out = set()
        for m in self.modules():
            if hasattr(m, "wo"):
                residual_out.add(id(m.wo.weight))
            if hasattr(m, "w2"):
                residual_out.add(id(m.w2.weight))
            if isinstance(getattr(m, "out_proj", None), nn.Linear):
                residual_out.add(id(m.out_proj.weight))
        zero_out = getattr(bb, "init_out", "scaled") == "zero"
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=bb.init_embed_std)
            elif isinstance(m, nn.Linear):
                std = 0.02 if bb.init_scheme == "flat_0.02" else m.in_features ** -0.5
                if id(m.weight) in residual_out:
                    std *= res_scale
                nn.init.normal_(m.weight, std=std)
                if zero_out and id(m.weight) in residual_out:
                    nn.init.zeros_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, input_ids: torch.Tensor, **_) -> dict:
        B, T = input_ids.shape
        x = self.embed(input_ids)
        R0 = self.n_registers
        if R0:
            x = torch.cat([self.registers[None].expand(B, -1, -1).to(x.dtype), x], dim=1)
        T2 = T + R0
        cos, sin = self.rope.get(T2)
        mask = causal_mask(T2, x.device, x.dtype)
        moe_stats = []
        slots0 = (self.workspace.init_slots(B, x.device, x.dtype)
                  if self.workspace is not None else None)
        slots = slots0
        for i, blk in enumerate(self.blocks):
            x, st, _ = blk(x, cos, sin, mask)
            if st is not None:
                moe_stats.append(st)
            if self.workspace is not None and (i + 1) % self.workspace_every == 0:
                x, slots, _ = self.workspace(x, slots, query_slots=slots0)
        h = self.final_norm(x[:, R0:])
        return {"logits": self.lm_head(h), "hidden": h, "moe_stats": moe_stats,
                "causal": None, "p_halt": None}

    def loss(self, out: dict, targets: torch.Tensor, lm_override=None, **_) -> dict:
        if lm_override is not None:
            terms = {"lm": lm_override[0]}
        else:
            lg = out["logits"]
            ce = F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), targets[:, 1:].reshape(-1))
            terms = {"lm": ce}
        zl = [s["z_loss"] for s in out.get("moe_stats", []) if "z_loss" in s]
        if zl:
            terms["router_z"] = torch.stack(zl).mean()
        terms["total"] = sum(getattr(self.cfg_loss, k, 1.0 if k == "lm" else 0.0) * v
                             for k, v in terms.items())
        return terms


class _IdentityWorkspace(nn.Module):
    """Stands in for GlobalWorkspace in the looped_stripped arm.

    CarmaModel calls workspace(), workspace.init_slots() and workspace.broadcast()
    unconditionally; this module answers all three with no-ops, so the loop runs
    with no slot bottleneck and no broadcast while carma/ stays untouched.
    """

    def __init__(self, n_slots: int, d_model: int):
        super().__init__()
        self.n_slots, self.d_model = n_slots, d_model

    def init_slots(self, batch, device, dtype, generator=None, stochastic=False):
        return torch.zeros(batch, self.n_slots, self.d_model, device=device, dtype=dtype)

    @staticmethod
    def last(slots):
        return slots[:, -1] if slots.dim() == 4 else slots

    def forward(self, tokens, slots=None, key_padding_mask=None, query_slots=None):
        B, T, _ = tokens.shape
        if slots is None:
            slots = self.init_slots(B, tokens.device, tokens.dtype)
        attn = torch.full((B, 1, self.n_slots, T), 1.0 / self.n_slots,
                          device=tokens.device, dtype=tokens.dtype)
        return tokens, slots, attn

    def broadcast(self, tokens, slots):
        return torch.zeros_like(tokens)


class _UntiedCore(nn.Module):
    """R independent copies of the core stack; yields a different copy each loop.

    CarmaModel.forward iterates `for blk in self.core` once per loop. Making the
    core an iterable that advances to the next copy on every iteration gives
    weight-UNTIED looping at the same effective depth with no edit to carma/.
    `reset()` must be called before each forward; the looped_untied wrapper does.
    """

    def __init__(self, stacks: List[nn.ModuleList]):
        super().__init__()
        self.stacks = nn.ModuleList(stacks)
        self.step = 0

    def reset(self):
        self.step = 0

    def __iter__(self):
        idx = min(self.step, len(self.stacks) - 1)
        self.step += 1
        return iter(self.stacks[idx])

    def __len__(self):
        return len(self.stacks[0])


class LoopedUntied(CarmaModel):
    """looped_untied arm: identical topology to the looped model, weights NOT
    shared across the R loops. Separates 'recurrence' from 'depth': same
    effective depth, R times the core parameters."""

    def __init__(self, cfg: CarmaConfig, allow_noncausal_legacy: bool = False):
        super().__init__(cfg, allow_noncausal_legacy=allow_noncausal_legacy)
        import copy as _copy
        base = self.core
        stacks = [base] + [_copy.deepcopy(base) for _ in range(cfg.reasoning.r_max - 1)]
        for st in stacks[1:]:                       # fresh init per copy, not clones
            for m in st.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=m.in_features ** -0.5)
            # the copies must carry the same 1/sqrt(2 n_res) damping on their
            # residual output projections as the stack they were copied from
            for m in st.modules():
                for name in ("wo", "w2", "out_proj"):
                    lin = getattr(m, name, None)
                    if isinstance(lin, nn.Linear):
                        with torch.no_grad():
                            lin.weight.mul_(self.res_scale)
                            if getattr(cfg.backbone, "init_out", "scaled") == "zero":
                                lin.weight.zero_()
        self.core = _UntiedCore(stacks)

    def forward(self, *a, **kw):
        self.core.reset()
        return super().forward(*a, **kw)


class _NoRope(nn.Module):
    """--pos-enc nope: the RotaryCache interface with cos = 1, sin = 0, so
    apply_rope is the identity and attention sees no position information at
    all beyond the causal mask (NoPE; the brief cites arXiv:2510.14095 for
    position encoding as a candidate obstacle on graph tasks)."""

    def __init__(self, d_head: int, max_seq_len: int):
        super().__init__()
        self.register_buffer("cos", torch.ones(1, 1, max_seq_len, d_head), persistent=False)
        self.register_buffer("sin", torch.zeros(1, 1, max_seq_len, d_head), persistent=False)

    def get(self, seq_len: int, offset: int = 0):
        return (self.cos[:, :, offset:offset + seq_len], self.sin[:, :, offset:offset + seq_len])


class LoopedClean(nn.Module):
    """looped_clean arm (positioning §5): the cleanest loop-only control.

        embed -> prelude -> R x [ s <- s + (1/R) * N_post( Core(u) - u ),
                                  u  = N_pre(s) + loop_embed(r) ] -> coda -> lm_head

    * plain cross-entropy -- no world model, VICReg, verifier, calibration,
      metacognition, routing, PonderNet or halting terms (the stripped arm kept
      ten of them);
    * full backprop through all R passes (no truncated BPTT; the stripped arm
      backpropagated through the last 2 of 4);
    * the loop branch is scaled by 1/R, so R passes add at most O(1) to the
      residual stream whatever R is;
    * sandwich norm at the loop level: N_pre normalises the state entering the
      shared core, N_post normalises the branch it returns;
    * no workspace, no MoE, no causal engine; loop-index embedding kept.

    Init: prelude/coda follow --out-init like every other arm. The CORE's
    output projections are NOT zero-initialised even under --out-init zero:
    the branch is RMS-normalised, and RMSNorm of an exactly-zero branch has
    gradient 1/sqrt(eps) and would jump the branch from 0 to unit RMS after
    the first update. The 1/R scale and N_post bound the branch instead.

    Diagnostics returned every forward (no grad): `loop_state_rms` (RMS of s
    after each pass, index 0 = prelude output), `loop_update_rms` (RMS of each
    pass's scaled branch) and `loop_cos_final` (mean token-wise cosine
    similarity between different positions of the final loop state -- the
    representation-collapse signature of a failed loop, Geiping 2502.05171).
    """

    def __init__(self, bb: BackboneConfig, r_max: int, loop_embed_kind: str = "learned"):
        super().__init__()
        from carma.model import SinusoidalLoopEmbedding
        self.cfg = bb
        D = bb.d_model
        self.r_max = r_max
        self.embed = nn.Embedding(bb.vocab_size, D)
        self.rope = RotaryCache(bb.d_head, bb.max_seq_len, bb.rope_theta)
        self.prelude = build_stack(bb, bb.n_prelude_layers, moe_offset=0)
        self.core = build_stack(bb, bb.n_core_layers, moe_offset=bb.n_prelude_layers)
        self.coda = build_stack(bb, bb.n_coda_layers, moe_offset=bb.n_prelude_layers + bb.n_core_layers)
        self.norm_pre = RMSNorm(D, bb.norm_eps)
        self.norm_post = RMSNorm(D, bb.norm_eps)
        if loop_embed_kind == "sinusoidal":
            self.loop_embed = SinusoidalLoopEmbedding(D, scale=bb.init_embed_std)
        else:
            self.loop_embed = nn.Embedding(r_max, D)
        self.loop_extrapolable = loop_embed_kind == "sinusoidal"
        self.final_norm = RMSNorm(D, bb.norm_eps)
        self.lm_head = nn.Linear(D, bb.vocab_size, bias=False)
        if bb.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        self._init_parameters(r_max)

    def _init_parameters(self, r: int) -> None:
        bb = self.cfg
        n_res = bb.init_n_res or (bb.n_prelude_layers + r * bb.n_core_layers + bb.n_coda_layers)
        res_scale = (2.0 * n_res) ** -0.5
        self.init_n_res, self.res_scale = int(n_res), float(res_scale)
        zero_out = getattr(bb, "init_out", "scaled") == "zero"
        core_ids = {id(p) for p in self.core.parameters()}
        residual_out = set()
        for m in self.modules():
            for name in ("wo", "w2"):
                if isinstance(getattr(m, name, None), nn.Linear):
                    residual_out.add(id(getattr(m, name).weight))
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=bb.init_embed_std)
            elif isinstance(m, nn.Linear):
                std = 0.02 if bb.init_scheme == "flat_0.02" else m.in_features ** -0.5
                if id(m.weight) in residual_out:
                    std *= res_scale
                nn.init.normal_(m.weight, std=std)
                if zero_out and id(m.weight) in residual_out and id(m.weight) not in core_ids:
                    nn.init.zeros_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _stack(self, stack, x, cos, sin, mask):
        for blk in stack:
            x, _, _ = blk(x, cos, sin, mask)
        return x

    # v9.1 hooks. No-ops here; LoopedCleanWS fills them. Both arms run the ONE
    # forward below, so the workspace is the only thing that can differ.
    def _loop_begin(self, batch: int, x: torch.Tensor):
        return None

    def _loop_visit(self, c: torch.Tensor, ws):
        return c, ws

    def _loop_report(self, ws) -> dict:
        return {}

    def forward(self, input_ids: torch.Tensor, n_steps: Optional[int] = None,
                pass_readout_pos: Optional[torch.Tensor] = None, **_) -> dict:
        """pass_readout_pos (v9.2, evaluation only): a (B,) tensor of positions.
        When given, the state after EVERY pass of this same forward is also put
        through coda + final norm + head and its logits at those positions are
        returned as out["pass_logits"], shape (R, B, V). The last entry is the
        model's own logits there. Nothing else in the forward changes."""
        B, T = input_ids.shape
        R = int(n_steps or self.r_max)
        if not self.loop_extrapolable:
            R = min(R, self.r_max)
        x = self.embed(input_ids)
        cos, sin = self.rope.get(T)
        mask = causal_mask(T, x.device, x.dtype)
        s = self._stack(self.prelude, x, cos, sin, mask)
        state_rms = [float(s.detach().float().pow(2).mean().sqrt())]
        upd_rms = []
        pass_states = [] if pass_readout_pos is not None else None
        ws = self._loop_begin(B, x)
        for r in range(R):
            u = self.norm_pre(s) + self.loop_embed(torch.full((1,), r, device=s.device, dtype=torch.long))
            c = self._stack(self.core, u, cos, sin, mask)
            c, ws = self._loop_visit(c, ws)
            upd = self.norm_post(c - u) / R
            s = s + upd
            if pass_states is not None:
                pass_states.append(s)
            upd_rms.append(float(upd.detach().float().pow(2).mean().sqrt()))
            state_rms.append(float(s.detach().float().pow(2).mean().sqrt()))
        with torch.no_grad():
            sn = F.normalize(s.detach().float(), dim=-1)
            G = sn @ sn.transpose(1, 2)
            off = (G.sum((1, 2)) - G.diagonal(dim1=1, dim2=2).sum(-1)) / max(1, T * (T - 1))
            cos_final = float(off.mean())
        h = self.final_norm(self._stack(self.coda, s, cos, sin, mask))
        out = {"logits": self.lm_head(h), "hidden": h, "moe_stats": [], "causal": None,
               "p_halt": None, "n_steps_executed": R, "loop_state_rms": state_rms,
               "loop_update_rms": upd_rms, "loop_cos_final": cos_final}
        out.update(self._loop_report(ws))
        if pass_states is not None:
            ar = torch.arange(B, device=s.device)
            out["pass_logits"] = torch.stack([
                self.lm_head(self.final_norm(self._stack(self.coda, sr, cos, sin, mask))[ar, pass_readout_pos])
                for sr in pass_states])
        return out

    def loss(self, out: dict, targets: torch.Tensor, lm_override=None, **_) -> dict:
        if lm_override is not None:
            lm = lm_override[0]
        else:
            lg = out["logits"]
            lm = F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), targets[:, 1:].reshape(-1))
        return {"lm": lm, "total": lm}


class LoopedCleanWS(LoopedClean):
    """looped_clean_ws arm (v9.1): looped_clean plus the causal slot workspace.

        embed -> prelude -> R x [ u = N_pre(s) + loop_embed(r)
                                  c = Core(u)
                                  c, slots = Workspace(c, slots)        <- the one addition
                                  s <- s + (1/R) * N_post(c - u) ] -> coda -> lm_head

    Exactly one variable differs from looped_clean: the workspace.

    * The loop is LoopedClean.forward itself (this class only fills its two
      hooks): same prelude / shared core / coda, same loop count, same
      sandwich norm, same 1/R branch scale, same loop-index embedding, plain
      cross-entropy (the inherited `loss`), full backprop through all R passes
      -- including through the slot state, which is carried from pass to pass
      and never detached. No MoE, no PonderNet, no halting, no auxiliary loss.
    * The workspace is dense_workspace's module, called the way DenseBaseline
      calls it: GlobalWorkspace(decoder=True) in causal mode, write_mode
      "competition" (softmax over slots per token, prefix-cumulative write so
      the slots read at position t are a function of tokens <= t), queries
      from the position-independent initial slots on every visit, --ws-mlp
      honoured. It is visited once per loop pass, where dense_workspace visits
      it once per n_core_layers blocks: on the output of the core stack.
    * Placement. The visit sits INSIDE the loop branch, before N_post. The
      broadcast therefore reaches the state only through the same N_post and
      1/R that bound the core's own update, and the two properties that define
      looped_clean (R passes add O(1) to the stream; every per-pass update is
      RMS-normalised) still hold. Applying the workspace to the state after
      the update (CarmaModel's placement) would add a second, un-normalised,
      un-scaled residual path R times -- a second variable.
    * Init. LoopedClean.__init__ runs first and consumes the global RNG
      exactly as in looped_clean; the workspace is then built and initialised
      from a PRIVATE generator and the global RNG state is restored. Under the
      same seed every parameter the two arms share is bit-identical and so is
      everything drawn from the global RNG afterwards. The workspace follows
      DenseBaseline's rule: fan-in std, out_proj x 1/sqrt(2 n_res) and zero
      under --out-init zero (so at init, under the default, this arm computes
      looped_clean's function exactly; the core is still exempt from zero
      init, and the branch c - u is never zero).
    * `close_workspace_gate_()` forces the broadcast gate to exactly 0. The
      gate is the workspace's only path into the token stream, so the logits
      are then looped_clean's (tests N3/N4).

    COST. The workspace adds parameters and, with the default per-(position,
    slot) write MLP, 8*T*S*D^2 FLOPs per visit: this arm is not budget-matched
    to looped_clean. run_one prints both arms' parameters and measured FLOPs.

    Extra diagnostics (no grad): `ws_bcast_rms` (RMS of the broadcast added to
    the core output at each visit; 0 = the workspace is not being used),
    `ws_gate_mean` (mean sigmoid of the broadcast gate) and `workspace` (slot
    competition statistics of the last visit).
    """

    def __init__(self, bb: BackboneConfig, r_max: int, loop_embed_kind: str = "learned",
                 workspace_cfg=None):
        if workspace_cfg is None:
            raise ValueError("LoopedCleanWS needs a WorkspaceConfig")
        if not getattr(workspace_cfg, "causal", False):
            raise ValueError("looped_clean_ws exists only with the causal workspace (workspace.causal=True); "
                             "it has no pre-v8 form")
        super().__init__(bb, r_max, loop_embed_kind)          # RNG use identical to looped_clean
        st = torch.get_rng_state()
        self.workspace = GlobalWorkspace(bb.d_model, workspace_cfg, bb.norm_eps, decoder=True)
        self._init_workspace(st)
        torch.set_rng_state(st)                               # the global stream never saw the workspace

    def _init_workspace(self, rng_state_before: torch.Tensor) -> None:
        bb, ws = self.cfg, self.workspace
        fork = torch.Generator(device="cpu")
        fork.set_state(rng_state_before)
        g = torch.Generator(device="cpu").manual_seed(int(torch.randint(0, 2 ** 62, (1,), generator=fork)))
        zero_out = getattr(bb, "init_out", "scaled") == "zero"
        with torch.no_grad():
            ws.slot_init_mu.copy_(torch.randn(ws.slot_init_mu.shape, generator=g) * 0.02)
            for m in ws.modules():
                if not isinstance(m, nn.Linear):
                    continue
                std = 0.02 if bb.init_scheme == "flat_0.02" else m.in_features ** -0.5
                if m is ws.out_proj:                          # the residual output projection
                    std *= self.res_scale
                m.weight.copy_(torch.randn(m.weight.shape, generator=g) * std)
                if zero_out and m is ws.out_proj:
                    m.weight.zero_()
                if m.bias is not None:
                    m.bias.zero_()

    def close_workspace_gate_(self) -> "LoopedCleanWS":
        """Force the workspace's write into the token stream to exactly zero:
        sigmoid(-inf) == 0.0, and the gate multiplies the whole broadcast."""
        with torch.no_grad():
            self.workspace.bcast_gate.fill_(float("-inf"))
        self.workspace.bcast_gate.requires_grad_(False)
        return self

    def _loop_begin(self, batch: int, x: torch.Tensor):
        slots0 = self.workspace.init_slots(batch, x.device, x.dtype)
        return {"slots0": slots0, "slots": slots0, "attn": None, "bcast_rms": []}

    def _loop_visit(self, c: torch.Tensor, ws):
        # the call DenseBaseline makes; per-position slot state (B, T, S, D)
        # carried across passes, NOT detached (full BPTT)
        c2, ws["slots"], ws["attn"] = self.workspace(c, ws["slots"], query_slots=ws["slots0"])
        ws["bcast_rms"].append(float((c2 - c).detach().float().pow(2).mean().sqrt()))
        return c2, ws

    def _loop_report(self, ws) -> dict:
        return {"ws_bcast_rms": ws["bcast_rms"],
                "ws_gate_mean": float(torch.sigmoid(self.workspace.bcast_gate.detach().float()).mean()),
                "workspace": GlobalWorkspace.competition_stats(ws["attn"])}


class KeyMemory(nn.Module):
    """v9.3, design D2 of research_v10.md: a causal key-addressed memory with a
    SUM-PRESERVING read (normalise=False, looped_clean_sum) or the normalised
    read of the same module (normalise=True, looped_clean_mean).

        beta_j = sigmoid(w_beta . h_j)          k_j = W_k h_j / ||W_k h_j||
        v_j    = W_v h_j                        q_t = W_q h_t / ||W_q h_t||
        F_t    = sum_{j<=t} beta_j v_j k_j^T
        o_t    = F_t q_t   [ / (eps + sum_{j<=t} beta_j |k_j . q_t|)  if normalise ]
        out_t  = h_t + gamma * W_o o_t

    F_t q_t = sum_{j<=t} beta_j (k_j . q_t) v_j, so the read is computed as
    S @ v with S[t, j] = beta_j (k_j . q_t) for j <= t and exactly 0 for
    j > t (masked_fill), so position t reads only positions <= t. This is the
    cumulative outer-product recurrence
    without the (T, d_v, d_k) state. A sum read grows with the number of
    matching writes (count-sensitive); the normalised read is their weighted
    mean (count-blind, Xu et al. 1810.00826). Everything else is shared.

    No input normalisation is applied: h is the core's output as the formula
    states (keys and queries are unit vectors whatever |h| is; v and beta are
    not). forward returns (out, o)."""

    def __init__(self, d_model: int, d_k: int = MEM_DK, d_v: int = MEM_DV, normalise: bool = False,
                 eps: float = MEM_EPS):
        super().__init__()
        self.w_beta = nn.Linear(d_model, 1)
        self.w_k = nn.Linear(d_model, d_k, bias=False)
        self.w_q = nn.Linear(d_model, d_k, bias=False)
        self.w_v = nn.Linear(d_model, d_v, bias=False)
        self.w_o = nn.Linear(d_v, d_model, bias=False)
        self.gamma = nn.Parameter(torch.ones(()))
        self.normalise, self.eps, self.d_k, self.d_v = bool(normalise), float(eps), d_k, d_v

    def forward(self, h: torch.Tensor):
        T = h.shape[1]
        beta = torch.sigmoid(self.w_beta(h)).transpose(1, 2)              # (B, 1, T): beta_j
        k = F.normalize(self.w_k(h), dim=-1)
        q = F.normalize(self.w_q(h), dim=-1)
        v = self.w_v(h)
        later = torch.ones(T, T, dtype=torch.bool, device=h.device).triu(1)   # j > t
        S = ((q @ k.transpose(1, 2)) * beta).masked_fill(later, 0.0)      # S[t, j] = beta_j (k_j . q_t)
        o = S @ v                                                         # o_t = F_t q_t
        o = o / (self.eps + S.abs().sum(-1, keepdim=True)) if self.normalise else o   # the one line
        return h + self.gamma * self.w_o(o), o


class LoopedCleanMem(LoopedClean):
    """looped_clean_sum / looped_clean_mean arms (v9.3): looped_clean plus one
    KeyMemory, visited once per loop pass.

        embed -> prelude -> R x [ u = N_pre(s) + loop_embed(r)
                                  c = Core(u)
                                  c = KeyMemory(c)                      <- the one addition
                                  s <- s + (1/R) * N_post(c - u) ] -> coda -> lm_head

    * The loop is LoopedClean.forward (this class fills its hooks), as for
      looped_clean_ws, and the memory sits where the workspace sits: on the
      core's output, inside the branch, before N_post and 1/R.
      NOTE: N_post is a per-token RMS norm of the whole branch c - u. A common
      rescaling of the branch is normalised away, so a count carried by the
      MAGNITUDE of the memory read survives only relative to the rest of the
      branch (the direction of c - u + gamma W_o o changes with |o| as long
      as c - u is not negligible). This is the placement the D2 brief asked
      for; it is a property to keep in mind when reading a null result.
    * Recomputed from the current states every pass: nothing is carried
      between passes, so --eval-loops r and the per-pass readout need nothing
      new.
    * Init: LoopedClean.__init__ runs first and uses the global RNG exactly as
      looped_clean; the memory is initialised from a private generator and
      the global state restored, so shared parameters are bit-identical under
      the same seed. w_beta, W_k, W_q, W_v: fan-in std (0.02 under
      flat_0.02); W_o: fan-in x 1/sqrt(2 n_res), zero under --out-init zero;
      biases 0; gamma = 1. The sum and mean arms draw identical memory
      weights (the normalise flag uses no randomness).
    * close_memory_() sets gamma = 0 exactly: the arm then computes
      looped_clean's logits.
    Extra diagnostics (no grad): mem_write_rms (RMS of gamma W_o o per visit)
    and mem_read_rms (RMS of o per visit), mem_gamma."""

    def __init__(self, bb: BackboneConfig, r_max: int, loop_embed_kind: str = "learned",
                 normalise: bool = False):
        super().__init__(bb, r_max, loop_embed_kind)          # RNG use identical to looped_clean
        st = torch.get_rng_state()
        self.memory = KeyMemory(bb.d_model, MEM_DK, MEM_DV, normalise=normalise)
        self._init_memory(st)
        torch.set_rng_state(st)                               # the global stream never saw the memory

    def _init_memory(self, rng_state_before: torch.Tensor) -> None:
        bb, mem = self.cfg, self.memory
        fork = torch.Generator(device="cpu")
        fork.set_state(rng_state_before)
        g = torch.Generator(device="cpu").manual_seed(int(torch.randint(0, 2 ** 62, (1,), generator=fork)))
        zero_out = getattr(bb, "init_out", "scaled") == "zero"
        with torch.no_grad():
            for m in (mem.w_beta, mem.w_k, mem.w_q, mem.w_v, mem.w_o):
                std = 0.02 if bb.init_scheme == "flat_0.02" else m.in_features ** -0.5
                if m is mem.w_o:
                    std *= self.res_scale
                m.weight.copy_(torch.randn(m.weight.shape, generator=g) * std)
                if zero_out and m is mem.w_o:
                    m.weight.zero_()
                if m.bias is not None:
                    m.bias.zero_()
            mem.gamma.fill_(1.0)

    def close_memory_(self) -> "LoopedCleanMem":
        """gamma = 0 exactly (and frozen): the memory adds 0 * W_o o = 0."""
        with torch.no_grad():
            self.memory.gamma.zero_()
        self.memory.gamma.requires_grad_(False)
        return self

    def _loop_begin(self, batch: int, x: torch.Tensor):
        return {"write_rms": [], "read_rms": []}

    def _loop_visit(self, c: torch.Tensor, st):
        c2, o = self.memory(c)
        st["write_rms"].append(float((c2 - c).detach().float().pow(2).mean().sqrt()))
        st["read_rms"].append(float(o.detach().float().pow(2).mean().sqrt()))
        return c2, st

    def _loop_report(self, st) -> dict:
        return {"mem_write_rms": st["write_rms"], "mem_read_rms": st["read_rms"],
                "mem_gamma": float(self.memory.gamma.detach().float())}


def fwd_kwargs(arm: str, world, ids: torch.Tensor, cfg, args, interv=None,
               n_loops: Optional[int] = None) -> dict:
    """The ONE place that decides what an arm's forward receives beyond the
    token ids. Everything here is parsed from `ids`; on the toy task CARMA's
    engine inputs are only delivered from world.causal_from (the DO value
    token) onward, the first position at which they are fully in the prefix."""
    kw = {}
    if arm in LOOPED_ARMS:
        kw["n_steps"] = n_loops or args.r
    if arm in CARMA_ARMS and isinstance(world, SCMWorld):
        kw["a_given"] = world.graph_tokens(ids, n_out=cfg.causal.n_vars)
        kw["causal_from"] = world.causal_from
        if interv is not None:
            node_t, value_t = world.intervention_tokens(ids)
            kw["do_mask"], kw["do_values"] = interv(node_t, value_t, cfg.causal.d_var)
    return kw


def strip_loop(model: CarmaModel) -> CarmaModel:
    """looped_stripped arm: workspace off (identity), MoE already off via config,
    PonderNet off via the training loop (no per-depth loss, halt_kl weight 0).
    The loop-index embedding is KEPT, per the brief."""
    model.workspace = _IdentityWorkspace(model.cfg.workspace.n_slots, model.cfg.backbone.d_model)
    return model


def match_params_by_ffn(cfg: CarmaConfig, target_params: int) -> Tuple[CarmaConfig, dict]:
    """Widen the feed-forward hidden size of a no-engine config until its
    parameter count reaches `target_params` (the engine arm's). Binary search
    on ffn_mult over meta-device instantiations; never allocates real weights."""
    import copy as _copy
    lo, hi = cfg.backbone.ffn_mult, cfg.backbone.ffn_mult * 4
    best_cfg, best_p = cfg, count_parameters(cfg)["TOTAL_unique"]
    if best_p >= target_params:
        return cfg, {"ffn_mult": cfg.backbone.ffn_mult, "params": best_p, "padded": False}
    for _ in range(24):
        mid = (lo + hi) / 2
        c = _copy.deepcopy(cfg)
        c.backbone.ffn_mult = mid
        c.backbone = BackboneConfig(**{**asdict(c.backbone), "d_head": None})
        pm = count_parameters(c)["TOTAL_unique"]
        if pm >= target_params:
            hi, best_cfg, best_p = mid, c, pm
        else:
            lo = mid
    return best_cfg, {"ffn_mult": round(best_cfg.backbone.ffn_mult, 4), "params": best_p,
                      "padded": True, "target": target_params}


@torch.no_grad()
def measure_flops_per_example(model: nn.Module, example_ids: torch.Tensor, **fwd) -> float:
    """Forward FLOPs for ONE example, measured with torch's FlopCounterMode.

    Measured rather than analytic so that every arm -- dense, dense+workspace,
    untied loop, stripped loop, CoT with its longer sequence -- is counted by
    the same instrument. Counts matmul-class ops; normalisation and softmax
    are omitted by the counter and are a small constant across arms.
    """
    from torch.utils.flop_counter import FlopCounterMode
    was_training = model.training
    model.eval()
    # the per-module tracker registers autograd hooks and asserts under
    # no_grad; the total is all that is needed here
    fc = FlopCounterMode(display=False, depth=None, mods=None)
    fc._module_tracker = None
    try:
        from torch.utils.module_tracker import ModuleTracker
        class _NoTracker:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            parents = {"Global"}
        fc.mod_tracker = _NoTracker()
    except Exception:
        pass
    with fc:
        model(example_ids[:1], **fwd)
    if was_training:
        model.train()
    return float(fc.get_total_flops())


def size_dense_to_match(cfg: CarmaConfig, target: str, seq_len: int,
                        n_steps: int) -> Tuple[int, dict]:
    """Smallest layer count whose parameter (or FLOP) budget >= the CARMA arm."""
    carma_params = count_parameters(cfg)["TOTAL_unique"]
    carma_flops = count_flops(cfg, seq_len=seq_len, n_steps=n_steps)["TOTAL"]
    best, report = 1, {}
    for L in range(1, 257):
        with torch.device("meta"):
            d = DenseBaseline(cfg.backbone, L)
        p = sum(x.numel() for x in {id(x): x for x in d.parameters()}.values())
        f = _dense_flops(cfg.backbone, L, seq_len)
        report = {"dense_layers": L, "dense_params": p, "dense_gflops": f / 1e9,
                  "carma_params": carma_params, "carma_gflops": carma_flops / 1e9}
        if (target == "params" and p >= carma_params) or \
           (target == "flops" and f >= carma_flops):
            best = L
            break
        best = L
    report["dense_layers"] = best
    report["match_target"] = target
    return best, report


def _dense_flops(bb: BackboneConfig, n_layers: int, T: int) -> float:
    from carma.budget import _block_flops
    f = sum(_block_flops(bb, T, bb.use_moe and (i % bb.moe_every == bb.moe_every - 1))
            for i in range(n_layers))
    return f + 2 * T * bb.d_model * bb.vocab_size


# ===========================================================================
# configuration per task / arm
# ===========================================================================
def is_legacy(args) -> bool:
    """True for argument sets saved by a pre-v8 harness (no harness_version).
    Legacy configs rebuild the NON-causal workspace and pooled halting so the
    audit can load their weights; nothing else may build them. v8 and v9 share
    the causal architecture (v9 changed the toy TASK, not the models)."""
    return getattr(args, "harness_version", "v7") not in CAUSAL_HARNESS_VERSIONS


def check_identifiability_flags(args, arms=()) -> None:
    """Refuse, before anything is built, the toy configurations whose targets
    are not a function of the model input. --allow-unidentifiable overrides."""
    if getattr(args, "task", "toy") != "toy" or getattr(args, "allow_unidentifiable", False):
        return
    if getattr(args, "edge_weights", "shown") == "hidden":
        raise SystemExit(
            "[identifiability] --edge-weights hidden: the SCM's edge weights are sampled but never "
            "written into the tokens, so on every hop>=1 stratum the answer is not a function of the "
            "input (Bayes ceiling ~0.4 at K=5; methods_leak_note.md, second artefact). The mode exists "
            "only so v8 checkpoints load. Refusing to train. Use --edge-weights shown (default) or unit; "
            "pass --allow-unidentifiable to run it anyway (e.g. to continue a v8 run), or --audit CKPT "
            "to score an old checkpoint.")
    if "dense_cot" in arms and getattr(args, "hide_order", False):
        raise SystemExit(
            "[identifiability] dense_cot with --hide-order: the oracle chain lists the affected "
            "variables in TRUE topological order, which the relabelled tokens do not determine, so the "
            "chain targets (not the answer) are unidentifiable. Refusing to train; drop --hide-order "
            "for the CoT arm or pass --allow-unidentifiable.")


def build_config(args, world, max_seq_len: Optional[int] = None) -> CarmaConfig:
    cfg = PRESETS[args.preset]()
    bb = cfg.backbone
    legacy = is_legacy(args)
    bb.init_out = getattr(args, "out_init", "scaled")
    bb.moe_exact_compute = getattr(args, "moe_compute", "sparse") == "exact"
    cfg.workspace.causal = not legacy
    cfg.reasoning.halt_per_position = not legacy
    if getattr(args, "n_slots", None):
        cfg.workspace.n_slots = int(args.n_slots)
    cfg.workspace.causal_mlp = getattr(args, "ws_mlp", "slot")
    bb.attn_impl = args.attn
    bb.d_model = args.d_model or bb.d_model
    if args.n_core:
        bb.n_core_layers = args.n_core
    cfg.reasoning.r_max = args.r
    cfg.reasoning.r_min = 1
    cfg.reasoning.loop_index_embedding_kind = args.loop_embed
    cfg.memory.enabled = args.memory

    if args.task == "toy":
        bb.vocab_size = world.vocab_size             # sized for the LARGEST eval world
        bb.max_seq_len = max(max_seq_len or world.seq_len, 64)
        cfg.causal.n_vars = world.NV                 # engine slots cover the largest world
    elif args.task in PROCEDURAL:
        bb.vocab_size = world.vocab_size          # `world` is the procedural task
        bb.max_seq_len = max(world.seq_len, 64)
    else:
        bb.vocab_size = args.vocab
        bb.max_seq_len = max(args.block, 64)

    bb.n_heads = min(bb.n_heads, max(1, bb.d_model // 32))
    while bb.n_heads % bb.n_kv_heads:
        bb.n_kv_heads -= 1
    bb.d_head = bb.d_model // bb.n_heads
    cfg.backbone = BackboneConfig(**{**asdict(bb), "d_head": None})
    cfg.name = f"carma-{args.preset}-{args.task}"
    return cfg


def effective_depth(cfg: CarmaConfig, r: int) -> int:
    """Residual blocks the stream traverses in one forward pass of the looped
    model: prelude + R * core + coda (the loop body is tied but still RUN R
    times). This is the depth a dense arm has to match."""
    bb = cfg.backbone
    return bb.n_prelude_layers + r * bb.n_core_layers + bb.n_coda_layers


def residual_n_res(arm: str, cfg: CarmaConfig, args, dense_layers: Optional[int] = None) -> Optional[int]:
    """n_res behind the 1/sqrt(2 n_res) output-projection init, per --residual-init.

    param_depth      every arm counts its own parameter depth (all earlier
                     runs): looped 1/sqrt(2*8), dense_flops 1/sqrt(2*24).
    effective_depth  every arm counts the blocks it actually runs: the tied
                     loop at prelude + R*core + coda; dense and untied arms
                     are unchanged because for them the two coincide.
    match            ONE number for every arm -- the looped arm's effective
                     depth -- so the init scale is identical across the whole
                     control matrix and cannot be the cause of a gap.
    Returns None where the model's own default applies.
    """
    mode = args.residual_init
    if mode == "param_depth":
        if arm in CLEAN_LOOP_ARMS:                # LoopedClean has no built-in default
            bb = cfg.backbone
            return bb.n_prelude_layers + bb.n_core_layers + bb.n_coda_layers
        return None
    eff = effective_depth(cfg, args.r)
    if mode == "match":
        return eff
    # effective_depth
    if arm in DENSE_MATCH:
        return None                               # effective == parameter depth
    if arm == "looped_stripped":
        return None                               # runs its core once
    # grounded / ablated: the tied core runs R times. looped_untied: R distinct
    # cores, but CarmaModel.__init__ counts ONE before the copies are made, so
    # it too needs the explicit prelude + R*core + coda
    return eff


def build_model(arm: str, cfg: CarmaConfig, args, device,
                legacy: Optional[bool] = None) -> Tuple[nn.Module, dict]:
    """One place that knows what every arm IS. Returns (model, meta); meta is
    stamped into the CSV so the arm's definition travels with its numbers.

    `legacy` (default: inferred from args) rebuilds a pre-v8 architecture --
    non-causal workspace, pooled halting -- for the checkpoint audit only."""
    import copy
    legacy = is_legacy(args) if legacy is None else legacy
    meta = {"arm": arm, "harness": "legacy" if legacy else HARNESS_VERSION}
    if arm in DENSE_MATCH:
        L_auto, rep = size_dense_to_match(cfg, DENSE_MATCH[arm], cfg.backbone.max_seq_len, args.r)
        # --dense-layers pins the depth (0 = auto); getattr so pre-v8 args load
        L = int(getattr(args, "dense_layers", 0) or 0) or L_auto
        rep["dense_layers"], rep["dense_layers_auto"] = L, L_auto
        ws_cfg = None
        if arm in BOTTLENECK_ARMS:
            ws_cfg = copy.deepcopy(cfg.workspace)
            ws_cfg.write_mode = BOTTLENECK_ARMS[arm] if not legacy else "competition"
        n_reg = 0
        if arm == "dense_registers":
            n_reg = int(getattr(args, "n_registers", None) or cfg.workspace.n_slots)
        bb_d = BackboneConfig(**{**asdict(cfg.backbone), "d_head": None,
                                 "init_n_res": residual_n_res(arm, cfg, args, L)})
        model = DenseBaseline(bb_d, L, workspace_cfg=ws_cfg,
                              workspace_every=cfg.backbone.n_core_layers, n_registers=n_reg,
                              allow_noncausal_legacy=legacy)
        model.cfg_loss = cfg.loss
        meta.update(rep)
        if ws_cfg is not None:
            meta["workspace_every"] = cfg.backbone.n_core_layers
            meta["n_slots"] = ws_cfg.n_slots
            meta["write_mode"] = ws_cfg.write_mode
            meta["workspace_causal"] = bool(ws_cfg.causal)
        if n_reg:
            meta["n_registers"] = n_reg
    elif arm in CLEAN_LOOP_ARMS:
        bb_c = BackboneConfig(**{**asdict(cfg.backbone), "d_head": None, "use_moe": False,
                                 "init_n_res": residual_n_res(arm, cfg, args)})
        with_ws = arm == "looped_clean_ws"
        if with_ws:
            if legacy:
                raise ValueError("looped_clean_ws (v9.1) has no pre-v8 form: it is only built with the "
                                 "causal workspace")
            ws_cfg = copy.deepcopy(cfg.workspace)             # dense_workspace's module and settings
            ws_cfg.n_slots = arm_n_slots(arm, args)
            ws_cfg.write_mode = "competition"
            model = LoopedCleanWS(bb_c, args.r, args.loop_embed, ws_cfg)
        elif arm in MEMORY_ARMS:
            if legacy:
                raise ValueError(f"{arm} (v9.3) has no pre-v8 form")
            model = LoopedCleanMem(bb_c, args.r, args.loop_embed, normalise=MEMORY_ARMS[arm])
        else:
            model = LoopedClean(bb_c, args.r, args.loop_embed)
        meta.update({"weight_tied": True, "workspace": with_ws, "moe": False, "pondernet": False,
                     "aux_losses": False, "bptt": "full", "loop_branch_scale": "1/R",
                     "sandwich_norm": True})
        if with_ws:
            meta["n_slots"] = ws_cfg.n_slots
            meta["write_mode"] = ws_cfg.write_mode
            meta["workspace_causal"] = bool(ws_cfg.causal)
            meta["ws_mlp"] = ws_cfg.causal_mlp
            meta["workspace_visits"] = "once per loop pass, on the core output, inside the 1/R sandwich-normed branch"
            meta["workspace_params"] = sum(p.numel() for p in model.workspace.parameters())
        if arm in MEMORY_ARMS:
            meta.update({"memory": "key_addressed", "memory_read": "mean" if MEMORY_ARMS[arm] else "sum",
                         "mem_d_k": MEM_DK, "mem_d_v": MEM_DV, "mem_eps": MEM_EPS,
                         "memory_visits": "once per loop pass, on the core output, inside the 1/R sandwich-normed "
                                          "branch; recomputed each pass (no carry)",
                         "memory_params": sum(p.numel() for p in model.memory.parameters())})
    else:
        c = copy.deepcopy(cfg)
        c.causal.enabled = (arm == "grounded")
        c.backbone = BackboneConfig(**{**asdict(c.backbone), "d_head": None,
                                       "init_n_res": residual_n_res(arm, cfg, args)})
        if arm == "looped_stripped":
            c.backbone.use_moe = False
            c.loss.halt_kl = 0.0                     # PonderNet off (per-depth loss off in run_one)
            c.backbone = BackboneConfig(**{**asdict(c.backbone), "d_head": None})
        if arm == "ablated" and args.match_params:
            target = count_parameters(copy.deepcopy(cfg))["TOTAL_unique"]   # the engine arm
            c, pad = match_params_by_ffn(c, target)
            meta["match_params"] = pad
        model = (LoopedUntied(c, allow_noncausal_legacy=legacy) if arm == "looped_untied"
                 else CarmaModel(c, allow_noncausal_legacy=legacy))
        if arm == "looped_stripped":
            model = strip_loop(model)
        else:
            meta["n_slots"] = c.workspace.n_slots
            meta["workspace_causal"] = bool(c.workspace.causal)
        meta["causal_enabled"] = c.causal.enabled
        meta["weight_tied"] = arm != "looped_untied"
        meta["workspace"] = arm != "looped_stripped"
        meta["moe"] = c.backbone.use_moe
        meta["pondernet"] = arm != "looped_stripped" and args.pondernet
    if getattr(args, "pos_enc", "rope") == "nope":
        model.rope = _NoRope(model.rope.d_head, model.rope.cos.shape[2])
    meta["pos_enc"] = getattr(args, "pos_enc", "rope")
    meta["out_init"] = getattr(args, "out_init", "scaled")
    model = model.to(device)
    meta["residual_init"] = args.residual_init
    meta["init_n_res"] = getattr(model, "init_n_res", "")
    meta["res_scale"] = getattr(model, "res_scale", "")
    meta["loop_embed"] = args.loop_embed if arm in LOOPED_ARMS else ""
    meta["params"] = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())
    meta["trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, meta


# ===========================================================================
# CSV logging
# ===========================================================================
CSV_FIELDS = [
    "wall_s", "step", "task", "arm", "seed", "tokens_seen", "lr", "grad_norm",
    # eval_lm / eval_ppl are the ONLY columns comparable across arms; see the
    # note at the logging site before comparing anything else between them.
    "eval_lm", "eval_ppl",
    "loss_total", "loss_lm", "loss_halt_kl", "loss_acyclicity", "loss_adj_l1",
    "loss_effect_distill", "loss_effect_supervised", "loss_intervention_consistency",
    "loss_structure_proposal", "loss_world_model", "loss_world_model_tokens",
    "loss_variance_covariance", "loss_verifier_contrastive", "loss_calibration",
    "loss_metacog_nll", "loss_route", "loss_route_entropy", "loss_router_z",
    "expected_depth", "moe_max_over_mean_load", "moe_dead_experts",
    "toy_answer_acc", "toy_acc_nondesc", "toy_acc_self", "toy_acc_hop1",
    "toy_acc_hop2", "toy_acc_hop3plus",
    "depth_nondesc", "depth_self", "depth_hop1", "depth_hop2", "depth_hop3plus",
    "task_token_acc", "task_exact_acc",
    "task_tok_carry0", "task_tok_carry1", "task_tok_carry2", "task_tok_carry3plus",
    "task_exact_carry0", "task_exact_carry1", "task_exact_carry2", "task_exact_carry3plus",
    "depth_carry0", "depth_carry1", "depth_carry2", "depth_carry3plus",
    "task_tok_len1-3", "task_tok_len4-6", "task_tok_len7-10", "task_tok_len11plus",
    "task_exact_len1-3", "task_exact_len4-6", "task_exact_len7-10", "task_exact_len11plus",
    "depth_len1-3", "depth_len4-6", "depth_len7-10", "depth_len11plus",
    "task_tok_blanks_q1", "task_tok_blanks_q2", "task_tok_blanks_q3", "task_tok_blanks_q4",
    "task_exact_blanks_q1", "task_exact_blanks_q2", "task_exact_blanks_q3", "task_exact_blanks_q4",
    "depth_blanks_q1", "depth_blanks_q2", "depth_blanks_q3", "depth_blanks_q4",
    "align_mean_corr", "align_chance_corr", "align_gap", "align_identity_frac",
    "align_n_samples", "causal_supervision", "dense_match", "dense_layers",
    "params", "flops_per_example", "tokens_per_example", "edge_order", "hide_order",
    "train_rebalance", "train_mix", "residual_init", "init_n_res", "res_scale", "loop_embed",
    "eval_acc_N12", "eval_acc_N16", "eval_acc_N20", "eval_acc_N24", "eval_acc_N32",
    "tokens_per_s", "peak_mem_mb",
    # v8
    "examples_seen", "lr_peak", "train_strata", "toy_supervision", "out_init", "pos_enc",
    "n_slots", "workspace_causal", "monitor_acc", "loop_state_rms", "loop_update_rms",
    "loop_cos_final", "harness",
    # v9
    "edge_weights",
]


def _csv_path_for(path: pathlib.Path, fields: List[str]) -> pathlib.Path:
    """`path`, unless a file is already there with a DIFFERENT header (written
    by an earlier harness). Appending rows with other columns would corrupt it,
    so this harness then writes beside it as <stem>_<HARNESS_VERSION>.csv and
    leaves the old file untouched."""
    if path.exists() and path.stat().st_size > 0:
        with open(path, newline="", encoding="utf-8") as fh:
            head = next(csv.reader(fh), [])
        if head != list(fields):
            return path.with_name(f"{path.stem}_{HARNESS_VERSION}{path.suffix}")
    return path


class CsvLogger:
    def __init__(self, path: pathlib.Path, resumed: bool):
        path = _csv_path_for(path, CSV_FIELDS)
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists() or path.stat().st_size == 0
        self.fh = open(path, "a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if new:
            self.writer.writeheader()
        elif resumed:
            self.fh.write("")   # keep appending after the preemption gap
        self.fh.flush()

    def log(self, row: dict) -> None:
        self.writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})
        self.fh.flush()
        os.fsync(self.fh.fileno())

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.fh.close()


# ===========================================================================
# checkpointing
# ===========================================================================
class Checkpointer:
    """Atomic, Spot-safe checkpoints: temp file + os.replace, never a partial file."""

    def __init__(self, dirpath: pathlib.Path, tag: str, every_minutes: float, keep: int = 2):
        self.dir = dirpath
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tag = tag
        self.every = every_minutes * 60.0
        self.keep = keep
        self.last = time.time()
        self.preempted = False
        signal.signal(signal.SIGTERM, self._on_signal)
        signal.signal(signal.SIGINT, self._on_signal)

    def _on_signal(self, signum, frame):
        print(f"\n[ckpt] signal {signum} received -- checkpointing then exiting", flush=True)
        self.preempted = True

    def due(self) -> bool:
        return self.preempted or (time.time() - self.last) >= self.every

    def path(self, step: Optional[int] = None) -> pathlib.Path:
        return self.dir / (f"{self.tag}_latest.pt" if step is None
                           else f"{self.tag}_step{step:08d}.pt")

    def save(self, payload: dict, step: int) -> pathlib.Path:
        final = self.path()
        tmp = final.with_suffix(".pt.tmp")
        # fsync the WRITE handle: a read handle cannot be fsynced on Windows,
        # and the point is to get the bytes on the platter before the rename.
        with open(tmp, "wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, final)                      # atomic on POSIX and NTFS
        self.last = time.time()
        return final

    def load_latest(self, device) -> Optional[dict]:
        p = self.path()
        if not p.exists():
            return None
        return torch.load(p, map_location=device, weights_only=False)


# ===========================================================================
# training
# ===========================================================================
def cosine_lr(step: int, warmup: int, total: int, peak: float, floor_frac: float = 0.1):
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    if step >= total:
        return peak * floor_frac
    t = (step - warmup) / max(1, total - warmup)
    return peak * (floor_frac + (1 - floor_frac) * 0.5 * (1 + math.cos(math.pi * t)))


# ---------------------------------------------------------------------------
# v8: leak-proof toy supervision
# ---------------------------------------------------------------------------
def toy_supervision(world: SCMWorld, batch: dict, mode: str, device):
    """Model input and supervised (position, target) pairs for one toy batch.

    The input is truncated at the ANS cue (world.model_input): the answer
    token is never in it. Logit at position p predicts token p+1.

      answer  non-CoT: the ANS cue only -> the answer value. Every arm, the
              same single target: no LM loss over the prefix, so no arm can
              profit from pooling within the prefix either.
              CoT: the chain tokens (VAR/VAL pairs and the ANS marker that
              ends the chain) plus the answer at the cue.
      lm      diagnostic: next-token CE over EVERY prefix position plus the
              answer (the <= v7 objective, now without the answer in the input).
    Returns (input, pos (B,n), target (B,n), mask (B,n) bool)."""
    ids = batch["input_ids"].to(device)
    cue = batch["ans_cue"].to(device)
    x = world.model_input(ids, cue)
    B, L = x.shape
    ar = torch.arange(L, device=device)
    if mode == "answer" and not world.cot:
        pos = cue[:, None]
    elif mode == "answer":
        pos = torch.arange(world.off_chain, L, device=device)[None].expand(B, -1)
    else:
        pos = ar[None].expand(B, -1)
    msk = pos <= cue[:, None]
    tgt = torch.gather(ids, 1, (pos + 1).clamp(max=ids.shape[1] - 1))
    return x, pos.contiguous(), tgt, msk


def supervised_ce(out: dict, pos: torch.Tensor, tgt: torch.Tensor, msk: torch.Tensor):
    """Masked CE at the supervised positions -> (scalar, per-example). With
    PonderNet step logits (gathered at `pos`), each position's per-depth loss
    is weighted by THAT position's halting distribution."""
    m = msk.float()
    if "step_logits" in out and out.get("p_halt") is not None and out["p_halt"].dim() == 3:
        per = torch.stack([F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1),
                                           reduction="none").view(tgt.shape)
                           for lg in out["step_logits"]], dim=-1)             # (B, n, R)
        Rx = per.shape[-1]
        pp = torch.gather(out["p_halt"], 1, pos[..., None].expand(-1, -1, Rx))
        ce = (pp * per).sum(-1)
    else:
        lg = out["logits"]
        g = torch.gather(lg, 1, pos[..., None].expand(-1, -1, lg.shape[-1]))
        ce = F.cross_entropy(g.reshape(-1, g.shape[-1]), tgt.reshape(-1), reduction="none").view(tgt.shape)
    per_ex = (ce * m).sum(1) / m.sum(1).clamp(min=1.0)
    return (ce * m).sum() / m.sum().clamp(min=1.0), per_ex


# ---------------------------------------------------------------------------
# v8: runtime causality guard (every arm, every task, before any training)
# ---------------------------------------------------------------------------
@torch.no_grad()
def causality_probe(model: nn.Module, arm: str, world, task: str, cfg, args,
                    interv=None, n: int = 2, seed: int = 0, on: str = "cpu",
                    positions: Optional[List[int]] = None, randomize: bool = True) -> dict:
    """Perturb every token after position p and measure max |delta logit| at
    positions <= p (and, for per-position halting, max |delta p_halt|), in
    fp32 with the model in eval mode. A causal model gives EXACTLY 0.0.

    The toy probe feeds the FULL sequence including the answer (and the gold
    chain for CoT) -- the harshest input -- and the parsed side inputs of the
    perturbed sequence, exactly as the arm would receive them.

    randomize=True (the pre-training guard and the test suite): the probe runs
    on a COPY whose every parameter is perturbed by Gaussian noise. Under
    --out-init zero every residual branch -- including the workspace broadcast
    -- outputs exactly 0 at init, so a leak through it would be invisible to
    an init-time probe. Causality is a property of the architecture, not of
    the weights, so a random-weight probe is valid and strictly harsher.
    The audit of trained checkpoints passes randomize=False."""
    import copy as _copy
    dev = torch.device(on)
    m = _copy.deepcopy(model._orig_mod if hasattr(model, "_orig_mod") else model).to(dev).float().eval()
    iv = _copy.deepcopy(interv).to(dev).float().eval() if interv is not None else None
    # sparse MoE's expert GEMMs take a routing-dependent row set, so float
    # rounding (not information) can depend on other tokens; the structural
    # probe runs the bitwise-exact expert computation (see BackboneConfig)
    moe = [mm for mm in m.modules() if hasattr(mm, "exact_compute")]
    moe_trains_exact = bool(moe) and all(mm.exact_compute for mm in moe)
    for mm in moe:
        mm.exact_compute = True
    if randomize:
        g = torch.Generator(device="cpu").manual_seed(seed + 7)
        for mod in ([m] + ([iv] if iv is not None else [])):
            for p in mod.parameters():
                sc = float(p.detach().float().std()) if p.numel() > 1 else 0.0
                noise = torch.randn(p.shape, generator=g, dtype=torch.float32) * max(sc, 0.02)
                p.data.add_(noise.to(dev, p.dtype))
    rng = np.random.default_rng(seed)
    V = cfg.backbone.vocab_size
    if task == "toy" or task in PROCEDURAL:
        ids = world.sample(rng, n)["input_ids"].to(dev)
    else:
        ids = torch.from_numpy(rng.integers(0, V, size=(n, min(args.block, 64)))).to(dev)
    T = ids.shape[1]
    worst_l, worst_h = 0.0, 0.0
    ctx = (torch.autocast(device_type=dev.type, enabled=False) if dev.type == "cuda"
           else contextlib.nullcontext())
    tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        with ctx:
            for p in (positions if positions is not None else sorted({0, T // 4, T // 2, (3 * T) // 4, T - 2})):
                alt = ids.clone()
                alt[:, p + 1:] = torch.from_numpy(rng.integers(0, V, size=(n, T - p - 1))).to(dev)
                o0 = m(ids, **fwd_kwargs(arm, world, ids, cfg, args, iv))
                o1 = m(alt, **fwd_kwargs(arm, world, alt, cfg, args, iv))
                worst_l = max(worst_l, float((o0["logits"][:, :p + 1] - o1["logits"][:, :p + 1]).abs().max()))
                ph0, ph1 = o0.get("p_halt"), o1.get("p_halt")
                if ph0 is not None and ph0.dim() == 3:
                    worst_h = max(worst_h, float((ph0[:, :p + 1] - ph1[:, :p + 1]).abs().max()))
        # the same probe through the SPARSE expert path actually used in training
        worst_sparse = 0.0
        if moe and not moe_trains_exact:
            for mm in moe:
                mm.exact_compute = False
            with ctx:
                for p in sorted({0, T // 2, T - 2}):
                    alt = ids.clone()
                    alt[:, p + 1:] = torch.from_numpy(rng.integers(0, V, size=(n, T - p - 1))).to(dev)
                    o0 = m(ids, **fwd_kwargs(arm, world, ids, cfg, args, iv))
                    o1 = m(alt, **fwd_kwargs(arm, world, alt, cfg, args, iv))
                    worst_sparse = max(worst_sparse, float((o0["logits"][:, :p + 1]
                                                            - o1["logits"][:, :p + 1]).abs().max()))
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    del m
    return {"max_dlogit": worst_l, "max_dhalt": worst_h, "causal": worst_l == 0.0 and worst_h == 0.0,
            "seq_len": T, "has_moe": bool(moe), "max_dlogit_sparse_moe": worst_sparse}


# ---------------------------------------------------------------------------
# v8: fixed procedural eval / monitor sets
# ---------------------------------------------------------------------------
class ProceduralEvalSet:
    """A FIXED set for a procedural task with >= n_per examples per stratum
    (or only the strata in `only`), drawn under its own seed. Scored teacher-
    forced on the answer positions: token accuracy and exact match (every
    answer token right), which for a causal model is the free-running result
    of a model that is never wrong before the token it is scored on."""

    def __init__(self, task, n_per: int, seed: int, batch: int = 256, max_draws: int = 200,
                 only: Optional[List[str]] = None):
        self.task = task
        self.names = list(task.stratum_names())
        target = np.array([n_per if (only is None or nm in only) else 0 for nm in self.names])
        rng = np.random.default_rng(seed)
        keep = {k: [] for k in ("input_ids", "answer_mask", "stratum")}
        counts = np.zeros(len(self.names), dtype=np.int64)
        for _ in range(max_draws):
            b = task.sample(rng, batch)
            st = b["stratum"].numpy()
            sel = (counts < target)[st]
            if sel.any():
                for k in keep:
                    keep[k].append(b[k][torch.from_numpy(sel)])
                counts += np.bincount(st[sel], minlength=len(self.names))
            if (counts >= target).all():
                break
        if not keep["stratum"]:
            raise RuntimeError(f"ProceduralEvalSet: the task produced no examples of {only or self.names}")
        self.data = {k: torch.cat(v, 0) for k, v in keep.items()}
        self.n = int(self.data["stratum"].shape[0])
        self.counts = {nm: int((self.data["stratum"] == i).sum()) for i, nm in enumerate(self.names)}
        # v9: exact-match of the task's prompt-only oracle on this very set
        o_hit = procedural_oracle_exact(task, self.data).float()
        self.oracle_ceiling = {nm: float(o_hit[self.data["stratum"] == i].mean()) if self.counts[nm]
                               else float("nan") for i, nm in enumerate(self.names)}
        self.oracle_ceiling_all = float(o_hit.mean())

    @torch.no_grad()
    def score(self, model, arm, cfg, args, device, n_loops=None, batch: int = 256):
        exact, tok_hit, tok_n = [], [], []
        for i in range(0, self.n, batch):
            ids = self.data["input_ids"][i:i + batch].to(device)
            msk = self.data["answer_mask"][i:i + batch].to(device)[:, 1:]
            out = model(ids, **fwd_kwargs(arm, self.task, ids, cfg, args, None, n_loops))
            hit = (out["logits"][:, :-1].argmax(-1) == ids[:, 1:]) & msk
            exact.append((hit.sum(1) == msk.sum(1)).cpu())
            tok_hit.append(hit.sum(1).cpu()); tok_n.append(msk.sum(1).cpu())
        return torch.cat(exact), torch.cat(tok_hit), torch.cat(tok_n)


def _flat(hist: List[float], patience: int, delta: float) -> bool:
    """Flat = the best of the last `patience` monitor values improves on the
    value before them by less than `delta` (absolute)."""
    if patience <= 0 or len(hist) < patience + 1:
        return False
    return max(hist[-patience:]) - hist[-patience - 1] < delta


def run_tag(task: str, arm: str, seed: int, args) -> str:
    """Checkpoint/log tag. Sweep and diagnostic settings are part of the tag so
    two variants can never share (and silently resume) a checkpoint."""
    tag = f"{task}_{arm}_seed{seed}"
    if getattr(args, "_lr_in_tag", False):
        tag += f"_lr{args.lr:g}"
    if arm_n_slots(arm, args):                    # v9.1: looped_clean_ws always carries its slot count
        tag += f"_S{arm_n_slots(arm, args)}"
    if getattr(args, "n_registers", None) and arm == "dense_registers":
        tag += f"_reg{args.n_registers}"
    if getattr(args, "pos_enc", "rope") != "rope":
        tag += f"_{args.pos_enc}"
    if task == "toy" and getattr(args, "toy_supervision", "answer") != "answer":
        tag += f"_sup-{args.toy_supervision}"
    if task == "toy" and getattr(args, "train_strata", ""):
        tag += "_only-" + args.train_strata.replace(",", "+")
    if getattr(args, "dense_layers", 0) and arm in DENSE_MATCH:
        tag += f"_L{args.dense_layers}"
    if getattr(args, "ws_mlp", "slot") != "slot":
        tag += f"_wsmlp-{args.ws_mlp}"
    # v9: the edge-weight mode defines the TASK. `shown` (the default) is
    # untagged; args saved before the flag existed had hidden weights.
    if task == "toy" and getattr(args, "edge_weights", "hidden") != "shown":
        tag += f"_w-{getattr(args, 'edge_weights', 'hidden')}"
    return tag


def run_one(args, arm: str, seed: int, device: torch.device) -> dict:
    task = args.task
    check_identifiability_flags(args, (arm,))
    eval_worlds, eval_sets, proc_eval, monitor = {}, {}, None, None
    if task == "toy":
        # one vocabulary sized for the LARGEST world, shared by train and eval
        eval_sizes = sorted({args.toy_vars, *args.eval_vars})
        vocab_vars = max(eval_sizes)
        fmt = dict(edge_order=args.edge_order, hide_order=args.hide_order,
                   cot=(arm == "dense_cot"), vocab_vars=vocab_vars,
                   cot_layout=getattr(args, "cot_layout", "compact"),
                   edge_weights=args.edge_weights)
        world = SCMWorld(args.toy_vars, args.toy_values, args.toy_max_edges, **fmt)
        for n in eval_sizes:
            # edge budget scales with the world so density stays comparable
            e_n = int(round(args.toy_max_edges * (n / args.toy_vars)))
            eval_worlds[n] = SCMWorld(n, args.toy_values, e_n, **fmt)
        max_seq = max(w.seq_len for w in eval_worlds.values())
    elif task in PROCEDURAL:
        world = build_task(task, args)            # same slot: fresh every batch
        max_seq = None
    else:
        world, max_seq = None, None
    cfg = build_config(args, world, max_seq_len=max_seq)

    seed_everything(seed, args.deterministic)
    model, meta = build_model(arm, cfg, args, device)
    is_carma = arm in CARMA_ARMS
    use_pondernet = is_carma and args.pondernet and arm != "looped_stripped"
    train_strata = [SCMWorld.stratum_names().index(s) for s in args.train_strata.split(",") if s] \
        if (task == "toy" and args.train_strata) else []

    interv = None
    if arm == "grounded" and task == "toy":
        interv = InterventionEncoder(cfg.causal.n_vars, args.toy_values,
                                     cfg.causal.d_var).to(device)

    # ---- the causality guard: a hard error, never a warning ---------------
    probe = causality_probe(model, arm, world, task, cfg, args, interv, on=args.causality_guard)
    meta["causal_probe_dlogit"] = probe["max_dlogit"]
    meta["causal_probe_dlogit_sparse_moe"] = probe["max_dlogit_sparse_moe"] if probe["has_moe"] else ""
    print(f"  [causal] {arm}: max |d logit| at positions <= p after perturbing tokens > p = "
          f"{probe['max_dlogit']:.3e}" + (f", |d p_halt| {probe['max_dhalt']:.3e}" if probe["max_dhalt"] else "")
          + ("  OK" if probe["causal"] else "  NON-CAUSAL")
          + (f"  | sparse-MoE kernel rounding {probe['max_dlogit_sparse_moe']:.1e} (bound {args.moe_rounding_bound:g})"
             if probe["has_moe"] and args.moe_compute == "sparse" else ""), flush=True)
    if probe["causal"] and probe["has_moe"] and args.moe_compute == "sparse" \
            and probe["max_dlogit_sparse_moe"] > args.moe_rounding_bound:
        raise SystemExit(f"[causal] {arm}: sparse-MoE path moves earlier logits by "
                         f"{probe['max_dlogit_sparse_moe']:.3e} > {args.moe_rounding_bound:g}; that is not "
                         f"kernel rounding. Refusing to train (try --moe-compute exact to localise it).")
    if not probe["causal"]:
        raise SystemExit(f"[causal] {arm} on --task {task} is NOT causal (max |d logit| "
                         f"{probe['max_dlogit']:.3e}, |d p_halt| {probe['max_dhalt']:.3e}): positions "
                         f"read later tokens. Refusing to train. "
                         + ("Procedural tasks score multi-token answers teacher-forced and cannot run "
                            "with a non-causal component." if task in PROCEDURAL else ""))

    if task == "toy" and args.eval_per_stratum > 0:
        for n, w in eval_worlds.items():
            eval_sets[n] = StratifiedEvalSet(w, n_per=args.eval_per_stratum, seed=args.eval_seed,
                                             max_draws=args.eval_max_draws,
                                             oracle_samples=args.oracle_samples)
        print("  [eval] fixed sets: " + "; ".join(
            f"N={n}: {es.n} ex, strata {es.counts} ({es.draws:,} draws)" for n, es in eval_sets.items()), flush=True)
        for n, es in eval_sets.items():
            print(f"  [eval] N={n} path-count strata {es.pcounts}; single-shift baseline "
                  + "  ".join(f"{nm} {es.single_shift[nm]:.3f}" for nm in es.names if es.counts[nm])
                  + "  (copy " + "  ".join(f"{nm} {es.copy_baseline[nm]:.3f}" for nm in es.names if es.counts[nm])
                  + ")", flush=True)
    mp_sets = {}
    if task == "toy" and args.eval_per_stratum > 0 and getattr(args, "eval_multipath", False):
        mp = MultiPathEvalSet(world, n_per=args.multipath_per_stratum, seed=args.multipath_seed,
                              oracle_samples=args.oracle_samples)
        mp_sets[world.N] = mp
        print(f"  [eval] multi-path set (P >= 2, seed {args.multipath_seed}): {mp.n} ex, strata "
              f"{ {k: v for k, v in mp.counts.items() if v} } ({mp.draws:,} draws); single-shift baseline "
              + "  ".join(f"{nm} {mp.single_shift[nm]:.3f}" for nm in mp.names if mp.counts[nm]), flush=True)
        if world.edge_weights != "hidden" and mp.oracle_ceiling_all < 1.0:
            raise SystemExit(f"[identifiability] {arm}: the token-only oracle scores {mp.oracle_ceiling_all:.4f} "
                             f"on the multi-path set; refusing to train.")
    elif task in PROCEDURAL and args.eval_per_stratum > 0:
        proc_eval = ProceduralEvalSet(world, args.eval_per_stratum, args.eval_seed)
        print(f"  [eval] fixed {task} set: {proc_eval.n} ex, strata {proc_eval.counts}", flush=True)

    # ---- v9 identifiability guard: a perfect reader of the MODEL INPUT must
    # score exactly 1.0 on every stratum, or the task (not the model) caps
    # the accuracy. A hard error, like the causality guard.
    if task == "toy":
        if eval_sets:
            ceil = {n: (es.oracle_ceiling, es.counts) for n, es in eval_sets.items()}
        else:
            ceil = {world.N: identifiability_report(world, args.eval_seed, 2048, args.oracle_samples)}
        for n, (oc, cnt) in ceil.items():
            print(f"  [oracle] N={n} ceiling of a token-only oracle (edge weights {world.edge_weights}"
                  + (f"; Monte Carlo over the weight prior, {args.oracle_samples} samples"
                     if world.edge_weights == "hidden" else "") + "): "
                  + "  ".join(f"{nm} {oc[nm]:.3f} (n={cnt[nm]})" for nm in oc if cnt[nm]), flush=True)
        meta["edge_weights"] = world.edge_weights
        meta["oracle_ceiling"] = {nm: round(v, 4) for nm, v in ceil[world.N][0].items() if ceil[world.N][1][nm]}
        short = {f"N={n}/{nm}": round(v, 4) for n, (oc, cnt) in ceil.items()
                 for nm, v in oc.items() if cnt[nm] and v < 1.0}
        if short and world.edge_weights != "hidden":
            raise SystemExit(f"[identifiability] {arm} on --task toy --edge-weights {world.edge_weights}: an oracle "
                             f"that reads only the model-input tokens does not reach 1.0 on {short}. The "
                             f"target is not a function of the input; refusing to train.")
        if short:
            print(f"  [oracle] WARNING unidentifiable task (--allow-unidentifiable): no model can exceed "
                  f"{short} in expectation; do not report these strata as a baseline weakness", flush=True)
        if world.cot and eval_sets:
            c_short = {f"N={n}/{nm}": round(v, 4) for n, es in eval_sets.items()
                       for nm, v in (es.oracle_chain or {}).items() if es.counts[nm] and v < 1.0}
            meta["oracle_chain_ceiling"] = round(eval_sets[world.N].oracle_chain_all, 4)
            print(f"  [oracle] CoT chain targets reproduced from the input tokens: "
                  f"{meta['oracle_chain_ceiling']:.3f} (exact chain match, in-distribution set)", flush=True)
            if c_short and not args.allow_unidentifiable:
                raise SystemExit(f"[identifiability] dense_cot: the gold chain is not determined by the input "
                                 f"tokens on {c_short}; refusing to train.")
    elif task in PROCEDURAL:
        if proc_eval is not None:
            oc, cnt = proc_eval.oracle_ceiling, proc_eval.counts
        else:
            pb_ = world.sample(np.random.default_rng(args.eval_seed), 256)
            o_hit = procedural_oracle_exact(world, pb_).float()
            names_ = list(world.stratum_names())
            cnt = {nm: int((pb_["stratum"] == i).sum()) for i, nm in enumerate(names_)}
            oc = {nm: float(o_hit[pb_["stratum"] == i].mean()) if cnt[nm] else float("nan")
                  for i, nm in enumerate(names_)}
        print(f"  [oracle] {task} ceiling of a prompt-only oracle: "
              + "  ".join(f"{nm} {oc[nm]:.3f} (n={cnt[nm]})" for nm in oc if cnt[nm]), flush=True)
        meta["oracle_ceiling"] = {nm: round(v, 4) for nm, v in oc.items() if cnt[nm]}
        short = {nm: round(v, 4) for nm, v in oc.items() if cnt[nm] and v < 1.0}
        if short and not args.allow_unidentifiable:
            raise SystemExit(f"[identifiability] --task {task}: a prompt-only oracle does not reach 1.0 on "
                             f"{short}; the task has a parameter that is not in its tokens. Refusing to train.")

    # ---- convergence monitor: a SEPARATE fixed set (never the reported one) -
    hardest = None
    if args.converge_patience > 0 and task in ("toy", *PROCEDURAL):
        names = SCMWorld.stratum_names() if task == "toy" else list(world.stratum_names())
        trained = [names[i] for i in train_strata] if train_strata else names
        # the hardest stratum the task actually PRODUCES (a 5x5 maze has no
        # 11+-move paths; a 6-variable world rarely has hop3plus)
        if task == "toy":
            seen = SCMWorld.strata(world.sample(np.random.default_rng(args.eval_seed), 4096)["hop"])
        else:
            seen = world.sample(np.random.default_rng(args.eval_seed), 2048)["stratum"]
        present = set(int(v) for v in torch.unique(seen))
        trained = [nm for nm in trained if names.index(nm) in present] or trained
        hardest = trained[-1]
        if task == "toy":
            monitor = StratifiedEvalSet(world, n_per=args.converge_n, seed=args.eval_seed + 1_000_003,
                                        max_draws=args.eval_max_draws, only=[hardest])
        else:
            monitor = ProceduralEvalSet(world, args.converge_n, args.eval_seed + 1_000_003, only=[hardest])
        print(f"  [converge] stop when train exact-match on '{hardest}' ({monitor.n} fixed ex, own seed) "
              f"gains < {args.converge_delta} over {args.converge_patience} evals; cap {args.steps or 'token budget'} steps",
              flush=True)

    params = list(model.parameters()) + (list(interv.parameters()) if interv else [])
    decay = [p for p in params if p.dim() >= 2]
    nodecay = [p for p in params if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": nodecay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
        fused=(device.type == "cuda"))

    block = world.seq_len if world is not None else args.block
    tokens_per_step = args.batch * block
    total_steps = args.steps if args.steps else max(1, args.tokens // tokens_per_step)

    corpus = None
    if task == "text":
        corpus = TokenCorpus(args.data, block, args.batch, cfg.backbone.vocab_size)

    tag = run_tag(task, arm, seed, args)
    ckpt = Checkpointer(pathlib.Path(args.ckpt_dir), tag, args.ckpt_minutes)
    start_step, tokens_seen, wall_offset = 0, 0, 0.0
    resumed = False
    sim_rng = np.random.default_rng(seed)
    mon_hist: List[float] = []
    steps_to_target: Dict[str, int] = {}

    if args.resume == "auto":
        state = ckpt.load_latest(device)
        src_path = ckpt.path()
        if state is None and task == "toy" and args.edge_weights == "hidden" and tag.endswith("_w-hidden"):
            # a v8 run of the same definition: v8 tags carry no _w-hidden suffix
            v8_path = ckpt.dir / f"{tag[:-len('_w-hidden')]}_latest.pt"
            if v8_path.exists():
                state, src_path = torch.load(v8_path, map_location=device, weights_only=False), v8_path
                print(f"  [resume] no {ckpt.path().name}; continuing the v8 checkpoint {v8_path.name} "
                      f"(hidden edge weights = the v8 task)", flush=True)
        if state is not None:
            # a checkpoint written under a different arm DEFINITION is not a
            # resume point; say which flag changed instead of failing in
            # load_state_dict with a key mismatch
            saved = state.get("args", {})
            if saved.get("harness_version") not in CAUSAL_HARNESS_VERSIONS:
                raise SystemExit(f"[resume] {tag}: {src_path} was written by a pre-v8 harness "
                                 f"(non-causal workspace, prefix-LM toy loss). Audit it with --audit; "
                                 f"train v9 runs in a fresh --ckpt-dir.")
            if task == "toy":
                saved_ew = saved.get("edge_weights", "hidden")      # v8 predates the flag: hidden
                if saved_ew != args.edge_weights:
                    raise SystemExit(
                        f"[resume] {tag}: checkpoint {src_path} was written with --edge-weights={saved_ew!r}"
                        + ("" if "edge_weights" in saved else " (a v8 checkpoint: weights not in the tokens)")
                        + f", this run has {args.edge_weights!r}. That is a different task and vocabulary. "
                          f"Use a fresh --ckpt-dir, or --edge-weights {saved_ew}"
                        + (" --allow-unidentifiable" if saved_ew == "hidden" else "") + " to continue it.")
            for k in ("r", "loop_embed", "residual_init", "preset", "d_model", "n_core", "match_params",
                      "edge_order", "hide_order", "toy_vars", "train_rebalance", "out_init", "pos_enc",
                      "toy_supervision", "n_slots", "n_registers", "dense_layers", "train_strata",
                      "lr", "cot_layout", "ws_mlp", "moe_compute"):
                if k == "n_slots" and arm == "looped_clean_ws" and \
                        (saved.get(k) or LOOPED_WS_DEFAULT_SLOTS) == arm_n_slots(arm, args):
                    continue                      # default 8 and an explicit --n-slots 8 are one run
                if k in saved and saved[k] != getattr(args, k, saved[k]):
                    raise SystemExit(f"[resume] {tag}: checkpoint {ckpt.path()} was written with "
                                     f"--{k.replace('_', '-')}={saved[k]!r}, this run has {getattr(args, k)!r}. "
                                     f"Use a different --ckpt-dir (or delete the checkpoint) to start fresh.")
            model.load_state_dict(state["model"])
            if interv is not None and state.get("interv") is not None:
                interv.load_state_dict(state["interv"])
            opt.load_state_dict(state["optimizer"])
            start_step = state["step"]
            tokens_seen = state["tokens_seen"]
            wall_offset = state.get("wall_s", 0.0)
            load_rng_state(state["rng"])
            if corpus is not None:
                corpus.cursor = state.get("cursor", 0)
            if state.get("sim_rng") is not None:
                sim_rng.bit_generator.state = state["sim_rng"]
            mon_hist = list(state.get("monitor_hist", []))
            steps_to_target = dict(state.get("steps_to_target", {}))
            resumed = True
            print(f"[resume] {tag} from step {start_step} ({tokens_seen:,} tokens)", flush=True)

    logger = CsvLogger(pathlib.Path(args.log_dir) / f"{tag}.csv", resumed)
    eval_logger = (EvalLogger(pathlib.Path(args.log_dir) / f"eval_{tag}.csv")
                   if (eval_sets or proc_eval is not None) else None)

    if args.compile and device.type == "cuda":
        model = torch.compile(model, dynamic=False)

    amp = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
           if (device.type == "cuda" and args.bf16) else contextlib.nullcontext())

    # per-arm budget, measured on one real example so every arm uses the same instrument
    if task == "toy":
        pb = world.sample(np.random.default_rng(0), 64)
        cue_max = torch.full_like(pb["ans_cue"][:1], world.ans_cue_pos)
        probe_x = world.model_input(pb["input_ids"][:1].to(device), cue_max.to(device))   # longest input
        meta["flops_per_example"] = measure_flops_per_example(
            model, probe_x, **fwd_kwargs(arm, world, probe_x, cfg, args, interv))
        meta["tokens_per_example"] = round(float((pb["ans_cue"] + 1).float().mean()), 2)
        meta["chain_tokens_per_example"] = (round(float((2 * pb["chain_len"] + 1).float().mean()), 2)
                                            if world.cot else 0)
        if arm == "looped_clean_ws" or arm in MEMORY_ARMS:
            # v9.1 / v9.3: this arm is read against looped_clean, so that arm's budget
            # is measured here too (CPU twin, RNG state restored afterwards)
            st_rng = rng_state()
            twin, twin_meta = build_model("looped_clean", cfg, args, torch.device("cpu"))
            px = probe_x.cpu()
            meta["looped_clean_params"] = twin_meta["params"]
            meta["looped_clean_flops_per_example"] = measure_flops_per_example(
                twin, px, **fwd_kwargs("looped_clean", world, px, cfg, args))
            del twin
            load_rng_state(st_rng)
    print(f"[run] {tag} | params {meta['params']:,}"
          + f" | residual init {args.residual_init}: n_res {meta['init_n_res']} scale {meta['res_scale']:.3f}"
          + f" | out-init {args.out_init} | pos-enc {args.pos_enc} | lr {args.lr:g}"
          + (f" | edge-weights {args.edge_weights} (T={world.seq_len}, vocab {world.vocab_size})"
             if task == "toy" else "")
          + (f" | loop-embed {meta['loop_embed']}" if meta.get("loop_embed") else "")
          + (f" | {meta['flops_per_example']/1e9:.3f} GFLOP/ex | {meta['tokens_per_example']} tok/ex"
             + (f" (chain {meta['chain_tokens_per_example']})" if meta.get("chain_tokens_per_example") else "")
             if "flops_per_example" in meta else "")
          + f" | steps {start_step}->{total_steps} | batch {args.batch}", flush=True)
    if "looped_clean_flops_per_example" in meta:
        p1, p0 = meta["params"], meta["looped_clean_params"]
        f1, f0 = meta["flops_per_example"] / 1e9, meta["looped_clean_flops_per_example"] / 1e9
        print(f"       vs looped_clean: params {p1:,} vs {p0:,} (+{p1 - p0:,}, x{p1 / p0:.3f}) | "
              f"GFLOP/ex {f1:.3f} vs {f0:.3f} (+{f1 - f0:.3f}, x{f1 / f0:.3f}) | "
              + (f"{meta['n_slots']} slots, {args.r} visits. The workspace is not budget-free: read any "
                 f"gain over looped_clean against this extra cost." if "n_slots" in meta else
                 f"key memory, {meta.get('memory_read')} read, d_k {meta.get('mem_d_k')} d_v "
                 f"{meta.get('mem_d_v')}, {args.r} visits: looped_clean at the same R is the control."),
              flush=True)
    arm_def = {k: v for k, v in meta.items() if k not in ("params", "trainable", "flops_per_example")}
    print(f"       arm definition: {arm_def}", flush=True)

    model.train()
    t0 = time.time()
    last_t, last_tok = t0, tokens_seen
    exit_reason = "completed"
    step = start_step - 1               # defined even if the loop never runs
    final_rows: List[dict] = []

    if start_step >= total_steps:
        print(f"  [done] already at step {start_step}/{total_steps}; nothing to do", flush=True)
        logger.close()
        done = {"arm": arm, "seed": seed, "task": task, "lr": args.lr, "steps_done": start_step,
                "tokens_seen": tokens_seen, "examples_seen": start_step * args.batch,
                "exit": "already_complete", **meta}
        if task == "toy" and eval_sets and getattr(args, "gate", ""):
            # --gate must be answerable on a re-run: score the loaded model again
            rows_ = run_stratified_eval(model, eval_sets, args.toy_vars, arm, cfg, args,
                                        interv, device, start_step - 1, seed, meta, mp_sets=mp_sets)
            print_eval_summary(rows_, eval_sets, args.toy_vars, args.r)
            done.update(run_gates(arm, rows_, args))
        if eval_logger is not None:
            eval_logger.close()
        return done

    prefetcher = None
    if task == "toy" and args.train_rebalance and args.sampler_workers > 0 and not train_strata:
        prefetcher = RebalancedPrefetcher(world, seed, args.batch, start_step,
                                          args.sampler_workers, args.sampler_depth)
        print(f"  [sampler] {args.sampler_workers} workers x {args.sampler_depth} batches queued ahead, "
              f"stream resumes at batch {start_step}", flush=True)

    def do_eval(step_now: int) -> List[dict]:
        rows = []
        if eval_sets:
            rows = run_stratified_eval(model, eval_sets, args.toy_vars, arm, cfg, args,
                                       interv, device, step_now, seed, meta, mp_sets=mp_sets)
        elif proc_eval is not None:
            rows = run_procedural_eval(model, proc_eval, arm, cfg, args, device, step_now, seed, meta)
        if eval_logger is not None and rows:
            eval_logger.log(rows)
        # steps-to-target per in-distribution stratum (first eval at >= --target-acc)
        for er in rows:
            if (er.get("eval_vars", args.toy_vars if task == "toy" else "") in (args.toy_vars, "")
                    and er["metric"] in ("answer", "task_exact") and er["n_loops"] in ("", args.r)
                    and er["stratum"] != "all" and er["stratum"] not in P_STRATA
                    and er["acc"] >= args.target_acc
                    and er["stratum"] not in steps_to_target):
                steps_to_target[er["stratum"]] = step_now
        return rows

    stop_now = False
    for step in range(start_step, total_steps):
        lr = cosine_lr(step, args.warmup, total_steps, args.lr)
        for g in opt.param_groups:
            g["lr"] = lr

        # ---- batch ----------------------------------------------------
        extra, strat, batch, sup = {}, None, None, None
        if task == "toy":
            if train_strata:
                batch = world.sample_strata(sim_rng, args.batch, train_strata)
            elif args.train_rebalance and prefetcher is not None:
                batch, world.last_mix = prefetcher.get()
            elif args.train_rebalance:
                batch, world.last_mix = rebalanced_batch(world, seed, step, args.batch)
            else:
                batch = world.sample(sim_rng, args.batch)
            strat = SCMWorld.strata(batch["hop"]).to(device)
            if args.train_rebalance and not train_strata and step == start_step:
                mix = world.last_mix
                print("      [rebalance] first batch mix " +
                      " ".join(f"{k}={mix[k]:.2f}" for k in SCMWorld.REBALANCE_BUCKETS) +
                      f"  (pool {mix['pool']} native samples)", flush=True)
                short = [k for k in SCMWorld.REBALANCE_BUCKETS if mix[k] < 0.25 - 1.5 / args.batch]
                if short:
                    print(f"      [rebalance] WARNING under-filled: {short} -- this world cannot "
                          f"supply 25% of that stratum; the shortfall is native-mix samples", flush=True)
            if step == start_step:
                world.assert_parity(batch)      # tokens carry the whole graph
            ids, sup_pos, sup_tgt, sup_msk = toy_supervision(world, batch, args.toy_supervision, device)
            if step == start_step:
                world.assert_answer_absent(ids, batch["ans_cue"])
            targets = ids
            # EVERY arm sees the same thing: the token sequence. CARMA's causal
            # inputs are PARSED OUT OF THOSE TOKENS, never taken from the
            # generator, and delivered only from world.causal_from onward.
            extra = fwd_kwargs(arm, world, ids, cfg, args, interv)
        elif task in PROCEDURAL:
            batch = world.sample(sim_rng, args.batch)
            ids = batch["input_ids"].to(device)
            targets = ids
            strat = batch["stratum"].to(device)
            extra = fwd_kwargs(arm, world, ids, cfg, args)
        else:
            ids, targets = corpus.next_batch(device)
            extra = fwd_kwargs(arm, world, ids, cfg, args)

        # ---- forward / loss -------------------------------------------
        fwd = dict(extra)
        if use_pondernet:
            fwd["collect_step_logits"] = True
            if task == "toy":
                fwd["step_logit_positions"] = sup_pos          # the supervised positions only
            else:
                n_sub = max(1, int(round(args.subsample * (block - 1))))
                fwd["step_logit_positions"] = torch.randint(0, block - 1, (ids.shape[0], n_sub), device=device)

        with amp:
            out = model(ids, **fwd)
            if task == "toy":
                lm_t = supervised_ce(out, sup_pos, sup_tgt, sup_msk)
                if is_carma:
                    lkw = {"a_given": extra.get("a_given"), "lm_override": lm_t,
                           # world_model_tokens is next-token CE over the prefix
                           "exclude_terms": ("world_model_tokens",) if args.toy_supervision == "answer" else ()}
                    # effect_targets are the one thing NOT derivable from the tokens
                    # (oracle effect magnitudes): off by default, see --causal-supervision
                    if arm == "grounded" and args.causal_supervision == "effect":
                        lkw["effect_targets"] = batch["effect"].to(device)
                    terms = model.loss(out, targets, **lkw)
                else:
                    terms = model.loss(out, targets, lm_override=lm_t)
            elif is_carma:
                terms = model.loss(out, targets, a_given=extra.get("a_given"))
            else:
                terms = model.loss(out, targets)
            loss = terms["total"] / args.accum

        loss.backward()

        if (step + 1) % args.accum == 0:
            gn = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if is_carma:
                for mod in model.modules():
                    if hasattr(mod, "update_balance_bias"):
                        mod.update_balance_bias()
                    if hasattr(mod, "update_target"):
                        mod.update_target()
        else:
            gn = torch.tensor(float("nan"))

        tokens_seen += tokens_per_step
        examples_seen = (step + 1) * args.batch

        # ---- evaluation + convergence ---------------------------------
        is_eval_step = (step % args.eval_every == 0 or step == total_steps - 1)
        erows = []
        if is_eval_step and (eval_sets or proc_eval is not None or monitor is not None):
            erows = do_eval(step)
            final_rows = erows or final_rows
            if erows and task == "toy":
                print_eval_summary(erows, eval_sets, args.toy_vars, args.r)
            elif erows:
                print("      [eval] " + "  ".join(
                    f"{er['stratum']}:{er['acc']:.3f} (oracle {er['oracle_ceiling']:.2f})" for er in erows
                    if er["metric"] == "task_exact"), flush=True)
            if monitor is not None:
                mon_acc = monitor_accuracy(model, monitor, arm, cfg, args, interv, device, task)
                mon_hist.append(mon_acc)
                print(f"      [converge] train exact-match {hardest} = {mon_acc:.4f} "
                      f"(history {', '.join(f'{v:.3f}' for v in mon_hist[-(args.converge_patience + 1):])})",
                      flush=True)
                if mon_acc >= args.converge_stop_acc:
                    exit_reason, stop_now = "converged_at_ceiling", True
                elif step + 1 >= args.converge_min_steps and \
                        _flat(mon_hist, args.converge_patience, args.converge_delta):
                    exit_reason, stop_now = "converged_flat", True

        # ---- logging ---------------------------------------------------
        if step % args.log_every == 0 or step == total_steps - 1 or stop_now:
            now = time.time()
            row = {"wall_s": round(wall_offset + now - t0, 2), "step": step, "task": task,
                   "arm": arm, "seed": seed, "tokens_seen": tokens_seen, "examples_seen": examples_seen,
                   "lr": f"{lr:.3e}", "lr_peak": f"{args.lr:g}",
                   "grad_norm": f"{float(gn):.4f}" if math.isfinite(float(gn)) else "",
                   "tokens_per_s": round((tokens_seen - last_tok) / max(1e-6, now - last_t), 1)}
            for k, v in terms.items():
                row[f"loss_{k}" if k != "total" else "loss_total"] = f"{float(v.detach() if torch.is_tensor(v) else v):.6f}"
            # THE cross-arm comparable number: computed identically for every
            # arm from the final-depth logits, no auxiliaries, no subsampling.
            # Toy: CE at the supervised positions; otherwise next-token CE.
            with torch.no_grad():
                if task == "toy":
                    ev, _ = supervised_ce({"logits": out["logits"]}, sup_pos, sup_tgt, sup_msk)
                else:
                    lg = out["logits"]
                    ev = F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), targets[:, 1:].reshape(-1))
                row["eval_lm"] = f"{float(ev):.6f}"
                row["eval_ppl"] = f"{math.exp(min(20.0, float(ev))):.3f}"
            if out.get("p_halt") is not None:
                row["expected_depth"] = f"{float(out['expected_depth'].float().mean()):.4f}"
            if "loop_state_rms" in out:
                row["loop_state_rms"] = "|".join(f"{v:.4f}" for v in out["loop_state_rms"])
                row["loop_update_rms"] = "|".join(f"{v:.4f}" for v in out["loop_update_rms"])
                row["loop_cos_final"] = f"{out['loop_cos_final']:.4f}"
            if out.get("moe_stats"):
                row["moe_max_over_mean_load"] = f"{max(s['max_over_mean_load'] for s in out['moe_stats']):.3f}"
                row["moe_dead_experts"] = max(s["n_dead_experts"] for s in out["moe_stats"])
            if task == "toy":
                row.update(_toy_metrics(out, batch, strat, world, device))
                for er in erows:
                    if er["stratum"] == "all" and er["metric"] == "answer" and er["n_loops"] in ("", args.r):
                        row[f"eval_acc_N{er['eval_vars']}"] = f"{er['acc']:.4f}"
            elif task in PROCEDURAL:
                o2 = dict(out)
                if out.get("expected_depth") is not None and out["expected_depth"].dim() == 2:
                    am = batch["answer_mask"].to(device).float()
                    o2["expected_depth"] = (out["expected_depth"] * am).sum(1) / am.sum(1).clamp(min=1)
                row.update(procedural_metrics(o2, ids, batch["answer_mask"].to(device),
                                              strat, world.stratum_names()))
            if mon_hist:
                row["monitor_acc"] = f"{mon_hist[-1]:.4f}"
            row["causal_supervision"] = args.causal_supervision
            row["dense_match"] = DENSE_MATCH.get(arm, "")
            row["dense_layers"] = meta.get("dense_layers", "")
            row["params"] = meta.get("params", "")
            row["flops_per_example"] = meta.get("flops_per_example", "")
            row["tokens_per_example"] = meta.get("tokens_per_example", "")
            row["edge_order"] = args.edge_order
            row["hide_order"] = int(args.hide_order)
            row["edge_weights"] = args.edge_weights if task == "toy" else ""
            row["train_rebalance"] = int(args.train_rebalance)
            row["train_strata"] = args.train_strata
            if args.train_rebalance and getattr(world, "last_mix", None) and not train_strata:
                row["train_mix"] = "|".join(f"{k}:{world.last_mix[k]:.2f}" for k in SCMWorld.REBALANCE_BUCKETS)
            for k in ("residual_init", "init_n_res", "res_scale", "loop_embed", "n_slots", "pos_enc",
                      "out_init", "workspace_causal"):
                row[k] = meta.get(k, "")
            row["toy_supervision"] = args.toy_supervision if task == "toy" else ""
            row["harness"] = HARNESS_VERSION
            if (task == "toy" and is_carma and args.align_every
                    and step % args.align_every == 0):
                row.update(slot_variable_alignment(model, world, sim_rng, args,
                                                   device, args.align_batches))
            if device.type == "cuda":
                row["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
            logger.log(row)
            print(f"  step {step:>6}/{total_steps}  ex {examples_seen:,}  loss {float(terms['total'].detach()):.4f}"
                  + (f"  acc {row.get('toy_answer_acc','-')}" if task == "toy" else "")
                  + (f"  tok {row.get('task_token_acc','-')}"
                     f" exact {row.get('task_exact_acc','-')}" if task in PROCEDURAL else "")
                  + (f"  cos {row['loop_cos_final']}" if "loop_cos_final" in row else "")
                  + (f"  ws-bcast {max(out['ws_bcast_rms']):.4f} gate {out['ws_gate_mean']:.3f}"
                     if out.get("ws_bcast_rms") else "")
                  + (f"  mem-write {max(out['mem_write_rms']):.4f} read {max(out['mem_read_rms']):.3f} "
                     f"gamma {out['mem_gamma']:.3f}" if out.get("mem_write_rms") else "")
                  + f"  {row['tokens_per_s']:.0f} tok/s", flush=True)
            last_t, last_tok = now, tokens_seen

        # ---- checkpoint -------------------------------------------------
        if ckpt.due() or step == total_steps - 1 or stop_now:
            payload = {
                "step": step + 1, "tokens_seen": tokens_seen, "arm": arm, "seed": seed,
                "task": task, "config": cfg.to_dict(), "meta": meta,
                "model": (model._orig_mod if hasattr(model, "_orig_mod") else model).state_dict(),
                "interv": interv.state_dict() if interv is not None else None,
                "optimizer": opt.state_dict(), "rng": rng_state(),
                "cursor": corpus.cursor if corpus is not None else 0,
                "sim_rng": sim_rng.bit_generator.state,
                "wall_s": wall_offset + time.time() - t0, "args": vars(args),
                "monitor_hist": mon_hist, "steps_to_target": steps_to_target,
                "stop_reason": exit_reason if stop_now else "",
            }
            p = ckpt.save(payload, step + 1)
            print(f"  [ckpt] step {step+1} -> {p}", flush=True)
            if ckpt.preempted:
                exit_reason = "preempted"
                break
        if stop_now:
            print(f"  [converge] stopping at step {step + 1}: {exit_reason}", flush=True)
            break

    if prefetcher is not None:
        prefetcher.close()
    logger.close()
    if eval_logger is not None:
        eval_logger.close()

    res = {"arm": arm, "seed": seed, "task": task, "tag": tag, "lr": args.lr, "steps_done": step + 1,
           "tokens_seen": tokens_seen, "examples_seen": (step + 1) * args.batch, "exit": exit_reason,
           "steps_to_target": steps_to_target, "target_acc": args.target_acc,
           "examples_to_target": {k: (v + 1) * args.batch for k, v in steps_to_target.items()},
           "monitor_hist": mon_hist, **meta}
    if task == "toy" and final_rows:
        res.update(run_gates(arm, final_rows, args))
    return res


def run_gates(arm: str, rows: List[dict], args) -> dict:
    """Validity gates read off the FINAL in-distribution eval.

    copy gate   both copy strata (nondesc: answer = observed value; self:
                answer = the do() value) at >= --copy-gate. Required of the
                looped_clean and looped_clean_ws arms: a loop that cannot learn
                to copy is a FAILED RUN, reported as such, never as 'recurrence
                is not sufficient' (or 'the workspace hurts').
    cot gate    dense_cot only: answer accuracy given the GOLD chain >= 0.95 on
                every stratum, else the arm is not a valid CoT baseline."""
    ind = [r for r in rows if r["eval_vars"] == args.toy_vars and r["n_loops"] in ("", args.r)]
    acc = {(r["metric"], r["stratum"]): r["acc"] for r in ind}
    out = {}
    c = [acc.get(("answer", s)) for s in ("nondesc", "self")]
    if all(v is not None for v in c):
        ok = min(c) >= args.copy_gate
        out["gate_copy"] = "pass" if ok else "FAILED"
        out["gate_copy_detail"] = f"nondesc {c[0]:.3f} self {c[1]:.3f} (>= {args.copy_gate})"
        if not ok:
            print(f"  [gate] {arm}: copy strata not learned ({out['gate_copy_detail']}) -- "
                  + ("REPORT AS A FAILED RUN" if arm in CLEAN_LOOP_ARMS else "flagged"), flush=True)
    if getattr(args, "gate", ""):
        # --gate stratum:acc[,stratum:acc]: the sanity gate of run_plan_v9.md
        # phase 0. main() exits non-zero when it fails, so a launch script
        # chained with && / `set -e` stops before any further run.
        n_of = {(r["metric"], r["stratum"]): r for r in ind}
        parts, ok_all = [], True
        for item in args.gate.split(","):
            st, thr = item.split(":")
            r = n_of.get(("answer", st))
            ok = r is not None and r["acc"] >= float(thr)
            ok_all &= ok
            parts.append(f"{st} " + (f"{r['acc']:.4f} [{r['wilson_lo']:.3f}, {r['wilson_hi']:.3f}] n={r['n']}"
                                     if r is not None else "not evaluated") + f" (need >= {float(thr):g})")
        out["gate_run"] = "pass" if ok_all else "FAILED"
        out["gate_run_detail"] = "; ".join(parts)
        print(f"  [gate] {arm} --gate {args.gate}: {out['gate_run']} -- {out['gate_run_detail']}", flush=True)
    if arm == "dense_cot":
        g = [v for (m, s), v in acc.items() if m == "answer_gold_chain" and s != "all"]
        if g:
            out["cot_gold_chain_min"] = round(min(g), 4)
            out["cot_valid"] = bool(min(g) >= 0.95)
            print(f"  [gate] dense_cot gold-chain upper bound min over strata {min(g):.3f} -> "
                  f"{'VALID' if out['cot_valid'] else 'INVALID (< 0.95): not a published-strength CoT baseline'}",
                  flush=True)
    return out


@torch.no_grad()
def monitor_accuracy(model, monitor, arm, cfg, args, interv, device, task) -> float:
    was = model.training
    model.eval()
    try:
        if task == "toy":
            hits = []
            for b, _ in monitor.batches(args.eval_batch, device):
                pred = _answer_predictions(model, b, monitor.world, arm, cfg, args, interv)
                hits.append((pred == b["answer"]).float().cpu())
            return float(torch.cat(hits).mean())
        ex, _, _ = monitor.score(model, arm, cfg, args, device)
        return float(ex.float().mean())
    finally:
        if was:
            model.train()


@torch.no_grad()
def _generate_chain(model, ids: torch.Tensor, world: "SCMWorld", arm, cfg, args, interv=None,
                    n_loops=None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Free-running CoT. Everything from the CHAIN marker onward is blanked,
    then decoded greedily until the model emits its own ANS cue and one more
    token (the answer). A wrong chain that leads to a wrong answer is scored
    wrong. Each step runs the model on the prefix up to the furthest active
    position only (the model is causal, so later PADs would change nothing).
    Returns (predicted answer value, generated sequence)."""
    B, dev = ids.shape[0], ids.device
    ar = torch.arange(B, device=dev)
    gen = ids.clone()
    gen[:, world.off_chain:] = world.PAD
    gen[:, world.off_chain] = world.CHAIN
    cur = torch.full((B,), world.off_chain + 1, dtype=torch.long, device=dev)
    pred = torch.full((B,), -1, dtype=torch.long, device=dev)
    seen_ans = torch.zeros(B, dtype=torch.bool, device=dev)
    max_pos = world.seq_len - 1
    for _ in range(world.chain_len + 2):
        active = (pred < 0) & (cur <= max_pos)
        if not bool(active.any()):
            break
        L = int(cur[active].max())
        x = gen[:, :L]
        logits = model(x, **fwd_kwargs(arm, world, x, cfg, args, interv, n_loops))["logits"]
        nxt = logits[ar, (cur - 1).clamp(min=0, max=L - 1)].argmax(-1)
        just_answered = active & seen_ans
        pred = torch.where(just_answered, (nxt - world.VAL0).clamp(0, world.K - 1), pred)
        seen_ans = seen_ans | (active & (nxt == world.ANS))
        write = active & ~just_answered
        gen[ar[write], cur[write]] = nxt[write]
        cur = cur + write.long()
    left = pred < 0
    if bool(left.any()):                 # never emitted ANS inside the budget: force the cue
        pos = cur.clamp(max=max_pos - 1)
        gen[ar[left], pos[left]] = world.ANS
        x = gen[:, :int(pos.max()) + 1]
        logits = model(x, **fwd_kwargs(arm, world, x, cfg, args, interv, n_loops))["logits"]
        nxt = logits[ar, pos].argmax(-1)
        pred = torch.where(left, (nxt - world.VAL0).clamp(0, world.K - 1), pred)
    return pred, gen


@torch.no_grad()
def _answer_predictions(model, b: dict, world: "SCMWorld", arm: str, cfg, args, interv=None,
                        n_loops: Optional[int] = None, protocol: str = "answer") -> torch.Tensor:
    """Predicted answer VALUE (0..K-1) per example.

    Non-CoT arms (and protocol='gold'): one forward on the input truncated at
    the ANS cue; the cue's logit is read. The answer token is not in the input.
    CoT arms, protocol='answer': the chain is GENERATED (see _generate_chain)."""
    ids, cue = b["input_ids"], b["ans_cue"]
    if world.cot and protocol == "answer":
        return _generate_chain(model, ids, world, arm, cfg, args, interv, n_loops)[0]
    x = world.model_input(ids, cue)
    out = model(x, **fwd_kwargs(arm, world, x, cfg, args, interv, n_loops))
    B = ids.shape[0]
    lg = out["logits"][torch.arange(B, device=ids.device), cue.clamp(max=x.shape[1] - 1)]
    return (lg.argmax(-1) - world.VAL0).clamp(0, world.K - 1)


@torch.no_grad()
def _chain_step_scores(model, b: dict, world: "SCMWorld", arm, cfg, args, gen: torch.Tensor,
                       n_loops=None):
    """Per-example (correct steps teacher-forced, correct steps free-running,
    n gold steps, free-running chain exactly right). A step is one (VAR, VAL)
    pair; it is correct when BOTH tokens match the gold pair at that index.
    Free-running exactness also requires ANS at the gold cue position."""
    ids, cue, n_steps = b["input_ids"], b["ans_cue"], b["chain_len"]
    B, dev = ids.shape[0], ids.device
    x = world.model_input(ids, cue)
    lg = model(x, **fwd_kwargs(arm, world, x, cfg, args, None, n_loops))["logits"]
    pred_next = lg.argmax(-1)                                   # predicts position p+1
    N = world.N
    k = torch.arange(N, device=dev)
    var_pos = world.off_chain + 1 + 2 * k                       # (N,)
    val_pos = var_pos + 1
    valid = k[None] < n_steps[:, None]                          # (B, N)
    vp = var_pos.clamp(max=x.shape[1] - 1)
    lp = val_pos.clamp(max=x.shape[1] - 1)
    tf_ok = (pred_next[:, vp - 1] == ids[:, vp]) & (pred_next[:, lp - 1] == ids[:, lp]) & valid
    gv = gen[:, var_pos.clamp(max=gen.shape[1] - 1)]
    gl = gen[:, val_pos.clamp(max=gen.shape[1] - 1)]
    free_ok = (gv == ids[:, var_pos.clamp(max=ids.shape[1] - 1)]) & \
              (gl == ids[:, val_pos.clamp(max=ids.shape[1] - 1)]) & valid
    exact = (free_ok.sum(1) == n_steps) & (gen[torch.arange(B, device=dev), cue] == world.ANS)
    return tf_ok.sum(1), free_ok.sum(1), n_steps, exact


@torch.no_grad()
def run_stratified_eval(model, eval_sets: dict, train_n: int, arm: str, cfg, args,
                        interv, device, step: int, seed: int, meta: dict,
                        mp_sets: Optional[dict] = None, collect: Optional[dict] = None) -> List[dict]:
    """Long format: one row per (eval world, n_loops, metric, stratum) plus an
    'all' row. Non-CoT arms report metric 'answer'. dense_cot also reports
    'answer_gold_chain' (the gold chain teacher-forced: its upper bound),
    'chain_step_tf' / 'chain_step_free' (per-step chain accuracy, teacher-
    forced and free-running; n = chain steps, which are not independent, so
    their Wilson intervals are optimistic) and 'chain_exact_free'.

    v9.2. Every v9.1 row is produced unchanged. Added, with the same columns:
      * metric 'answer' also on the path-count strata P=0 / P=1 / P=2 / P>=3;
      * metric 'single_shift': the accuracy of the single-shift HEURISTIC (not
        of the model) on every stratum, once per set (n_loops blank);
      * `mp_sets` ({N: MultiPathEvalSet}): the same two metrics on the multi-
        path set, named 'answer_multipath' / 'single_shift_multipath'.
    `collect` (a dict) receives the predicted answer of every example:
    collect[(set label, N, n_loops)] = (n,) long tensor, in set order."""
    was_training = model.training
    model.eval()
    rows = []
    loop_list = list(args.eval_loops or [args.r]) if arm in LOOPED_ARMS else [None]
    jobs = [(n, es, "") for n, es in eval_sets.items()] + \
           [(n, es, "_multipath") for n, es in (mp_sets or {}).items()]
    for n, es, sfx in jobs:
        w = es.world
        base0 = {"step": step, "examples_seen": (step + 1) * args.batch, "arm": arm, "seed": seed,
                 "lr": args.lr, "train_vars": train_n, "eval_vars": n, "ood": int(n != train_n),
                 "edge_order": args.edge_order, "hide_order": int(args.hide_order),
                 "edge_weights": w.edge_weights,
                 "train_loops": args.r if arm in LOOPED_ARMS else "",
                 "train_rebalance": int(args.train_rebalance), "train_strata": args.train_strata,
                 "residual_init": args.residual_init, "loop_embed": meta.get("loop_embed", ""),
                 "n_slots": meta.get("n_slots", ""), "pos_enc": args.pos_enc, "out_init": args.out_init,
                 "toy_supervision": args.toy_supervision, "harness": HARNESS_VERSION,
                 "tokens_per_example": meta.get("tokens_per_example", w.seq_len),
                 "chain_tokens": meta.get("chain_tokens_per_example", w.chain_len),
                 "params": meta.get("params", ""), "flops_per_example": meta.get("flops_per_example", "")}
        p_views = [(nm, es.pstrat == i) for i, nm in enumerate(es.pnames)]
        for n_loops in loop_list:
            acc = {k: [] for k in ("answer", "answer_gold_chain", "chain_exact_free")}
            steps = {k: [] for k in ("chain_step_tf", "chain_step_free")}
            n_steps_all, strata, preds = [], [], []
            for b, st in es.batches(args.eval_batch, device):
                if w.cot:
                    pred, gen = _generate_chain(model, b["input_ids"], w, arm, cfg, args, interv, n_loops)
                    acc["answer"].append((pred == b["answer"]).long().cpu())
                    pg = _answer_predictions(model, b, w, arm, cfg, args, interv, n_loops, protocol="gold")
                    acc["answer_gold_chain"].append((pg == b["answer"]).long().cpu())
                    tf, fr, ns, ex = _chain_step_scores(model, b, w, arm, cfg, args, gen, n_loops)
                    steps["chain_step_tf"].append(tf.cpu()); steps["chain_step_free"].append(fr.cpu())
                    n_steps_all.append(ns.cpu()); acc["chain_exact_free"].append(ex.long().cpu())
                else:
                    pred = _answer_predictions(model, b, w, arm, cfg, args, interv, n_loops)
                    acc["answer"].append((pred == b["answer"]).long().cpu())
                preds.append(pred.cpu())
                strata.append(st.cpu())
            strata = torch.cat(strata)
            if collect is not None:
                collect[(sfx.lstrip("_") or "standard", n, n_loops)] = torch.cat(preds)
            base = {**base0, "n_loops": "" if n_loops is None else n_loops}
            series = {k: (torch.cat(v), None) for k, v in acc.items() if v}
            if w.cot:
                ns_all = torch.cat(n_steps_all)
                series.update({k: (torch.cat(v), ns_all) for k, v in steps.items()})
            for metric, (hit, denom) in series.items():
                is_step = denom is not None
                views = [("all", torch.ones_like(strata, dtype=torch.bool))] + \
                        [(nm, strata == i) for i, nm in enumerate(es.names)]
                if metric == "answer":
                    views += p_views
                for nm, msk in views:
                    cnt_ex = int(msk.sum())
                    if cnt_ex == 0:
                        continue
                    k = int(hit[msk].sum())
                    cnt = int(denom[msk].sum()) if is_step else cnt_ex
                    lo, hi = wilson_interval(k, cnt)
                    ss = None
                    if metric.startswith("answer"):
                        cb, oc, ss = es.baselines(nm)
                    else:
                        cb = ""             # chain metrics: is the gold CHAIN determined by the input?
                        oc = "" if es.oracle_chain is None else (es.oracle_chain_all if nm == "all"
                                                                 else es.oracle_chain[nm])
                    rows.append({**base, "metric": metric + sfx, "stratum": nm, "n": cnt, "acc": k / max(1, cnt),
                                 "wilson_lo": lo, "wilson_hi": hi, "copy_baseline": cb, "chance": es.chance,
                                 "oracle_ceiling": oc, "single_shift": ss})
        # the single-shift HEURISTIC on the same examples: model-independent, one row per stratum
        for nm, msk in [("all", torch.ones_like(es.strat, dtype=torch.bool))] + \
                       [(nm, es.strat == i) for i, nm in enumerate(es.names)] + p_views:
            cnt = int(msk.sum())
            if cnt == 0:
                continue
            k = int(es.single_hit[msk].sum())
            lo, hi = wilson_interval(k, cnt)
            cb, oc, ss = es.baselines(nm)
            rows.append({**base0, "n_loops": "", "metric": "single_shift" + sfx, "stratum": nm, "n": cnt,
                         "acc": k / cnt, "wilson_lo": lo, "wilson_hi": hi, "copy_baseline": cb,
                         "chance": es.chance, "oracle_ceiling": oc, "single_shift": ss})
    if was_training:
        model.train()
    return rows


@torch.no_grad()
def run_procedural_eval(model, es: "ProceduralEvalSet", arm, cfg, args, device, step, seed, meta):
    was = model.training
    model.eval()
    rows = []
    loop_list = list(args.eval_loops or [args.r]) if arm in LOOPED_ARMS else [None]
    for n_loops in loop_list:
        ex, th, tn = es.score(model, arm, cfg, args, device, n_loops, args.eval_batch)
        st = es.data["stratum"]
        base = {"step": step, "examples_seen": (step + 1) * args.batch, "arm": arm, "seed": seed,
                "lr": args.lr, "eval_vars": "", "ood": 0, "n_loops": "" if n_loops is None else n_loops,
                "train_loops": args.r if arm in LOOPED_ARMS else "", "residual_init": args.residual_init,
                "loop_embed": meta.get("loop_embed", ""), "n_slots": meta.get("n_slots", ""),
                "pos_enc": args.pos_enc, "out_init": args.out_init, "harness": HARNESS_VERSION,
                "params": meta.get("params", "")}
        for i, nm in [(-1, "all")] + list(enumerate(es.names)):
            msk = torch.ones_like(st, dtype=torch.bool) if i < 0 else st == i
            if int(msk.sum()) == 0:
                continue
            for metric, k, cnt in (("task_exact", int(ex[msk].sum()), int(msk.sum())),
                                   ("task_token", int(th[msk].sum()), int(tn[msk].sum()))):
                lo, hi = wilson_interval(k, cnt)
                rows.append({**base, "metric": metric, "stratum": nm, "n": cnt, "acc": k / max(1, cnt),
                             "wilson_lo": lo, "wilson_hi": hi, "copy_baseline": "", "chance": "",
                             "oracle_ceiling": es.oracle_ceiling_all if i < 0 else es.oracle_ceiling[nm]})
    if was:
        model.train()
    return rows


def print_eval_summary(rows: List[dict], eval_sets: dict, train_n: int, r: int) -> None:
    """Every accuracy printed beside its stratum's copy baseline (the floor),
    the single-shift heuristic (v9.2) and the token-only oracle's accuracy on
    the same examples (the ceiling). Hop strata on one line, path-count strata
    on the next; the multi-path set, when scored, on its own lines."""
    hop_names = ["all"] + SCMWorld.stratum_names()

    def cell(x):
        ss = x.get("single_shift")
        return (f"{x['stratum']} {x['acc']:.3f} (copy {x['copy_baseline']:.2f}, "
                + (f"shift {ss:.2f}, " if ss is not None else "")
                + f"oracle {x['oracle_ceiling']:.2f}, n={x['n']})")
    for n in eval_sets:
        for metric in ("answer", "answer_gold_chain", "answer_multipath"):
            sel = [x for x in rows if x["eval_vars"] == n and x["metric"] == metric
                   and x["n_loops"] in ("", r)]
            if not sel:
                continue
            print(f"      [eval] N={n} {metric:<17s} " + "  ".join(
                cell(x) for x in sel if x["stratum"] in hop_names), flush=True)
            by_p = [x for x in sel if x["stratum"] in P_STRATA]
            if by_p:
                print(f"      [eval] N={n} {(metric + ' by P'):<17s} " + "  ".join(cell(x) for x in by_p),
                      flush=True)


EVAL_FIELDS = ["step", "examples_seen", "arm", "seed", "lr", "train_vars", "eval_vars", "ood",
               "edge_order", "hide_order", "n_loops", "train_loops", "train_rebalance", "train_strata",
               "residual_init", "loop_embed", "n_slots", "pos_enc", "out_init", "toy_supervision",
               "harness", "metric", "stratum", "n", "acc", "wilson_lo", "wilson_hi", "copy_baseline",
               "chance", "tokens_per_example", "chain_tokens", "params", "flops_per_example",
               # v9: the task mode, and what a token-only oracle scores on the same examples
               "edge_weights", "oracle_ceiling"]


class EvalLogger:
    """Long-format evaluation CSV: one row per (step, eval world, metric, stratum)."""

    def __init__(self, path: pathlib.Path):
        path = _csv_path_for(path, EVAL_FIELDS)
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists() or path.stat().st_size == 0
        self.fh = open(path, "a", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.fh, fieldnames=EVAL_FIELDS, extrasaction="ignore")
        if new:
            self.w.writeheader()

    def log(self, rows: List[dict]) -> None:
        for r in rows:
            self.w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
        self.fh.flush(); os.fsync(self.fh.fileno())

    def close(self):
        with contextlib.suppress(Exception):
            self.fh.close()


def _toy_metrics(out, batch, strat, world: SCMWorld, device) -> dict:
    """Training-batch answer accuracy (logit at each example's ANS cue; for
    CoT that is with the gold chain teacher-forced) and exit depth at the cue."""
    row = {}
    logits = out["logits"]
    B = logits.shape[0]
    cue = batch["ans_cue"].to(device).clamp(max=logits.shape[1] - 1)
    ar = torch.arange(B, device=device)
    pred = logits[ar, cue].argmax(-1)
    gold = (world.VAL0 + batch["answer"]).to(device)
    correct = (pred == gold).float()
    row["toy_answer_acc"] = f"{float(correct.mean()):.4f}"
    depth = out.get("expected_depth")
    if depth is not None and depth.dim() == 2:
        depth = depth[ar, cue]
    for i, name in enumerate(SCMWorld.stratum_names()):
        m = strat == i
        if bool(m.any()):
            row[f"toy_acc_{name}"] = f"{float(correct[m].mean()):.4f}"
            if depth is not None:
                row[f"depth_{name}"] = f"{float(depth[m].float().mean()):.4f}"
    return row


# ===========================================================================
# CLI
# ===========================================================================
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["toy", "text", *PROCEDURAL], default="toy")
    p.add_argument("--arms", default="grounded,ablated,dense_params,dense_flops",
                   help="comma-separated subset of " + ",".join(ARMS))
    p.add_argument("--seeds", default="0,1,2", help="comma-separated seeds")
    p.add_argument("--preset", default="small", choices=list(PRESETS))

    g = p.add_argument_group("text suite (registered settings)")
    g.add_argument("--data", default="data/train.bin", help="uint16 token file")
    g.add_argument("--tokens", type=int, default=300_000_000)
    g.add_argument("--vocab", type=int, default=8192)
    g.add_argument("--block", type=int, default=1024)
    g.add_argument("--subsample", type=float, default=0.25,
                   help="fraction of token positions used for the per-depth PonderNet loss")

    g = p.add_argument_group("model / optimisation")
    g.add_argument("--r", type=int, default=None,
                   help="core loops during training (default: 4, or 6 for the *_r6 presets)")
    g.add_argument("--loop-embed", choices=["learned", "sinusoidal"], default="learned",
                   help="loop-index embedding. 'learned' (all earlier runs) is an r_max-row "
                        "table and pins inference depth to --r; 'sinusoidal' is fixed + one "
                        "gain and lets --eval-loops exceed --r")
    g.add_argument("--residual-init", choices=["param_depth", "effective_depth", "match"],
                   default="param_depth",
                   help="n_res behind the 1/sqrt(2 n_res) output-projection init. param_depth = "
                        "each arm's own layer count (earlier runs: looped 1/sqrt(16) vs dense_flops "
                        "1/sqrt(48)); effective_depth = blocks actually run (looped prelude+R*core+coda); "
                        "match = that one number for EVERY arm")
    g.add_argument("--d-model", type=int, default=None)
    g.add_argument("--n-core", type=int, default=None)
    g.add_argument("--batch", type=int, default=8)
    g.add_argument("--accum", type=int, default=1)
    g.add_argument("--lr", type=float, default=3e-4)
    g.add_argument("--warmup", type=int, default=500)
    g.add_argument("--weight-decay", type=float, default=0.1)
    g.add_argument("--grad-clip", type=float, default=1.0)
    g.add_argument("--steps", type=int, default=0, help="override the token budget")
    g.add_argument("--memory", action="store_true",
                   help="enable the kill-listed episodic memory (ablation arm)")
    g.add_argument("--causal-supervision", choices=["none", "effect"], default="none",
                   help="'none' keeps strict information parity: every arm trains on the "
                        "same token sequences and nothing else. 'effect' adds oracle "
                        "effect-magnitude supervision to the grounded arm, which the other "
                        "arms structurally cannot receive -- use it for the stage-2 "
                        "grounding run and report that comparison as confounded.")
    g.add_argument("--align-every", type=int, default=500,
                   help="steps between slot-to-variable alignment probes "
                        "(toy task, causal arms only; 0 disables)")
    g.add_argument("--align-batches", type=int, default=8,
                   help="simulator batches accumulated per alignment probe")
    g.add_argument("--pondernet", dest="pondernet", action="store_true", default=True)
    g.add_argument("--no-pondernet", dest="pondernet", action="store_false")

    g = p.add_argument_group("v8: baseline repairs, sweeps and diagnostics")
    g.add_argument("--lr-sweep", default="",
                   help="comma-separated peak LRs (e.g. 1e-4,3e-4,1e-3); every arm x seed runs at each, "
                        "tagged _lr<value>, and logs/results_<task>.md tabulates them per arm and seed")
    g.add_argument("--out-init", choices=["zero", "scaled"], default="zero",
                   help="residual output projections (wo, w2, out_proj) start at exactly 0 (v8 default) "
                        "or at fan-in x 1/sqrt(2 n_res) (all runs <= v7). looped_clean's sandwich-normed "
                        "core is exempt (see LoopedClean)")
    g.add_argument("--pos-enc", choices=["rope", "nope"], default="rope",
                   help="'nope' removes rotary position encoding (causal mask only)")
    g.add_argument("--toy-supervision", choices=["answer", "lm"], default="answer",
                   help="toy loss. 'answer' (v8 default, every arm): CE at the ANS cue only (CoT: chain "
                        "tokens + answer). 'lm': next-token CE over the whole prefix + answer (diagnostic). "
                        "The answer token is never in the input under either")
    g.add_argument("--train-strata", default="",
                   help="restrict the toy TRAINING stream to these strata (e.g. 'hop1' for the dense "
                        "hop-1 diagnostic); evaluation unchanged")
    g.add_argument("--target-acc", type=float, default=0.99,
                   help="steps_to_target records the first eval at which each in-distribution stratum "
                        "reaches this accuracy (summary JSON and results table)")
    g.add_argument("--converge-patience", type=int, default=5,
                   help="stop when train exact-match on the hardest trained stratum (a SEPARATE fixed "
                        "monitor set) gains < --converge-delta over this many evals; --steps is the cap. "
                        "0 = fixed step count (<= v7 behaviour)")
    g.add_argument("--converge-delta", type=float, default=0.005)
    g.add_argument("--converge-min-steps", type=int, default=0,
                   help="never stop as 'flat' before this step (guards early plateaus); "
                        "the ceiling stop (--converge-stop-acc) is unaffected")
    g.add_argument("--converge-n", type=int, default=200, help="monitor-set size (hardest stratum only)")
    g.add_argument("--converge-stop-acc", type=float, default=0.999,
                   help="also stop once the monitor reaches this accuracy")
    g.add_argument("--copy-gate", type=float, default=0.9,
                   help="final nondesc AND self accuracy must reach this or the run is flagged; "
                        "looped_clean / looped_clean_ws / looped_clean_sum / looped_clean_mean runs that fail it "
                        "are reported as FAILED runs")
    g.add_argument("--n-slots", type=int, default=None,
                   help="workspace slot count override (slot-count sweep {1,2,4,8,16}); tagged _S<n>. "
                        "looped_clean_ws uses 8 when this is not given (and is always tagged _S<n>)")
    g.add_argument("--ws-mlp", choices=["slot", "token"], default="slot",
                   help="causal workspace write-MLP placement: 'slot' (default, the <= v7 placement, on every "
                        "(position, slot) state: 8 T S D^2 per visit) or 'token' (on each written value, 8 T D^2)")
    g.add_argument("--n-registers", type=int, default=None,
                   help="dense_registers: number of causal register tokens (default = the slot count)")
    g.add_argument("--dense-layers", type=int, default=0,
                   help="pin the layer count of every dense-architecture arm (0 = auto-size to the "
                        "params/FLOP target); tagged _L<n>")
    g.add_argument("--cot-layout", choices=["compact", "fixed"], default="compact",
                   help="dense_cot sequence layout; 'fixed' is the <= v7 PAD-filled block")
    g.add_argument("--eval-max-draws", type=int, default=2000,
                   help="generator batches (x512) the fixed eval set may draw to fill every stratum "
                        "(<= v7: 400)")
    g.add_argument("--causality-guard", choices=["cpu", "device"], default="cpu",
                   help="where the pre-training causality probe runs (fp32, exact 0.0 required). "
                        "It is always on; a non-causal model is a hard error")
    g.add_argument("--moe-compute", choices=["sparse", "exact"], default="sparse",
                   help="sparse (default, the measured step times): each expert runs on its routed tokens; "
                        "float rounding can then depend on other tokens' routing (~1e-6, bounded by "
                        "--moe-rounding-bound at start-up). exact: every expert on every token, bitwise "
                        "causal, ~3x MoE-layer FFN cost")
    g.add_argument("--moe-rounding-bound", type=float, default=1e-4,
                   help="hard error if the sparse-MoE start-up probe exceeds this |d logit|")
    g.add_argument("--audit", nargs="*", default=None, metavar="CKPT",
                   help="audit checkpoint(s) (any harness version) for answer-token leakage under "
                        "true / corrupted / PAD answer inputs; writes per-stratum Wilson intervals")
    g.add_argument("--audit-out", default="leak_audit.csv")
    g.add_argument("--report", default=None, metavar="LOG_DIR",
                   help="write LOG_DIR/results_<task>.md from the eval CSVs there and exit")

    g = p.add_argument_group("v9.3: run settings from an existing checkpoint")
    g.add_argument("--args-from", default=None, metavar="CKPT",
                   help="take every run setting from this checkpoint's saved arguments, except --arms, "
                        "--seeds, --ckpt-dir, --log-dir and --device; any option given explicitly on this "
                        "command line wins. Prints what was taken. For a new arm with an existing run's flags")

    g = p.add_argument_group("v9.2: per-example rescoring of existing checkpoints (evaluation only)")
    g.add_argument("--rescore", nargs="+", default=None, metavar="CKPT",
                   help="rescore toy checkpoint(s) written by v8 or later: no training. The model is rebuilt "
                        "from the checkpoint's saved arguments; only --eval-vars, --eval-per-stratum, "
                        "--eval-seed, --eval-max-draws, --eval-batch, --eval-loops, --oracle-samples, "
                        "--multipath-per-stratum, --multipath-seed, --device, --rescore-out, "
                        "--rescore-run-log and --no-untrained-control are read from this command line. "
                        "--eval-vars ADDS worlds to the run's own sizes. Writes eval_<tag>.csv, "
                        "examples_<tag>.csv, cells_<tag>.csv, passes_<tag>.csv (clean looped arms), "
                        "rescore_<tag>.json and results_toy.md. Controls (causality, oracle, readout) are "
                         "checked, every file is written, and only then does a failure exit with status 4")
    g.add_argument("--rescore-out", default=None, metavar="DIR",
                   help="output directory of --rescore (default: <checkpoint dir>/../rescore_<harness>, i.e. "
                        "beside the run's checkpoints/ directory, on the same volume)")
    g.add_argument("--rescore-run-log", default=None, metavar="CSV",
                   help="--rescore: the run's own eval_<tag>.csv, read (never written) to check that the "
                        "rescored `answer` rows equal the run's eval at the checkpoint's step. Default: "
                        "looked for in the checkpoint's saved --log-dir and in <run dir>/logs")
    g.add_argument("--eval-multipath", action="store_true",
                   help="training runs: also score the fixed multi-path set (P >= 2 per hop stratum) at "
                        "every eval; rows carry metric answer_multipath / single_shift_multipath")
    g.add_argument("--multipath-per-stratum", type=int, default=MULTIPATH_PER_STRATUM,
                   help="minimum multi-path (P >= 2) examples in each of hop1 / hop2 / hop3plus "
                        "(--rescore: 0 skips the set)")
    g.add_argument("--multipath-seed", type=int, default=MULTIPATH_SEED,
                   help="seed of the fixed multi-path set; independent of --eval-seed and of the training seed")
    g.add_argument("--no-untrained-control", action="store_true",
                   help="--rescore: skip the untrained-model control of the per-pass readout")

    g = p.add_argument_group("v9: identifiable toy task")
    g.add_argument("--edge-weights", choices=list(EDGE_WEIGHT_MODES), default="shown",
                   help="how the SCM's edge weights reach the tokens. shown (default): each edge is the "
                        "triple (VAR_i, VAR_j, WGT_w), K-1 weight tokens added, T grows by --toy-max-edges. "
                        "unit: every weight is 1, v8 token format. hidden: the v8 behaviour (weights "
                        "sampled, not shown) -- unidentifiable, kept only so v8 checkpoints load; training "
                        "on it needs --allow-unidentifiable")
    g.add_argument("--allow-unidentifiable", action="store_true",
                   help="permit training on a task whose token-only oracle scores below 1.0 "
                        "(--edge-weights hidden; dense_cot with --hide-order)")
    g.add_argument("--oracle-samples", type=int, default=64,
                   help="--edge-weights hidden only: weight draws from the prior per example behind the "
                        "Monte Carlo Bayes ceiling printed at every eval")
    g.add_argument("--gate", default="",
                   help="toy sanity gate, e.g. 'hop1:0.99': the final in-distribution answer accuracy of "
                        "every run in this invocation must reach it, else the process exits with status 3 "
                        "(run_plan_v9.md phase 0)")

    g = p.add_argument_group("toy SCM world")
    g.add_argument("--toy-vars", type=int, default=12)
    g.add_argument("--eval-vars", type=int, nargs="*", default=[],
                   help="extra world sizes to evaluate on (e.g. 20); the training size is "
                        "always included. One vocabulary covers the largest. Each size is a "
                        "separate row in eval_<tag>.csv with ood=1")
    g.add_argument("--eval-per-stratum", type=int, default=200,
                   help="minimum examples per hop stratum in the FIXED held-out set "
                        "(oversampled at generation; 0 disables the fixed eval)")
    g.add_argument("--eval-seed", type=int, default=12345,
                   help="seed of the fixed eval set; independent of the training seed so "
                        "every arm and seed is scored on the same examples")
    g.add_argument("--eval-every", type=int, default=500)
    g.add_argument("--eval-batch", type=int, default=256)
    g.add_argument("--train-rebalance", action="store_true",
                   help="toy TRAINING stream rebalanced to ~25%% each of {non-descendant/null, hop1, "
                        "hop2, hop>=3} by rejection sampling (arXiv:2412.04703); evaluation unchanged")
    g.add_argument("--sampler-workers", type=int, default=4,
                   help="processes generating --train-rebalance batches ahead of the step "
                        "(0 = in-process, same stream). The stream is seeded per batch, so "
                        "results do not depend on this value")
    g.add_argument("--sampler-depth", type=int, default=4,
                   help="batches each sampler worker keeps queued")
    g.add_argument("--eval-loops", type=int, nargs="*", default=None,
                   help="loop counts at which looped arms are scored in eval_<tag>.csv (column "
                        "n_loops); default = --r only (--rescore: 1..R). Values above --r need "
                        "--loop-embed sinusoidal. For looped_clean a run of r < R passes scales the "
                        "branch by 1/r; the state after pass r of the R-pass run is --rescore's readout")
    g.add_argument("--edge-order", choices=["shuffled", "topological"], default="shuffled",
                   help="order of the edge-list tokens. 'shuffled' is the behaviour of every "
                        "earlier run; 'topological' sorts by true (src, dst)")
    g.add_argument("--hide-order", action="store_true",
                   help="relabel variables by a random permutation per example so the "
                        "topological order cannot be read off the indices. Applied to all arms")
    g.add_argument("--match-params", action="store_true",
                   help="widen the no-engine (ablated) arm's feed-forward until its parameter "
                        "count reaches the engine arm's, separating 'faster without the engine' "
                        "from 'lighter'")
    g.add_argument("--toy-values", type=int, default=5)
    g.add_argument("--toy-max-edges", type=int, default=24,
                   help="edge count is drawn uniformly from [0, this]; every edge "
                        "is emitted as tokens so the sequence carries the whole graph")

    g = p.add_argument_group("procedural tasks (sudoku / maze / arith)")
    g.add_argument("--arith-digits", type=int, default=4,
                   help="operand width; answer is one digit wider")
    g.add_argument("--maze-size", type=int, default=7,
                   help="grid side (forced odd); walls sit on even indices")
    g.add_argument("--sudoku-size", type=int, default=4, choices=[4, 9])
    g.add_argument("--sudoku-blanks", type=int, default=0,
                   help="max blanks per puzzle (0 = half the cells)")
    g.add_argument("--sudoku-pool", type=int, default=64,
                   help="base puzzles generated once, then re-drawn under a fresh "
                        "validity- and uniqueness-preserving symmetry each batch. "
                        "9x9 from scratch runs at ~5 puzzles/s and would starve the "
                        "GPU; the pool gives ~615/s. 0 = always generate from scratch")

    g = p.add_argument_group("runtime")
    g.add_argument("--device", default="auto")
    g.add_argument("--bf16", dest="bf16", action="store_true", default=True)
    g.add_argument("--no-bf16", dest="bf16", action="store_false")
    g.add_argument("--compile", dest="compile", action="store_true", default=True)
    g.add_argument("--no-compile", dest="compile", action="store_false")
    g.add_argument("--attn", choices=["sdpa", "explicit"], default="sdpa")
    g.add_argument("--deterministic", action="store_true")
    g.add_argument("--ckpt-minutes", type=float, default=20.0)
    g.add_argument("--ckpt-dir", default="checkpoints")
    g.add_argument("--log-dir", default="logs")
    g.add_argument("--log-every", type=int, default=10)
    g.add_argument("--resume", choices=["auto", "never"], default="auto")
    g.add_argument("--smoke", action="store_true",
                   help="20 steps on CPU at tiny scale, then resume once and exit")
    return p


def apply_smoke_defaults(args) -> None:
    args.device = "cpu"
    if args.preset not in ("tiny", "tiny_r6"):
        args.preset = "tiny"
    args.steps = 20
    args.batch = 2
    args.block = 64
    args.d_model = 64
    args.n_core = 2
    if args.r is None and args.preset != "tiny_r6":
        args.r = 2                                  # tiny_r6 keeps its preset depth (6)
    args.warmup = 2
    args.log_every = 5
    args.bf16 = False
    args.compile = False
    args.vocab = 256
    args.ckpt_minutes = 1e9          # only the final forced checkpoint
    args.toy_vars = 6
    args.toy_max_edges = 6
    args.eval_vars = [8]
    args.eval_per_stratum = 8
    args.eval_every = 5
    args.eval_batch = 64
    args.arith_digits = 3
    args.maze_size = 5
    args.sudoku_size = 4
    args.sudoku_pool = 8
    args.align_every = 5
    args.align_batches = 8
    args.converge_n = 8
    if args.ckpt_dir == "checkpoints":
        args.ckpt_dir = "checkpoints_smoke"
    if args.log_dir == "logs":
        args.log_dir = "logs_smoke"
    if args.task == "text":
        args.data = "data/smoke_train.bin"
        pathlib.Path("data").mkdir(exist_ok=True)
        if not pathlib.Path(args.data).exists():
            write_synthetic_bin(args.data, 200_000, args.vocab)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.harness_version = HARNESS_VERSION
    if args.report:
        for task in ("toy", *PROCEDURAL):
            p = write_report(args.report, task)
            if p:
                print(f"wrote {p}")
        return 0
    if args.audit is not None:
        dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                           else ("cpu" if args.device == "auto" else args.device))
        rows = []
        for c in args.audit:
            print(f"\n== audit {c}")
            rows += audit_checkpoint(c, dev, batch=args.eval_batch)
        if rows:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with open(args.audit_out, "w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=keys)
                wr.writeheader()
                wr.writerows(rows)
            print(f"\nwrote {args.audit_out} ({len(rows)} rows)")
        return 0
    if args.rescore is not None:
        dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                           else ("cpu" if args.device == "auto" else args.device))
        if dev.type == "cuda":
            # the numerics of a training run's own evals (set below for every cuda run)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        cli = explicit_cli(argv)
        failed = []
        for c in args.rescore:
            print(f"\n== rescore {c}", flush=True)
            try:
                rescore_checkpoint(c, dev, cli, out_dir=args.rescore_out, run_log=args.rescore_run_log)
            except SystemExit as e:                       # the next checkpoint is still rescored
                failed.append((c, str(e)))
                print(f"  WARNING: {e}", flush=True)
        if failed:
            print(f"\n[rescore] {len(failed)} of {len(args.rescore)} checkpoint(s) failed a control or were "
                  f"refused; exit status {RESCORE_CONTROL_EXIT}:", flush=True)
            for c, msg in failed:
                print(f"  WARNING: {c}: {msg}", flush=True)
            return RESCORE_CONTROL_EXIT
        return 0
    if getattr(args, "args_from", None):
        apply_args_from(args, explicit_cli(argv), args.args_from)
        args.harness_version = HARNESS_VERSION
    if args.smoke:
        apply_smoke_defaults(args)
    check_identifiability_flags(args, [a.strip() for a in args.arms.split(",")])
    if args.gate:
        if args.task != "toy":
            sys.exit("--gate is defined for --task toy")
        for item in args.gate.split(","):
            st, _, thr = item.partition(":")
            try:
                ok = st in SCMWorld.stratum_names() + ["all"] and 0.0 < float(thr) <= 1.0
            except ValueError:
                ok = False
            if not ok:
                sys.exit(f"--gate {item!r}: expected <stratum>:<accuracy> with a stratum from "
                         f"{SCMWorld.stratum_names() + ['all']}")
    if args.r is None:
        args.r = PRESET_DEFAULT_R.get(args.preset, 4)
    if args.eval_loops and max(args.eval_loops) > args.r and args.loop_embed == "learned":
        raise SystemExit(f"--eval-loops {args.eval_loops} exceeds --r {args.r}: a learned loop-index "
                         f"table has only {args.r} rows; use --loop-embed sinusoidal")

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        if args.bf16 or args.compile:
            print("[info] CPU device: disabling bf16 autocast and torch.compile", flush=True)
        args.bf16 = False
        args.compile = False

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    bad = [a for a in arms if a not in ARMS]
    if bad:
        sys.exit(f"unknown arm(s) {bad}; choose from {ARMS}")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    if args.task == "text" and not pathlib.Path(args.data).exists():
        sys.exit(f"--data {args.data} not found. Produce a uint16 token file first "
                 f"(nanoGPT-style .bin) or run with --smoke.")

    print(f"device={device} task={args.task} arms={arms} seeds={seeds} "
          f"bf16={args.bf16} compile={args.compile} attn={args.attn}", flush=True)

    lrs = [float(x) for x in args.lr_sweep.split(",") if x.strip()] if args.lr_sweep else [args.lr]
    args._lr_in_tag = bool(args.lr_sweep)
    if args.train_strata:
        bad_s = [s for s in args.train_strata.split(",") if s and s not in SCMWorld.stratum_names()]
        if bad_s:
            sys.exit(f"--train-strata {bad_s}: choose from {SCMWorld.stratum_names()}")

    results = []
    for arm in arms:
        for lr in lrs:
            args.lr = lr
            for seed in seeds:
                if args.smoke and args.resume == "auto":
                    # 20 steps total, split so the second pass genuinely RESUMES and
                    # continues rather than resuming into a no-op
                    total = args.steps
                    args.steps = total // 2
                    results.append(run_one(args, arm, seed, device))
                    print(f"  [smoke] resuming to continue {args.steps} -> {total}", flush=True)
                    args.steps = total
                    results.append(run_one(args, arm, seed, device))
                else:
                    results.append(run_one(args, arm, seed, device))

    pathlib.Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    summary = pathlib.Path(args.log_dir) / f"summary_{args.task}.json"
    prev = []
    if summary.exists():
        with contextlib.suppress(Exception):
            prev = json.loads(summary.read_text())
    summary.write_text(json.dumps(prev + results, indent=2, default=str))
    print(f"\nwrote {summary}")
    for r in results:
        print(f"  {r['arm']:<15} lr {r.get('lr', ''):<8g} seed {r['seed']}  steps {r['steps_done']:>6}  "
              f"examples {r.get('examples_seen', 0):>11,}  params {r['params']:>12,}  {r['exit']}"
              + (f"  copy-gate {r['gate_copy']}" if "gate_copy" in r else "")
              + (f"  cot {'valid' if r['cot_valid'] else 'INVALID'}" if "cot_valid" in r else "")
              + (f"  to-{r['target_acc']:g}: {r['steps_to_target']}" if r.get("steps_to_target") else "")
              + (f"  gate {r['gate_run']}" if "gate_run" in r else ""))
    rp = write_report(args.log_dir, args.task)
    if rp:
        print(f"wrote {rp}")
    if args.gate:
        failed = [r.get("tag", r["arm"]) for r in results if r.get("gate_run") != "pass"]
        if failed:
            print(f"\n[gate] --gate {args.gate} NOT met by {failed}. Stop here and diagnose; "
                  f"launch nothing further (run_plan_v9.md phase 0).", flush=True)
            return 3
        print(f"\n[gate] --gate {args.gate} met by every run.", flush=True)
    return 0


# ===========================================================================
# v8: --audit (ported from leak_audit.py) and --report
# ===========================================================================
@torch.no_grad()
def audit_checkpoint(path: str, device, batch: int = 256, seed: int = 0) -> List[dict]:
    """Does a trained toy checkpoint read the answer token it is scored on?

    The checkpoint is rebuilt exactly as it was trained -- pre-v8 checkpoints
    with the NON-causal workspace and pooled halting (the only place that may
    build them) -- and scored on its own fixed eval sets (its --eval-seed,
    --eval-per-stratum and, for pre-v8, the 400-batch draw budget, so the
    examples are the ones its run reported). Inputs, all carrying the FULL
    sequence through the answer token (the <= v7 scoring protocol):
        true      unchanged
        corrupt   answer token replaced by a different, uniformly drawn value
        pad       answer token replaced by PAD
    plus `trunc`, the v8 protocol (input ends at the ANS cue). A causal model
    gives identical predictions under all four; a leaking one shows
    acc_corrupt << acc_true with follow_corrupt ~ acc_true.
    dense_cot is audited on the gold-chain protocol (its only teacher-forced read)."""
    state = torch.load(path, map_location=device, weights_only=False)
    defaults = vars(build_parser().parse_args([]))
    a = argparse.Namespace(**{**defaults, **state["args"]})
    if "edge_weights" not in state["args"]:
        a.edge_weights = "hidden"          # v8 and earlier: weights sampled, never in the tokens
    legacy = is_legacy(a)
    made_by = "pre-v8" if legacy else getattr(a, "harness_version", HARNESS_VERSION)
    if legacy:
        a.cot_layout, a.eval_max_draws, a.pos_enc = "fixed", 400, "rope"
    arm = state["arm"]
    if state.get("task", "toy") != "toy":
        print(f"  {path}: task {state.get('task')} -- the answer-token audit is defined for the toy task")
        return []
    eval_sizes = sorted({a.toy_vars, *a.eval_vars})
    fmt = dict(edge_order=a.edge_order, hide_order=a.hide_order, cot=(arm == "dense_cot"),
               vocab_vars=max(eval_sizes), cot_layout=getattr(a, "cot_layout", "compact"),
               edge_weights=a.edge_weights)
    ew = {n: SCMWorld(n, a.toy_values, int(round(a.toy_max_edges * (n / a.toy_vars))), **fmt)
          for n in eval_sizes}
    world = ew[a.toy_vars]
    cfg = build_config(a, world, max_seq_len=max(w.seq_len for w in ew.values()))
    model, _ = build_model(arm, cfg, a, device, legacy=legacy)
    model.load_state_dict(state["model"])
    model.eval()
    interv = None
    if state.get("interv") is not None:
        interv = InterventionEncoder(cfg.causal.n_vars, a.toy_values, cfg.causal.d_var).to(device)
        interv.load_state_dict(state["interv"])
        interv.eval()
    pr = causality_probe(model, arm, world, "toy", cfg, a, interv, randomize=False)
    print(f"  {arm} ({made_by}, edge weights {a.edge_weights}) causality probe: max |d logit| "
          f"{pr['max_dlogit']:.3e} -> {'causal' if pr['causal'] else 'READS FUTURE TOKENS'}", flush=True)
    gen = torch.Generator().manual_seed(seed)
    rows = []

    def cue_pred(w, x, cue):
        o = model(x, **fwd_kwargs(arm, w, x, cfg, a, interv))
        lg = o["logits"][torch.arange(x.shape[0], device=x.device), cue]
        return (lg.argmax(-1) - w.VAL0).clamp(0, w.K - 1)

    for n, w in ew.items():
        es = StratifiedEvalSet(w, n_per=a.eval_per_stratum, seed=a.eval_seed,
                               max_draws=getattr(a, "eval_max_draws", 400), legacy_early_stop=legacy,
                               oracle_samples=getattr(a, "oracle_samples", 64))
        res = {k: [] for k in ("true", "corrupt", "follow", "pad", "trunc", "strat")}
        for b, st in es.batches(batch, device):
            ids, ans, cue = b["input_ids"], b["answer"], b["ans_cue"]
            ar = torch.arange(ids.shape[0], device=device)
            apos = cue + 1
            wrong = ((ans.cpu() + 1 + torch.randint(0, w.K - 1, ans.shape, generator=gen)) % w.K).to(device)
            x_c = ids.clone(); x_c[ar, apos] = w.VAL0 + wrong
            x_p = ids.clone(); x_p[ar, apos] = w.PAD
            p_t, p_c, p_p = cue_pred(w, ids, cue), cue_pred(w, x_c, cue), cue_pred(w, x_p, cue)
            x_tr = w.model_input(ids, cue)
            p_tr = cue_pred(w, x_tr, cue.clamp(max=x_tr.shape[1] - 1))
            res["true"].append((p_t == ans).cpu()); res["corrupt"].append((p_c == ans).cpu())
            res["follow"].append((p_c == wrong).cpu()); res["pad"].append((p_p == ans).cpu())
            res["trunc"].append((p_tr == ans).cpu()); res["strat"].append(st.cpu())
        r = {k: torch.cat(v) for k, v in res.items()}
        for i, nm in enumerate(["all"] + es.names):
            m = torch.ones_like(r["strat"], dtype=torch.bool) if nm == "all" else (r["strat"] == i - 1)
            cnt = int(m.sum())
            if cnt == 0:
                continue
            row = {"ckpt": os.path.basename(path), "arm": arm, "harness": made_by,
                   "edge_weights": a.edge_weights,
                   "seed": state.get("seed"), "step": state.get("step"), "eval_vars": n, "stratum": nm,
                   "n": cnt, "copy_baseline": (round(float(np.nanmean(list(es.copy_baseline.values()))), 4)
                                               if nm == "all" else round(es.copy_baseline[nm], 4)),
                   # what a token-only oracle scores on these examples: 1.0 when the
                   # task is identifiable, the Bayes ceiling when the weights are hidden
                   "oracle_ceiling": round(es.oracle_ceiling_all if nm == "all" else es.oracle_ceiling[nm], 4),
                   "chance": round(es.chance, 4), "causal_probe_dlogit": pr["max_dlogit"]}
            for key in ("true", "corrupt", "follow", "pad", "trunc"):
                k = int(r[key][m].sum())
                lo, hi = wilson_interval(k, cnt)
                col = "follow_corrupt" if key == "follow" else f"acc_{key}"
                row[col] = round(k / cnt, 4)
                row[f"{col}_wilson_lo"] = round(lo, 4)
                row[f"{col}_wilson_hi"] = round(hi, 4)
            rows.append(row)
            print(f"  N={n:<3d} {nm:9s} n={cnt:<5d} true {row['acc_true']:.3f}  corrupt {row['acc_corrupt']:.3f}"
                  f"  follows-corrupt {row['follow_corrupt']:.3f}  pad {row['acc_pad']:.3f}"
                  f"  trunc {row['acc_trunc']:.3f}  (copy {row['copy_baseline']:.2f}, "
                  f"oracle ceiling {row['oracle_ceiling']:.2f})", flush=True)
    return rows


# ===========================================================================
# v9.2: --rescore. Evaluation only; per-example scoring of an existing checkpoint.
# ===========================================================================
RESCORE_OVERRIDES = ("eval_vars", "eval_per_stratum", "eval_seed", "eval_max_draws", "eval_batch",
                     "eval_loops", "oracle_samples", "multipath_per_stratum", "multipath_seed",
                     "no_untrained_control")
RESCORE_OWN_FLAGS = ("rescore", "rescore_out", "rescore_run_log", "device")
READOUT_STRICT_BOUND = 1e-4            # |pass-R readout logits - eager fp32 model logits|
READOUT_RELAXED_BOUND = 1e-2           # allowed only with last_pass_equals_model_answer == 1.0
READOUT_ROUNDING_BOUND = READOUT_STRICT_BOUND      # v9.2 name, kept for callers
RESCORE_CONTROL_EXIT = 4               # process exit status when a --rescore control failed


@contextlib.contextmanager
def strict_fp32(device):
    """fp32 with no autocast and no TF32 matmuls (restored on exit)."""
    tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    ac = torch.autocast(device_type=device.type, enabled=False) if device.type == "cuda" \
        else contextlib.nullcontext()
    try:
        with ac:
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32


def readout_control(dlogit: float, equals_model: float) -> Tuple[bool, str]:
    """The per-pass readout control: is the last pass the model?"""
    if dlogit <= READOUT_STRICT_BOUND:
        return True, f"pass: |d logit| {dlogit:.1e} <= {READOUT_STRICT_BOUND:g}"
    if dlogit <= READOUT_RELAXED_BOUND and equals_model == 1.0:
        return True, (f"pass (relaxed): |d logit| {dlogit:.1e} > {READOUT_STRICT_BOUND:g} but <= "
                      f"{READOUT_RELAXED_BOUND:g}, and the last-pass readout gives the model's answer on "
                      f"every example")
    return False, (f"FAIL: |d logit| {dlogit:.1e}, last-pass readout = model answer on {equals_model:.4f} "
                   f"(need <= {READOUT_STRICT_BOUND:g}, or <= {READOUT_RELAXED_BOUND:g} with 1.0)")


ARGS_FROM_SKIP = ("arms", "seeds", "ckpt_dir", "log_dir", "device", "args_from", "harness_version", "smoke",
                  "rescore", "rescore_out", "rescore_run_log", "report", "audit", "audit_out")


def apply_args_from(args, cli: dict, path: str) -> dict:
    """--args-from: set every option the checkpoint saved (its run's argument
    namespace, after the harness resolved defaults such as --r) on `args`,
    except ARGS_FROM_SKIP and options explicitly given (`cli`)."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    saved = dict(state.get("args") or {})
    del state
    if not saved:
        raise SystemExit(f"[args-from] {path}: no saved arguments in this checkpoint")
    dests = {a.dest for a in build_parser()._actions}
    taken, explicit, unknown = {}, {}, []
    for k, v in saved.items():
        if k.startswith("_") or k in ARGS_FROM_SKIP:
            continue
        if k not in dests:
            unknown.append(k)
            continue
        if k in cli:
            explicit[k] = cli[k]
            continue
        setattr(args, k, v)
        taken[k] = v
    rec = {"checkpoint": str(path), "written_by_harness": saved.get("harness_version"), "taken": taken,
           "explicit_on_command_line": explicit, "not_taken": list(ARGS_FROM_SKIP),
           "saved_but_unknown_to_this_harness": unknown}
    print(f"[args-from] {path} (written by harness {saved.get('harness_version')}): {len(taken)} options taken: "
          + json.dumps(taken, default=str, sort_keys=True), flush=True)
    print(f"[args-from] explicit on this command line (kept): {json.dumps(explicit, default=str, sort_keys=True)}; "
          f"never taken: {list(ARGS_FROM_SKIP)}" + (f"; saved but unknown here: {unknown}" if unknown else ""),
          flush=True)
    return rec


def explicit_cli(argv=None) -> dict:
    """The options actually PRESENT on the command line. argparse cannot tell a
    default from an explicit value, and --rescore must take everything it was
    not explicitly given from the checkpoint."""
    p = build_parser()
    for act in p._actions:
        if act.dest != "help":
            act.default = argparse.SUPPRESS
    return vars(p.parse_args(argv))


def _write_csv(path: pathlib.Path, rows: List[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def _stratum_views(es) -> List[Tuple[str, torch.Tensor]]:
    """all, hop strata, path-count strata, longest-path strata of a fixed set."""
    L = es.path["L"]
    views = [("all", torch.ones_like(es.strat, dtype=torch.bool))]
    views += [(nm, es.strat == i) for i, nm in enumerate(es.names)]
    views += [(nm, es.pstrat == i) for i, nm in enumerate(es.pnames)]
    views += [(nm, (L == i) if i < len(L_STRATA) - 1 else (L >= i)) for i, nm in enumerate(L_STRATA)]
    return [(nm, m) for nm, m in views if bool(m.any())]


@torch.no_grad()
def pass_readouts(model, es, arm: str, cfg, args, device, interv=None) -> dict:
    """Per-pass readout of a clean looped arm on a fixed set: the state after
    each pass of the ordinary R-pass forward, through coda + final norm + head,
    read at the ANS cue. -> answers (R, n): argmax over the K VALUE tokens;
    is_value (R, n): whether the full-vocabulary argmax is a value token;
    final (n,): the model's own answer from a SEPARATE eager forward without
    the readout (the scoring rule of every eval: full-vocabulary argmax,
    clamped to the value range);
    last_rule (n,): the last-pass readout read with that same rule;
    last_pass_dlogit: max |pass-R readout logits - reference logits|.
    v9.2.1: both forwards run under strict_fp32 (no autocast, no TF32). The
    readout recomputes coda + norm + head on (B, D) instead of (B, T, D), so
    the difference is kernel rounding; see readout_control for the bounds."""
    w = es.world
    ans, isval, final, last_rule, dmax = [], [], [], [], 0.0
    with strict_fp32(device):
        for b, _ in es.batches(args.eval_batch, device):
            x = w.model_input(b["input_ids"], b["ans_cue"])
            cue = b["ans_cue"].clamp(max=x.shape[1] - 1)
            kw = fwd_kwargs(arm, w, x, cfg, args, interv)
            out = model(x, **kw, pass_readout_pos=cue)
            pl = out["pass_logits"].float()                               # (R, B, V)
            ref = model(x, **kw)["logits"][torch.arange(x.shape[0], device=x.device), cue].float()
            dmax = max(dmax, float((pl[-1] - ref).abs().max()))
            ans.append(pl[..., w.VAL0:w.VAL0 + w.K].argmax(-1).cpu())
            top = pl.argmax(-1)
            isval.append(((top >= w.VAL0) & (top < w.VAL0 + w.K)).cpu())
            final.append((ref.argmax(-1) - w.VAL0).clamp(0, w.K - 1).cpu())
            last_rule.append((top[-1] - w.VAL0).clamp(0, w.K - 1).cpu())
    return {"answers": torch.cat(ans, 1), "is_value": torch.cat(isval, 1), "final": torch.cat(final),
            "last_rule": torch.cat(last_rule), "last_pass_dlogit": dmax}


def _pass_rows(base: dict, es, rd: dict) -> List[dict]:
    """Agreement of each pass's readout with each target, per stratum."""
    targets = {"answer": es.data["answer"], "single_shift": es.path["single"], "copy": es.path["copy"],
               "model_final": rd["final"]}
    if es.world.edge_weights != "hidden":
        for k in range(1, PATH_K_MAX + 1):
            targets[f"paths_le_{k}"] = es.path["trunc"][:, k - 1]
    rows = []
    views = _stratum_views(es)
    for r in range(rd["answers"].shape[0]):
        for tname, tgt in targets.items():
            hit = rd["answers"][r] == tgt
            for nm, m in views:
                n = int(m.sum())
                k = int(hit[m].sum())
                lo, hi = wilson_interval(k, n)
                rows.append({**base, "pass": r + 1, "target": tname, "stratum": nm, "n": n, "agree": k / n,
                             "wilson_lo": lo, "wilson_hi": hi,
                             "value_token_share": float(rd["is_value"][r][m].float().mean())})
    return rows


def _cell_rows(base: dict, es, pred: torch.Tensor) -> List[dict]:
    """Error decomposition: hop stratum x path-count stratum x (delta = 0 or
    not). For the wrong answers of a cell: the share equal to the single-shift
    answer and to the copy answer (an answer can equal both)."""
    ans, single, copy = es.data["answer"], es.path["single"], es.path["copy"]
    d0 = es.path["delta"] == 0
    rows = []
    for hi, hn in [(-1, "all")] + list(enumerate(es.names)):
        for pi, pn in [(-1, "all")] + list(enumerate(es.pnames)):
            for dz, dn in ((None, "all"), (True, "delta=0"), (False, "delta!=0")):
                m = torch.ones_like(d0)
                if hi >= 0:
                    m = m & (es.strat == hi)
                if pi >= 0:
                    m = m & (es.pstrat == pi)
                if dz is not None:
                    m = m & (d0 == dz)
                n = int(m.sum())
                if n == 0:
                    continue
                ok = pred[m] == ans[m]
                k, nw = int(ok.sum()), int((~ok).sum())
                lo, hi_ = wilson_interval(k, n)
                rows.append({**base, "hop_stratum": hn, "P_stratum": pn, "L_stratum": "all", "delta": dn,
                             "n": n, "acc": k / n,
                             "wilson_lo": lo, "wilson_hi": hi_,
                             "single_shift_acc": float((single[m] == ans[m]).float().mean()),
                             "copy_acc": float((copy[m] == ans[m]).float().mean()),
                             "n_wrong": nw,
                             "wrong_eq_single_shift": float((pred[m][~ok] == single[m][~ok]).float().mean()) if nw else "",
                             "wrong_eq_copy": float((pred[m][~ok] == copy[m][~ok]).float().mean()) if nw else "",
                             "mean_L": float(es.path["L"][m].float().mean()),
                             "mean_P": float(es.path["P"][m].float().mean())})
    # v9.3: longest-path strata (all hops, all P) x delta
    Lp = es.path["L"]
    for li, ln in enumerate(L_STRATA):
        lm = (Lp == li) if li < len(L_STRATA) - 1 else (Lp >= li)
        for dz, dn in ((None, "all"), (True, "delta=0"), (False, "delta!=0")):
            m = lm if dz is None else lm & (d0 == dz)
            n = int(m.sum())
            if n == 0:
                continue
            ok = pred[m] == ans[m]
            k, nw = int(ok.sum()), int((~ok).sum())
            lo, hi_ = wilson_interval(k, n)
            rows.append({**base, "hop_stratum": "all", "P_stratum": "all", "L_stratum": ln, "delta": dn,
                         "n": n, "acc": k / n, "wilson_lo": lo, "wilson_hi": hi_,
                         "single_shift_acc": float((single[m] == ans[m]).float().mean()),
                         "copy_acc": float((copy[m] == ans[m]).float().mean()),
                         "n_wrong": nw,
                         "wrong_eq_single_shift": float((pred[m][~ok] == single[m][~ok]).float().mean()) if nw else "",
                         "wrong_eq_copy": float((pred[m][~ok] == copy[m][~ok]).float().mean()) if nw else "",
                         "mean_L": float(Lp[m].float().mean()), "mean_P": float(es.path["P"][m].float().mean())})
    return rows


HEADLINE_CELLS = (("P>=3", "delta!=0"), ("L>=5", "delta!=0"), ("P>=3", "all"), ("L>=5", "all"))


def _headline_cells(cells: List[dict]) -> dict:
    """The cells of run_plan_v9.md phase D2: P>=3 and L>=5 (all hops), delta != 0
    and all, with Wilson intervals."""
    out = {}
    for which, dn in HEADLINE_CELLS:
        key = "P_stratum" if which.startswith("P") else "L_stratum"
        other = "L_stratum" if key == "P_stratum" else "P_stratum"
        r = next((c for c in cells if c[key] == which and c[other] == "all" and c["hop_stratum"] == "all"
                  and c["delta"] == dn), None)
        if r is not None:
            out[f"{which},{dn}"] = {"n": r["n"], "correct": round(r["acc"] * r["n"]), "acc": r["acc"],
                                    "wilson_lo": r["wilson_lo"], "wilson_hi": r["wilson_hi"],
                                    "single_shift_acc": r["single_shift_acc"], "copy_acc": r["copy_acc"]}
    return out


@torch.no_grad()
def _run_eval_check(rows: List[dict], run_csv: pathlib.Path, step: int) -> dict:
    """Compare the rescored `answer` rows with the RUN'S OWN eval rows at the
    checkpoint's step (read-only). Rows are matched on (eval_vars, n_loops,
    metric, stratum); only rows the run wrote are compared."""
    with open(run_csv, newline="", encoding="utf-8") as fh:
        theirs = [r for r in csv.DictReader(fh) if r.get("step") == str(step) and r.get("metric") == "answer"]
    mine = {(str(r["eval_vars"]), str(r["n_loops"]), r["metric"], r["stratum"]): r for r in rows}
    cmp, diff = 0, []
    for r in theirs:
        m = mine.get((r["eval_vars"], r["n_loops"], r["metric"], r["stratum"]))
        if m is None:
            continue
        cmp += 1
        if int(r["n"]) != int(m["n"]) or abs(float(r["acc"]) - float(m["acc"])) > 5e-5:
            diff.append({"eval_vars": r["eval_vars"], "n_loops": r["n_loops"], "stratum": r["stratum"],
                         "run_n": int(r["n"]), "run_acc": float(r["acc"]), "rescore_n": int(m["n"]),
                         "rescore_acc": round(float(m["acc"]), 4),
                         "examples_differing": round(abs(float(r["acc"]) - float(m["acc"])) * int(m["n"]), 1)})
    return {"run_log": str(run_csv), "step": step, "rows_in_run_log_at_step": len(theirs), "rows_compared": cmp,
            "rows_identical": cmp - len(diff), "differences": diff}


@torch.no_grad()
def rescore_checkpoint(path: str, device, cli: Optional[dict] = None, out_dir: Optional[str] = None,
                       run_log: Optional[str] = None) -> dict:
    """--rescore: load a toy checkpoint and EVALUATE it; nothing is trained and
    neither the checkpoint nor its run directory is written to.

    The model, the task format and the vocabulary are rebuilt from the
    checkpoint's saved arguments. `cli` (the options explicitly given on the
    command line) may override RESCORE_OVERRIDES only. Scored:
      * the run's own fixed sets (same --eval-seed / --eval-per-stratum), so
        the `answer` rows on the hop strata reproduce the run's final eval;
      * any further --eval-vars world that fits the checkpoint's vocabulary. A SMALLER
        world (--eval-vars 8 for a model trained at 12) uses only trained
        variable tokens while every positional offset differs from training;
      * the fixed multi-path set at the training size;
      * clean looped arms: every --eval-loops count (default 1..R; a run of r
        passes with the branch scaled by 1/r) and the per-pass readout of the
        R-pass forward, for the checkpoint and for an untrained model of the
        same architecture (the control: its readout must sit at the baselines).
    Guards as in training: the causality probe must return exactly 0.0 and the
    token-only oracle must score 1.0 on every set (shown / unit).
    Reproduction check: when the run's own eval_<tag>.csv is found (`run_log`,
    else the checkpoint's saved --log-dir, else <run dir>/logs; read only) and
    the eval seed and size are the run's, the rescored `answer` rows are
    compared with the run's rows at the checkpoint's step and the outcome is
    printed and stored. On a GPU a run evaluates the COMPILED model and
    --rescore the eager one, so a difference of an example or two on a stratum
    can be numerical; anything larger means the checkpoint is not the one
    behind those rows."""
    t_start = time.time()
    cli = dict(cli or {})
    state = torch.load(path, map_location=device, weights_only=False)
    if state.get("task", "toy") != "toy":
        raise SystemExit(f"[rescore] {path}: task {state.get('task')!r}; --rescore is defined for the toy task")
    saved = dict(state["args"])
    defaults = vars(build_parser().parse_args([]))
    a = argparse.Namespace(**{**defaults, **saved})
    if "edge_weights" not in saved:
        a.edge_weights = "hidden"          # v8: weights sampled, never in the tokens
    if is_legacy(a):
        raise SystemExit(f"[rescore] {path} was written by a pre-v8 harness (non-causal workspace). "
                         f"Use --audit for those.")
    ignored = sorted(k for k in cli if k not in RESCORE_OVERRIDES + RESCORE_OWN_FLAGS)
    if ignored:
        print(f"  [rescore] ignored command-line options (the checkpoint's own values are used): {ignored}",
              flush=True)
    for k in RESCORE_OVERRIDES:
        if k in cli:
            setattr(a, k, cli[k])
    arm, seed, step = state["arm"], state.get("seed"), int(state["step"])
    made_by = saved.get("harness_version", "?")

    # ---- the checkpoint's own world sizes fix the vocabulary and the position table
    orig_sizes = sorted({saved["toy_vars"], *saved.get("eval_vars", [])})
    vocab_vars = max(orig_sizes)
    fmt = dict(edge_order=a.edge_order, hide_order=a.hide_order, cot=(arm == "dense_cot"),
               vocab_vars=vocab_vars, cot_layout=getattr(a, "cot_layout", "compact"),
               edge_weights=a.edge_weights)

    def mk(n):
        return SCMWorld(n, a.toy_values, int(round(a.toy_max_edges * (n / a.toy_vars))), **fmt)
    world = mk(a.toy_vars)
    a_build = argparse.Namespace(**{**vars(a), "eval_vars": list(saved.get("eval_vars", []))})
    cfg = build_config(a_build, world, max_seq_len=max(mk(n).seq_len for n in orig_sizes))
    # the run's own sizes are always scored; --eval-vars ADDS worlds
    eval_sizes = sorted({*orig_sizes, *a.eval_vars})
    too_big = [n for n in eval_sizes if n > vocab_vars]
    if too_big:
        raise SystemExit(f"[rescore] --eval-vars {too_big}: the checkpoint's vocabulary has {vocab_vars} variable "
                         f"tokens (it was trained with --toy-vars {saved['toy_vars']} --eval-vars "
                         f"{saved.get('eval_vars', [])}). A larger world needs tokens the model does not have; "
                         f"sizes up to {vocab_vars} can be rescored.")
    worlds = {n: mk(n) for n in eval_sizes}
    assert max(w.seq_len for w in worlds.values()) <= cfg.backbone.max_seq_len

    model, meta = build_model(arm, cfg, a, device)
    model.load_state_dict(state["model"])
    model.eval()
    interv = None
    if state.get("interv") is not None:
        interv = InterventionEncoder(cfg.causal.n_vars, a.toy_values, cfg.causal.d_var).to(device)
        interv.load_state_dict(state["interv"])
        interv.eval()
    meta = {**(state.get("meta") or {}), **meta}
    if arm in LOOPED_ARMS:
        if "eval_loops" not in cli or not a.eval_loops:
            a.eval_loops = list(range(1, a.r + 1))
        if a.r not in a.eval_loops:
            a.eval_loops = sorted({*a.eval_loops, a.r})        # the trained depth is always scored
        if max(a.eval_loops) > a.r and a.loop_embed == "learned":
            raise SystemExit(f"[rescore] --eval-loops {a.eval_loops} exceeds the checkpoint's --r {a.r}: its "
                             f"learned loop-index table has {a.r} rows")
    stem = pathlib.Path(path).stem
    tag = stem[:-len("_latest")] if stem.endswith("_latest") else stem
    out = pathlib.Path(out_dir) if out_dir else pathlib.Path(path).resolve().parent.parent / f"rescore_{HARNESS_VERSION}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"  [rescore] {arm} seed {seed} step {step} (written by harness {made_by}; edge weights "
          f"{a.edge_weights}; trained at N={saved['toy_vars']}, vocabulary for N<={vocab_vars}"
          + (f"; R={a.r}" if arm in LOOPED_ARMS else "") + f") | params {meta['params']:,} | device {device}",
          flush=True)
    print(f"  [rescore] the run's command-line arguments, as saved in the checkpoint: "
          + json.dumps({k: v for k, v in saved.items() if not k.startswith("_")}, default=str, sort_keys=True),
          flush=True)

    pr = causality_probe(model, arm, world, "toy", cfg, a, interv, randomize=False)
    print(f"  [causal] {arm}: max |d logit| at positions <= p after perturbing tokens > p = "
          f"{pr['max_dlogit']:.3e}" + ("  OK" if pr["causal"] else "  NON-CAUSAL"), flush=True)
    failures: List[str] = []           # v9.2.1: controls are reported after every file is written
    if not pr["causal"]:
        failures.append(f"[causal] {path}: the rebuilt model reads later tokens (max |d logit| "
                        f"{pr['max_dlogit']:.3e}); its accuracies are not interpretable")

    # ---- fixed sets -------------------------------------------------------------
    eval_sets = {n: StratifiedEvalSet(w, n_per=a.eval_per_stratum, seed=a.eval_seed,
                                      max_draws=a.eval_max_draws, oracle_samples=a.oracle_samples)
                 for n, w in worlds.items()}
    mp_sets = {}
    if a.multipath_per_stratum > 0:
        mp_sets[world.N] = MultiPathEvalSet(world, n_per=a.multipath_per_stratum, seed=a.multipath_seed,
                                            oracle_samples=a.oracle_samples)
    sets = [("standard", n, es) for n, es in eval_sets.items()] + \
           [("multipath", n, es) for n, es in mp_sets.items()]
    for label, n, es in sets:
        same = label == "standard" and n in orig_sizes and a.eval_seed == saved.get("eval_seed") \
            and a.eval_per_stratum == saved.get("eval_per_stratum")
        print(f"  [set] {label} N={n}: {es.n} ex ({es.draws:,} draws), hop strata "
              f"{ {k: v for k, v in es.counts.items() if v} }, path-count strata "
              f"{ {k: v for k, v in es.pcounts.items() if v} }"
              + ("  [the run's own fixed set]" if same else ""), flush=True)
        print(f"        oracle " + "  ".join(f"{nm} {es.oracle_ceiling[nm]:.3f}" for nm in es.names if es.counts[nm])
              + " | single shift " + "  ".join(f"{nm} {es.single_shift[nm]:.3f}" for nm in es.names if es.counts[nm])
              + " | copy " + "  ".join(f"{nm} {es.copy_baseline[nm]:.3f}" for nm in es.names if es.counts[nm]),
              flush=True)
        if a.edge_weights != "hidden" and es.oracle_ceiling_all < 1.0:
            failures.append(f"[identifiability] {label} N={n}: the token-only oracle scores "
                            f"{es.oracle_ceiling_all:.4f} < 1.0")
        if a.edge_weights != "hidden" and not bool((es.path["exact"] == es.data["answer"]).all()):
            failures.append(f"[rescore] {label} N={n}: z_y + S * delta does not reproduce every answer; the "
                            f"path statistics are wrong")

    # ---- eval rows + per-example predictions ----------------------------------
    collect: dict = {}
    rows = run_stratified_eval(model, eval_sets, a.toy_vars, arm, cfg, a, interv, device, step - 1, seed,
                               meta, mp_sets=mp_sets, collect=collect)
    main_loops = a.r if arm in LOOPED_ARMS else None
    print_eval_summary(rows, eval_sets, a.toy_vars, a.r if arm in LOOPED_ARMS else None)
    eval_path = out / f"eval_{tag}.csv"
    if eval_path.exists():
        eval_path.unlink()                 # a rescore file is rewritten, never appended to
    lg = EvalLogger(eval_path)
    lg.log(rows)
    lg.close()

    run_check = {"status": "not run"}
    own_sets = a.eval_seed == saved.get("eval_seed") and a.eval_per_stratum == saved.get("eval_per_stratum") \
        and a.eval_max_draws == saved.get("eval_max_draws", a.eval_max_draws)
    cands = [pathlib.Path(run_log)] if run_log else \
        [pathlib.Path(str(saved.get("log_dir", ""))) / f"eval_{tag}.csv",
         pathlib.Path(path).resolve().parent.parent / "logs" / f"eval_{tag}.csv",
         pathlib.Path(path).resolve().parent.parent / pathlib.Path(str(saved.get("log_dir", "logs"))).name / f"eval_{tag}.csv"]
    found = next((c for c in cands if c.is_file()), None)
    if not own_sets:
        run_check = {"status": "skipped: --eval-seed / --eval-per-stratum / --eval-max-draws differ from the run's, "
                               "so the fixed sets are not the run's"}
    elif found is None:
        run_check = {"status": "skipped: the run's eval CSV was not found", "looked_in": [str(c) for c in cands]}
    else:
        run_check = {"status": "compared", **_run_eval_check(rows, found, step - 1)}
    if run_check["status"] == "compared":
        n_d = len(run_check["differences"])
        print(f"  [check] the run's own eval at step {step - 1} ({run_check['run_log']}): "
              f"{run_check['rows_identical']} of {run_check['rows_compared']} `answer` rows reproduced"
              + ("" if run_check["rows_compared"] else "  (the run log has no eval at this step: the checkpoint "
                                                       "was not written at an eval step)")
              + (f"; DIFFERENCES: {run_check['differences'][:6]}" if n_d else ""), flush=True)
    else:
        print(f"  [check] reproduction of the run's own eval: {run_check['status']}"
              + (f" (looked in {run_check['looked_in']}; pass --rescore-run-log)" if "looked_in" in run_check else ""),
              flush=True)

    readout_ok = arm in CLEAN_LOOP_ARMS and not world.cot
    untrained = None
    if readout_ok and not a.no_untrained_control:
        st_rng = rng_state()
        seed_everything(int(seed or 0) + 104_729)
        untrained, _ = build_model(arm, cfg, a, device)
        untrained.eval()
        load_rng_state(st_rng)
    ckpt_name = os.path.basename(path)
    ex_rows, cell_rows, pass_rows, checks, headline = [], [], [], {}, {}
    for label, n, es in sets:
        w = es.world
        base = {"ckpt": ckpt_name, "arm": arm, "seed": seed, "step": step, "set": label, "eval_vars": n}
        pred = collect[(label, n, main_loops)]
        cr = _cell_rows(base, es, pred)
        cell_rows += cr
        hl = _headline_cells(cr)
        headline[f"{label}_N{n}"] = hl
        print(f"  [cells] {label} N={n}: " + " | ".join(
            f"{k} {v['correct']}/{v['n']} = {v['acc']:.3f} [{v['wilson_lo']:.3f}, {v['wilson_hi']:.3f}] "
            f"(single shift {v['single_shift_acc']:.3f})" for k, v in hl.items() if k.endswith("delta!=0")),
            flush=True)
        rd = rd0 = None
        if readout_ok:
            rd = pass_readouts(model, es, arm, cfg, a, device, interv)
            pass_rows += _pass_rows({**base, "model": "checkpoint"}, es, rd)
            eq = float((rd["last_rule"] == rd["final"]).float().mean())
            ok_, verdict = readout_control(rd["last_pass_dlogit"], eq)
            checks[f"{label}_N{n}"] = {
                "last_pass_dlogit": rd["last_pass_dlogit"],
                "last_pass_equals_model_answer": eq,
                "passed": ok_, "verdict": verdict,
                "strict_bound": READOUT_STRICT_BOUND, "relaxed_bound": READOUT_RELAXED_BOUND,
                "last_pass_value_token_share": float(rd["is_value"][-1].float().mean()),
                "last_pass_value_readout_equals_eval_answer": float((rd["answers"][-1] == pred).float().mean()),
                "model_answer_matches_eval": bool((rd["final"] == pred).all()),
                "eval_answers_differing_from_fp32_reference": int((rd["final"] != pred).sum())}
            if untrained is not None:
                rd0 = pass_readouts(untrained, es, arm, cfg, a, device, None)
                pass_rows += _pass_rows({**base, "model": "untrained"}, es, rd0)
        P, pth = es.path["P"], es.path
        for i in range(es.n):
            r = {**base, "idx": i, "hop": int(pth["hop"][i]), "hop_stratum": es.names[int(es.strat[i])],
                 "P": int(P[i]), "P_stratum": es.pnames[int(es.pstrat[i])], "L": int(pth["L"][i]),
                 "delta": int(pth["delta"][i]), "x": int(pth["x"][i]), "y": int(pth["y"][i]),
                 "v": int(pth["v"][i]), "z_x": int(pth["z_x"][i]), "n_edges": int(pth["n_edges"][i]),
                 "answer": int(es.data["answer"][i]), "copy_answer": int(pth["copy"][i]),
                 "single_shift_answer": int(pth["single"][i])}
            for k in range(PATH_K_MAX):
                r[f"paths_le_{k + 1}_answer"] = int(pth["trunc"][i, k])
            m = int(pred[i])
            r.update({"model_answer": m, "correct": int(m == r["answer"]),
                      "model_eq_single_shift": int(m == r["single_shift_answer"]),
                      "model_eq_copy": int(m == r["copy_answer"])})
            if arm in LOOPED_ARMS:
                for nl in a.eval_loops:
                    r[f"model_answer_loops{nl}"] = int(collect[(label, n, nl)][i])
            if rd is not None:
                for q in range(rd["answers"].shape[0]):
                    r[f"readout_pass{q + 1}"] = int(rd["answers"][q, i])
            if rd0 is not None:
                r["untrained_readout_last_pass"] = int(rd0["answers"][-1, i])
            ex_rows.append(r)
    _write_csv(out / f"examples_{tag}.csv", ex_rows)
    _write_csv(out / f"cells_{tag}.csv", cell_rows)
    if pass_rows:
        _write_csv(out / f"passes_{tag}.csv", pass_rows)
        for label, n, es in sets:
            sel = [r for r in pass_rows if r["set"] == label and r["eval_vars"] == n and r["stratum"] == "all"]
            for mdl in ("checkpoint", "untrained"):
                for tname in ("answer", "single_shift", "copy"):
                    line = [r for r in sel if r["model"] == mdl and r["target"] == tname]
                    if line:
                        print(f"      [readout] {label} N={n} {mdl:<10s} agreement with {tname:<12s} after pass "
                              + "  ".join(f"{r['pass']}: {r['agree']:.3f}" for r in line), flush=True)
        for k, v in checks.items():
            print(f"      [readout] {k}: last-pass readout logits - eager fp32 model logits "
                  f"{v['last_pass_dlogit']:.1e}; last-pass readout = model answer on "
                  f"{v['last_pass_equals_model_answer']:.4f}; {v['verdict']} | the model's top token is a value "
                  f"token on {v['last_pass_value_token_share']:.3f} of examples; eval answers differing from the "
                  f"fp32 reference: {v['eval_answers_differing_from_fp32_reference']}", flush=True)
            if not v["passed"]:
                failures.append(f"[readout] {k}: per-pass readout control {v['verdict']}")
    elif arm in LOOPED_ARMS:
        print(f"  [readout] per-pass readout is implemented for {CLEAN_LOOP_ARMS} without chain-of-thought; "
              f"{arm} is scored at --eval-loops {a.eval_loops} only", flush=True)
    rp = write_report(out, "toy")
    summary = {"checkpoint": str(path), "tag": tag, "arm": arm, "seed": seed, "step": step,
               "written_by_harness": made_by, "rescored_by_harness": HARNESS_VERSION,
               "edge_weights": a.edge_weights, "train_vars": saved["toy_vars"], "vocab_vars": vocab_vars,
               "eval_sizes": eval_sizes, "eval_loops": a.eval_loops if arm in LOOPED_ARMS else None,
               "params": meta["params"], "causal_probe_dlogit": pr["max_dlogit"],
               "sets": {f"{label}_N{n}": {"n": es.n, "draws": es.draws, "hop_counts": es.counts,
                                          "p_counts": es.pcounts, "oracle_ceiling_all": es.oracle_ceiling_all,
                                          "single_shift": es.single_shift, "copy_baseline": es.copy_baseline}
                        for label, n, es in sets},
               "readout_checks": checks, "untrained_control": untrained is not None,
               "control_failures": failures, "controls_passed": not failures,
               "headline_cells": headline,
               "run_eval_check": run_check,
               "overrides_from_command_line": {k: cli[k] for k in RESCORE_OVERRIDES if k in cli},
               "ignored_command_line_options": ignored, "saved_args": saved,
               "files": sorted(p_.name for p_ in out.iterdir() if tag in p_.name) + ([rp.name] if rp else []),
               "wall_s": round(time.time() - t_start, 1)}
    (out / f"rescore_{tag}.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"  [rescore] wrote {out}: eval_{tag}.csv ({len(rows)} rows), examples_{tag}.csv ({len(ex_rows)} rows), "
          f"cells_{tag}.csv ({len(cell_rows)} rows)"
          + (f", passes_{tag}.csv ({len(pass_rows)} rows)" if pass_rows else "")
          + f", rescore_{tag}.json" + (f", {rp.name}" if rp else "") + f"  [{summary['wall_s']} s]", flush=True)
    if failures:
        for f_ in failures:
            print(f"  WARNING: rescore control failed: {f_}", flush=True)
        raise SystemExit(f"[rescore] {path}: {len(failures)} control(s) failed after all files were written "
                         f"to {out}: {failures}")
    return summary


def write_report(log_dir, task: str = "toy") -> Optional[pathlib.Path]:
    """results_<task>.md: per arm, the FINAL eval of every run, one row per
    (variant, lr, seed) -- never pooled across seeds -- with each stratum's
    accuracy and Wilson 95% interval, the copy baseline above it, and the
    examples seen. Reads logs/eval_<task>_*.csv as strings."""
    d = pathlib.Path(log_dir)
    files = sorted(d.glob(f"eval_{task}_*.csv"))
    if not files:
        return None
    final = {}
    for f in files:
        with open(f, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("harness") not in REPORT_HARNESS_VERSIONS:
                    continue
                run = (f.stem[len("eval_"):],)
                key = run + (r["eval_vars"], r["n_loops"], r["metric"], r["stratum"])
                if key not in final or int(r["step"]) >= int(final[key]["step"]):
                    final[key] = r
    by_arm: Dict[str, list] = {}
    for key, r in final.items():
        by_arm.setdefault(r["arm"], []).append((key, r))
    lines = [f"# Results ({task}, harness {HARNESS_VERSION}; rows written by {' / '.join(REPORT_HARNESS_VERSIONS)})", "",
             "Final evaluation of every run. One row per run (variant x lr x seed); seeds are never "
             "pooled. Cells: accuracy [Wilson 95%]. The `copy` row is the per-stratum copy-the-"
             "observed-value baseline (the floor; chance is 1/K). The `single shift` row (v9.2 rows only) is "
             "the accuracy of answering z_y + (v - z_x) for every descendant, which ignores path multiplicity: "
             "a model at that level has not shown path counting. The `oracle ceiling` row is the accuracy "
             "of an oracle that reads only the model-input tokens, on the same examples: 1.000 when the "
             "task is identifiable, lower when it is not (no model can beat it in expectation).", ""]
    for arm in sorted(by_arm):
        items = by_arm[arm]
        groups = sorted({(k[1], k[2], k[3]) for k, _ in items})
        lines += [f"## {arm}", ""]
        for ev, nl, metric in groups:
            if metric.startswith("single_shift"):
                continue                # a baseline: shown as a row of the matching answer table
            sel = [(k, r) for k, r in items if (k[1], k[2], k[3]) == (ev, nl, metric)]
            strata = list(dict.fromkeys(r["stratum"] for _, r in sel))
            runs = sorted({k[0] for k, _ in sel})
            lines += [f"**{metric}**" + (f", eval N={ev}" if ev else "") + (f", loops={nl}" if nl else ""), "",
                      "| run | lr | seed | step | examples | " + " | ".join(strata) + " |",
                      "|---|---|---|---|---|" + "---|" * len(strata)]
            if metric.startswith("answer"):
                cb = {r["stratum"]: r["copy_baseline"] for _, r in sel}
                lines.append("| copy baseline | | | | | " + " | ".join(cb.get(s, "") for s in strata) + " |")
                ss_metric = "single_shift" + ("_multipath" if metric.endswith("_multipath") else "")
                ss = {k[4]: r["acc"] for k, r in items if k[1] == ev and k[3] == ss_metric}
                if ss:                  # v9.2: "reachable, so shift once" on the same examples
                    lines.append("| single shift | | | | | " + " | ".join(ss.get(s, "") for s in strata) + " |")
            oc = {r["stratum"]: r.get("oracle_ceiling", "") for _, r in sel}
            if any(oc.values()):
                lines.append("| oracle ceiling | | | | | " + " | ".join(oc.get(s, "") for s in strata) + " |")
            for run in runs:
                rr = {r["stratum"]: r for k, r in sel if k[0] == run}
                any_r = next(iter(rr.values()))
                cells = [f"{float(rr[s]['acc']):.3f} [{float(rr[s]['wilson_lo']):.3f}, {float(rr[s]['wilson_hi']):.3f}]"
                         f" n={rr[s]['n']}" if s in rr else "" for s in strata]
                lines.append(f"| {run} | {any_r['lr']} | {any_r['seed']} | {any_r['step']} | "
                             f"{any_r['examples_seen']} | " + " | ".join(cells) + " |")
            lines.append("")
    summ = d / f"summary_{task}.json"
    if summ.exists():
        with contextlib.suppress(Exception):
            res = json.loads(summ.read_text())
            lines += ["## Run outcomes", "",
                      "| run | exit | steps | examples | copy gate | CoT valid | steps to target | --gate |",
                      "|---|---|---|---|---|---|---|---|"]
            for r in res:
                if r.get("harness") not in (*REPORT_HARNESS_VERSIONS, None):
                    continue
                lines.append(f"| {r.get('tag', r['arm'])} | {r.get('exit')} | {r.get('steps_done')} | "
                             f"{r.get('examples_seen')} | {r.get('gate_copy', '')} {r.get('gate_copy_detail', '')} | "
                             f"{r.get('cot_valid', '')} | {r.get('steps_to_target', '')} | "
                             f"{r.get('gate_run', '')} {r.get('gate_run_detail', '')} |")
            lines.append("")
    out = d / f"results_{task}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


if __name__ == "__main__":
    raise SystemExit(main())
