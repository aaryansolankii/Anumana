#!/usr/bin/env python3
"""CARMA training harness -- single-GPU GCP VM, Spot-safe.

THIS SCRIPT LAUNCHES NOTHING BY ITSELF. It is the runnable artifact; starting a
run is a deliberate act (`python train.py --task text ...`).

Eight arms. The first four are the original comparison; the last four are the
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

Every arm prints its parameter count, MEASURED forward FLOPs per example
(torch FlopCounterMode on one real example -- the same instrument for every
arm) and tokens per example at start-up, and logs them per row.

FORMAT CONTROLS, applied identically to all arms:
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
--hide-order/--toy-vars) aborts with the offending flag named.

EVALUATION. A FIXED held-out set per world with >= --eval-per-stratum (200)
examples in every hop stratum, oversampled at generation under --eval-seed
(independent of the training seed, so every arm and seed is scored on the same
examples). Written in LONG format to logs/eval_<tag>.csv, one row per
(step, eval_vars, stratum) with columns

    n, acc, wilson_lo, wilson_hi, copy_baseline, chance,
    tokens_per_example, chain_tokens, params, flops_per_example, ood,
    n_loops, train_loops, train_rebalance, residual_init, loop_embed

`copy_baseline` is the accuracy of answering with the queried node's observed
value (21-51% on multi-hop strata -- the real floor); `chance` is 1/K.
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
and nothing is withheld. The single exception is --causal-supervision effect,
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
from typing import Dict, List, Optional, Tuple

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
    from carma.budget import count_parameters, count_flops
    from tasks import build_task, procedural_metrics
except ImportError as exc:  # pragma: no cover
    sys.exit(f"cannot import the `carma` package ({exc}).\n"
             "Put train.py next to the carma/ directory, or set PYTHONPATH to it.")

PROCEDURAL = ("sudoku", "maze", "arith")      # fresh-generated, no corpus
ARMS = ("grounded", "ablated", "dense_params", "dense_flops",
        "dense_cot", "dense_workspace", "looped_stripped", "looped_untied")
# every dense-architecture arm and the budget it is sized against
DENSE_MATCH = {"dense_params": "params", "dense_flops": "flops",
               "dense_cot": "flops", "dense_workspace": "flops"}
LOOPED_ARMS = ("grounded", "ablated", "looped_stripped", "looped_untied")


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
        BOS GRAPH (VAR_i VAR_j) * E_max OBS (VAL_z0 .. VAL_zN) DO VAR_x VAL_v
        QRY VAR_y ANS VAL_a EOS
    Unused edge slots are filled with PAD PAD.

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
                 hide_order: bool = False, cot: bool = False):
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
                    QRY and ANS. Used by the dense_cot arm only.
        """
        assert edge_order in ("shuffled", "topological"), edge_order
        self.N, self.K, self.E = n_vars, n_values, max_edges
        self.NV = vocab_vars or n_vars
        assert self.NV >= n_vars, "vocab_vars must cover n_vars"
        self.edge_order, self.hide_order, self.cot = edge_order, hide_order, cot
        self.PAD, self.BOS, self.EOS = 0, 1, 2
        self.GRAPH, self.OBS, self.DO, self.QRY, self.ANS, self.CHAIN = 3, 4, 5, 6, 7, 8
        self.VAR0 = 9
        self.VAL0 = 9 + self.NV
        self.vocab_size = 9 + self.NV + n_values
        # explicit offsets so the decoders cannot drift from the encoder
        self.off_graph = 2                                   # after BOS, GRAPH
        self.off_obs = self.off_graph + 2 * max_edges + 1     # after OBS marker
        self.off_do = self.off_obs + n_vars                   # the DO marker
        self.off_qry = self.off_do + 3                        # the QRY marker
        # chain block: CHAIN marker + up to N (VAR, VAL) pairs, PAD-filled
        self.chain_len = (1 + 2 * n_vars) if cot else 0
        self.off_chain = self.off_qry + 2
        self.off_ans = self.off_chain + self.chain_len        # the ANS marker
        self.seq_len = self.off_ans + 3                       # ANS VAL EOS
        self.ans_pos = self.off_ans + 1
        self.ans_cue_pos = self.off_ans                       # the ANS cue predicts it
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
            for s_, idx in enumerate(order):
                ids[b, c + 2 * s_] = self.VAR0 + lab[b, src[idx]]
                ids[b, c + 2 * s_ + 1] = self.VAR0 + lab[b, dst[idx]]
        c += 2 * self.E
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
            c += 2 * N
        else:
            chain_lens = np.zeros(B, dtype=np.int64)
        assert c == self.off_ans, (c, self.off_ans)
        ids[:, c] = self.ANS; c += 1
        ids[:, c] = self.VAL0 + ans; c += 1
        ids[:, c] = self.EOS; c += 1
        assert c == self.seq_len, (c, self.seq_len)

        # ground truth handed to the causal engine (label space, like the tokens)
        effect = np.abs(Zc - Z).astype(np.float32) / max(1, K - 1)   # (B, N) true order
        A_lab = np.zeros_like(A)
        for b in range(B):
            A_lab[b] = A[b][inv[b]][:, inv[b]]
        return {
            "input_ids": torch.from_numpy(ids),
            "A": torch.from_numpy(A_lab.astype(np.float32)),            # LABEL space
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
        }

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
        N, V0 = self.N, self.VAR0
        n_out = n_out or N
        seg = ids[:, self.off_graph:self.off_graph + 2 * self.E]
        src = seg[:, 0::2] - V0
        dst = seg[:, 1::2] - V0
        valid = (src >= 0) & (src < N) & (dst >= 0) & (dst < N)
        A = torch.zeros(B, n_out, n_out, device=ids.device, dtype=torch.float32)
        b_idx = torch.arange(B, device=ids.device)[:, None].expand_as(src)
        s_ = torch.where(valid, src, torch.zeros_like(src))
        d_ = torch.where(valid, dst, torch.zeros_like(dst))
        A[b_idx[valid], s_[valid], d_[valid]] = 1.0
        return A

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
        chance floor   -- 1/K.

    `n_per` is a floor; strata that are common in the generator will have more.
    """

    def __init__(self, world: "SCMWorld", n_per: int = 200, seed: int = 12345,
                 batch: int = 512, max_draws: int = 400):
        self.world = world
        self.names = SCMWorld.stratum_names()
        rng = np.random.default_rng(seed)
        keep = {k: [] for k in ("input_ids", "A", "obs_values", "query", "answer", "hop", "do_node", "do_value")}
        counts = np.zeros(len(self.names), dtype=np.int64)
        for _ in range(max_draws):
            b = world.sample(rng, batch)
            strat = SCMWorld.strata(b["hop"]).numpy()
            need = counts < n_per
            sel = need[strat]                       # keep examples from under-filled strata
            if not sel.any():
                break
            for k in keep:
                keep[k].append(b[k][torch.from_numpy(sel)])
            counts += np.bincount(strat[sel], minlength=len(self.names))
            if (counts >= n_per).all():
                break
        self.data = {k: torch.cat(v, 0) for k, v in keep.items()}
        self.strat = SCMWorld.strata(self.data["hop"])
        self.counts = {nm: int((self.strat == i).sum()) for i, nm in enumerate(self.names)}
        short = {nm: c for nm, c in self.counts.items() if c < n_per}
        if short:
            print(f"  [eval] WARNING N={world.N}: strata below the {n_per} floor after "
                  f"{max_draws * batch:,} draws: {short}. Wilson intervals on these will be wide; "
                  f"raise --eval-per-stratum draws or accept the width.", flush=True)
        self.n = int(self.data["hop"].shape[0])
        # analytic chance floor and empirical copy baseline per stratum
        obs_at_q = self.data["obs_values"][torch.arange(self.n), self.data["query"]]
        copy_hit = (obs_at_q == self.data["answer"]).float()
        self.copy_baseline = {nm: float(copy_hit[self.strat == i].mean()) if self.counts[nm] else float("nan")
                              for i, nm in enumerate(self.names)}
        self.chance = 1.0 / world.K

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
            row[f"{prefix}chance_{nm}"] = f"{self.chance:.4f}"
        return row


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
                 workspace_cfg=None, workspace_every: int = 0):
        super().__init__()
        self.cfg = bb
        self.n_layers = n_layers
        self.embed = nn.Embedding(bb.vocab_size, bb.d_model)
        self.rope = RotaryCache(bb.d_head, bb.max_seq_len, bb.rope_theta)
        self.blocks = build_stack(bb, n_layers, moe_offset=0)
        # dense_workspace arm: the SAME slot-competition workspace the looped
        # core visits once per loop, visited here once every `workspace_every`
        # blocks (set to n_core_layers so the visit cadence per block matches).
        # This is Niu 2606.20737's control: if a dense model with a re-readable
        # shared memory closes the gap, the loop was not the operative factor.
        self.workspace = (GlobalWorkspace(bb.d_model, workspace_cfg, bb.norm_eps)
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
        residual_out = set()
        for m in self.modules():
            if hasattr(m, "wo"):
                residual_out.add(id(m.wo.weight))
            if hasattr(m, "w2"):
                residual_out.add(id(m.w2.weight))
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=bb.init_embed_std)
            elif isinstance(m, nn.Linear):
                std = 0.02 if bb.init_scheme == "flat_0.02" else m.in_features ** -0.5
                if id(m.weight) in residual_out:
                    std *= res_scale
                nn.init.normal_(m.weight, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, input_ids: torch.Tensor, **_) -> dict:
        B, T = input_ids.shape
        x = self.embed(input_ids)
        cos, sin = self.rope.get(T)
        mask = causal_mask(T, x.device, x.dtype)
        moe_stats = []
        slots = (self.workspace.init_slots(B, x.device, x.dtype)
                 if self.workspace is not None else None)
        for i, blk in enumerate(self.blocks):
            x, st, _ = blk(x, cos, sin, mask)
            if st is not None:
                moe_stats.append(st)
            if self.workspace is not None and (i + 1) % self.workspace_every == 0:
                x, slots, _ = self.workspace(x, slots)
        h = self.final_norm(x)
        return {"logits": self.lm_head(h), "hidden": h, "moe_stats": moe_stats,
                "causal": None, "p_halt": None}

    def loss(self, out: dict, targets: torch.Tensor, **_) -> dict:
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

    def forward(self, tokens, slots=None, key_padding_mask=None):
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

    def __init__(self, cfg: CarmaConfig):
        super().__init__(cfg)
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
        self.core = _UntiedCore(stacks)

    def forward(self, *a, **kw):
        self.core.reset()
        return super().forward(*a, **kw)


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
def build_config(args, world, max_seq_len: Optional[int] = None) -> CarmaConfig:
    cfg = PRESETS[args.preset]()
    bb = cfg.backbone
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


def build_model(arm: str, cfg: CarmaConfig, args, device) -> Tuple[nn.Module, dict]:
    """One place that knows what every arm IS. Returns (model, meta); meta is
    stamped into the CSV so the arm's definition travels with its numbers."""
    import copy
    meta = {"arm": arm}
    if arm in DENSE_MATCH:
        L, rep = size_dense_to_match(cfg, DENSE_MATCH[arm], cfg.backbone.max_seq_len, args.r)
        if getattr(args, "dense_layers", 0):
            L = args.dense_layers
            rep = {**rep, "dense_layers": L, "match_target": f"manual:{L}"}
        ws_cfg = cfg.workspace if arm == "dense_workspace" else None
        bb_d = BackboneConfig(**{**asdict(cfg.backbone), "d_head": None,
                                 "init_n_res": residual_n_res(arm, cfg, args, L)})
        model = DenseBaseline(bb_d, L, workspace_cfg=ws_cfg,
                              workspace_every=cfg.backbone.n_core_layers)
        model.cfg_loss = cfg.loss
        meta.update(rep)
        if arm == "dense_workspace":
            meta["workspace_every"] = cfg.backbone.n_core_layers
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
        model = LoopedUntied(c) if arm == "looped_untied" else CarmaModel(c)
        if arm == "looped_stripped":
            model = strip_loop(model)
        meta["causal_enabled"] = c.causal.enabled
        meta["weight_tied"] = arm != "looped_untied"
        meta["workspace"] = arm != "looped_stripped"
        meta["moe"] = c.backbone.use_moe
        meta["pondernet"] = arm != "looped_stripped" and args.pondernet
    model = model.to(device)
    meta["residual_init"] = args.residual_init
    meta["init_n_res"] = getattr(model, "init_n_res", "")
    meta["res_scale"] = getattr(model, "res_scale", "")
    meta["loop_embed"] = args.loop_embed if arm not in DENSE_MATCH else ""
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
]


class CsvLogger:
    def __init__(self, path: pathlib.Path, resumed: bool):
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


def run_one(args, arm: str, seed: int, device: torch.device) -> dict:
    task = args.task
    eval_worlds, eval_sets = {}, {}
    if task == "toy":
        # one vocabulary sized for the LARGEST world, shared by train and eval
        eval_sizes = sorted({args.toy_vars, *args.eval_vars})
        vocab_vars = max(eval_sizes)
        fmt = dict(edge_order=args.edge_order, hide_order=args.hide_order,
                   cot=(arm == "dense_cot"), vocab_vars=vocab_vars)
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
    is_carma = arm not in DENSE_MATCH
    use_pondernet = is_carma and args.pondernet and arm != "looped_stripped"

    if task == "toy" and args.eval_per_stratum > 0:
        for n, w in eval_worlds.items():
            eval_sets[n] = StratifiedEvalSet(w, n_per=args.eval_per_stratum, seed=args.eval_seed)
        print("  [eval] fixed sets: " + "; ".join(
            f"N={n}: {es.n} ex, strata {es.counts}" for n, es in eval_sets.items()), flush=True)

    interv = None
    if arm == "grounded" and task == "toy":
        interv = InterventionEncoder(cfg.causal.n_vars, args.toy_values,
                                     cfg.causal.d_var).to(device)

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

    tag = f"{task}_{arm}_seed{seed}"
    ckpt = Checkpointer(pathlib.Path(args.ckpt_dir), tag, args.ckpt_minutes)
    start_step, tokens_seen, wall_offset = 0, 0, 0.0
    resumed = False
    sim_rng = np.random.default_rng(seed)

    if args.resume == "auto":
        state = ckpt.load_latest(device)
        if state is not None:
            # a checkpoint written under a different arm DEFINITION is not a
            # resume point; say which flag changed instead of failing in
            # load_state_dict with a key mismatch
            saved = state.get("args", {})
            for k in ("r", "loop_embed", "residual_init", "preset", "d_model", "n_core", "match_params",
                      "edge_order", "hide_order", "toy_vars", "train_rebalance"):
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
            resumed = True
            print(f"[resume] {tag} from step {start_step} ({tokens_seen:,} tokens)", flush=True)

    logger = CsvLogger(pathlib.Path(args.log_dir) / f"{tag}.csv", resumed)
    eval_logger = EvalLogger(pathlib.Path(args.log_dir) / f"eval_{tag}.csv") if eval_sets else None

    if args.compile and device.type == "cuda":
        model = torch.compile(model, dynamic=False)

    amp = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
           if (device.type == "cuda" and args.bf16) else contextlib.nullcontext())

    # per-arm budget, measured on one real example so every arm uses the same instrument
    if task == "toy":
        probe = world.sample(np.random.default_rng(0), 1)["input_ids"].to(device)
        pf = {"n_steps": args.r} if is_carma else {}
        if is_carma:
            pf["a_given"] = world.graph_tokens(probe, n_out=cfg.causal.n_vars)
        meta["flops_per_example"] = measure_flops_per_example(model, probe, **pf)
        meta["tokens_per_example"] = int(world.seq_len)
        meta["chain_tokens_per_example"] = int(world.chain_len)
    print(f"[run] {tag} | params {meta['params']:,}"
          + f" | residual init {args.residual_init}: n_res {meta['init_n_res']} scale {meta['res_scale']:.3f}"
          + (f" | loop-embed {meta['loop_embed']}" if meta.get("loop_embed") else "")
          + (f" | {meta['flops_per_example']/1e9:.3f} GFLOP/ex | {meta['tokens_per_example']} tok/ex"
             + (f" (+{meta['chain_tokens_per_example']} chain)" if meta.get("chain_tokens_per_example") else "")
             if "flops_per_example" in meta else "")
          + f" | steps {start_step}->{total_steps} | {tokens_per_step:,} tok/step", flush=True)
    arm_def = {k: v for k, v in meta.items() if k not in ("params", "trainable", "flops_per_example")}
    print(f"       arm definition: {arm_def}", flush=True)

    model.train()
    t0 = time.time()
    last_t, last_tok = t0, tokens_seen
    exit_reason = "completed"
    step = start_step - 1               # defined even if the loop never runs

    if start_step >= total_steps:
        print(f"  [done] already at step {start_step}/{total_steps}; nothing to do", flush=True)
        logger.close()
        return {"arm": arm, "seed": seed, "task": task, "steps_done": start_step,
                "tokens_seen": tokens_seen, "exit": "already_complete", **meta}

    prefetcher = None
    if task == "toy" and args.train_rebalance and args.sampler_workers > 0:
        prefetcher = RebalancedPrefetcher(world, seed, args.batch, start_step,
                                          args.sampler_workers, args.sampler_depth)
        print(f"  [sampler] {args.sampler_workers} workers x {args.sampler_depth} batches queued ahead, "
              f"stream resumes at batch {start_step}", flush=True)

    for step in range(start_step, total_steps):
        lr = cosine_lr(step, args.warmup, total_steps, args.lr)
        for g in opt.param_groups:
            g["lr"] = lr

        # ---- batch ----------------------------------------------------
        extra, strat, batch = {}, None, None
        if task == "toy":
            if args.train_rebalance and prefetcher is not None:
                batch, world.last_mix = prefetcher.get()
            elif args.train_rebalance:
                batch, world.last_mix = rebalanced_batch(world, seed, step, args.batch)
            else:
                batch = world.sample(sim_rng, args.batch)
            ids = batch["input_ids"].to(device)
            targets = ids
            strat = SCMWorld.strata(batch["hop"]).to(device)
            if args.train_rebalance and step == start_step:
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
            # EVERY arm sees the same thing: the token sequence. CARMA's causal
            # inputs are PARSED OUT OF THOSE TOKENS, never taken from the
            # generator, so the engine gets a structured read of information the
            # dense arms also have rather than a privileged side channel.
            if is_carma:
                extra["a_given"] = world.graph_tokens(ids, n_out=cfg.causal.n_vars)
            if interv is not None:
                node_t, value_t = world.intervention_tokens(ids)
                dm, dv = interv(node_t, value_t, cfg.causal.d_var)
                extra["do_mask"], extra["do_values"] = dm, dv
        elif task in PROCEDURAL:
            batch = world.sample(sim_rng, args.batch)
            ids = batch["input_ids"].to(device)
            targets = ids
            strat = batch["stratum"].to(device)
            # no side inputs at all here, so information parity is automatic
        else:
            ids, targets = corpus.next_batch(device)

        # ---- forward / loss -------------------------------------------
        fwd = dict(extra)
        if is_carma:
            fwd["n_steps"] = args.r
            if use_pondernet:
                fwd["collect_step_logits"] = True
                n_sub = max(1, int(round(args.subsample * (block - 1))))
                pos = torch.randint(0, block - 1, (ids.shape[0], n_sub), device=device)
                fwd["step_logit_positions"] = pos

        with amp:
            out = model(ids, **fwd)
            lkw = {}
            if is_carma:
                lkw["a_given"] = extra.get("a_given")
                # effect_targets are the one thing NOT derivable from the tokens:
                # they are oracle effect magnitudes. Supplying them gives the
                # grounded arm supervision the other arms cannot receive (they
                # have no effect head), which confounds an architecture
                # comparison. Off by default; --causal-supervision effect turns
                # it on for the registered stage-2 grounding run, and the CSV
                # column makes it visible which was used.
                if task == "toy" and arm == "grounded" and args.causal_supervision == "effect":
                    lkw["effect_targets"] = batch["effect"].to(device)
            terms = model.loss(out, targets, **lkw)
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

        # ---- logging ---------------------------------------------------
        if step % args.log_every == 0 or step == total_steps - 1:
            now = time.time()
            row = {"wall_s": round(wall_offset + now - t0, 2), "step": step, "task": task,
                   "arm": arm, "seed": seed, "tokens_seen": tokens_seen, "lr": f"{lr:.3e}",
                   "grad_norm": f"{float(gn):.4f}" if math.isfinite(float(gn)) else "",
                   "tokens_per_s": round((tokens_seen - last_tok) / max(1e-6, now - last_t), 1)}
            for k, v in terms.items():
                row[f"loss_{k}" if k != "total" else "loss_total"] = f"{float(v):.6f}"
            # THE cross-arm comparable number. loss_total is not: the dense arm
            # optimises plain CE while the CARMA arms add ten auxiliary terms,
            # and loss_lm is a depth-weighted 25%-subsample estimate for CARMA
            # but full-sequence CE for dense. eval_lm is computed the same way
            # for every arm -- full-sequence next-token CE from the final-depth
            # logits, no auxiliaries, no subsampling.
            with torch.no_grad():
                lg = out["logits"]
                ev = F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]),
                                     targets[:, 1:].reshape(-1))
                row["eval_lm"] = f"{float(ev):.6f}"
                row["eval_ppl"] = f"{math.exp(min(20.0, float(ev))):.3f}"
            if out.get("p_halt") is not None:
                row["expected_depth"] = f"{float(out['expected_depth'].mean()):.4f}"
            if out.get("moe_stats"):
                row["moe_max_over_mean_load"] = f"{max(s['max_over_mean_load'] for s in out['moe_stats']):.3f}"
                row["moe_dead_experts"] = max(s["n_dead_experts"] for s in out["moe_stats"])
            if task == "toy":
                row.update(_toy_metrics(out, batch, strat, world, device))
                if eval_logger is not None and (step % args.eval_every == 0 or step == total_steps - 1):
                    erows = run_stratified_eval(model, eval_sets, args.toy_vars, is_carma, cfg, args,
                                                interv, device, step, arm, seed, meta)
                    eval_logger.log(erows)
                    for er in erows:
                        if er["stratum"] == "all" and er["n_loops"] in ("", args.r):
                            row[f"eval_acc_N{er['eval_vars']}"] = f"{er['acc']:.4f}"
                    summ = "  ".join(f"N={er['eval_vars']}" + (f"@R{er['n_loops']}" if er["n_loops"] != "" else "")
                                     + f":{er['acc']:.3f}" for er in erows if er["stratum"] == "all")
                    print(f"      [eval] {summ}", flush=True)
            elif task in PROCEDURAL:
                row.update(procedural_metrics(out, ids, batch["answer_mask"].to(device),
                                              strat, world.stratum_names()))
            row["causal_supervision"] = args.causal_supervision
            row["dense_match"] = DENSE_MATCH.get(arm, "")
            row["dense_layers"] = meta.get("dense_layers", "")
            row["params"] = meta.get("params", "")
            row["flops_per_example"] = meta.get("flops_per_example", "")
            row["tokens_per_example"] = meta.get("tokens_per_example", "")
            row["edge_order"] = args.edge_order
            row["hide_order"] = int(args.hide_order)
            row["train_rebalance"] = int(args.train_rebalance)
            if args.train_rebalance and getattr(world, "last_mix", None):
                row["train_mix"] = "|".join(f"{k}:{world.last_mix[k]:.2f}" for k in SCMWorld.REBALANCE_BUCKETS)
            for k in ("residual_init", "init_n_res", "res_scale", "loop_embed"):
                row[k] = meta.get(k, "")
            if (task == "toy" and is_carma and args.align_every
                    and step % args.align_every == 0):
                row.update(slot_variable_alignment(model, world, sim_rng, args,
                                                   device, args.align_batches))
            if device.type == "cuda":
                row["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
            logger.log(row)
            print(f"  step {step:>6}/{total_steps}  loss {float(terms['total']):.4f}"
                  + (f"  acc {row.get('toy_answer_acc','-')}" if task == "toy" else "")
                  + (f"  tok {row.get('task_token_acc','-')}"
                     f" exact {row.get('task_exact_acc','-')}" if task in PROCEDURAL else "")
                  + f"  {row['tokens_per_s']:.0f} tok/s", flush=True)
            last_t, last_tok = now, tokens_seen

        # ---- checkpoint -------------------------------------------------
        if ckpt.due() or step == total_steps - 1:
            payload = {
                "step": step + 1, "tokens_seen": tokens_seen, "arm": arm, "seed": seed,
                "task": task, "config": cfg.to_dict(), "meta": meta,
                "model": (model._orig_mod if hasattr(model, "_orig_mod") else model).state_dict(),
                "interv": interv.state_dict() if interv is not None else None,
                "optimizer": opt.state_dict(), "rng": rng_state(),
                "cursor": corpus.cursor if corpus is not None else 0,
                "sim_rng": sim_rng.bit_generator.state,
                "wall_s": wall_offset + time.time() - t0, "args": vars(args),
            }
            p = ckpt.save(payload, step + 1)
            print(f"  [ckpt] step {step+1} -> {p}", flush=True)
            if ckpt.preempted:
                exit_reason = "preempted"
                break

    if prefetcher is not None:
        prefetcher.close()
    logger.close()
    if eval_logger is not None:
        eval_logger.close()
    return {"arm": arm, "seed": seed, "task": task, "steps_done": step + 1,
            "tokens_seen": tokens_seen, "exit": exit_reason, **meta}


@torch.no_grad()
def _answer_predictions(model, ids: torch.Tensor, world: "SCMWorld", is_carma: bool,
                        cfg, args, interv=None, n_loops: Optional[int] = None) -> torch.Tensor:
    """Predicted answer VALUE (0..K-1) for each example, per the arm's protocol.

    Non-CoT arms: a single forward pass; the logit at the ANS cue position
    predicts the answer token (teacher-forced prefix, which for these arms is
    the entire input anyway).

    CoT arm: the chain is GENERATED, not teacher-forced. Everything from the
    CHAIN marker onward is blanked, then decoded greedily token by token until
    the ANS cue has been emitted and one more token (the answer) follows, or
    the chain budget runs out. The scored token is whatever the model put after
    its own ANS cue -- so a wrong chain that leads to a wrong answer is scored
    wrong, which is the point of the arm.
    """
    B = ids.shape[0]
    if not world.cot:
        fwd = {}
        if is_carma:
            fwd["n_steps"] = n_loops or args.r
            fwd["a_given"] = world.graph_tokens(ids, n_out=cfg.causal.n_vars)
            if interv is not None:
                node_t, value_t = world.intervention_tokens(ids)
                fwd["do_mask"], fwd["do_values"] = interv(node_t, value_t, cfg.causal.d_var)
        out = model(ids, **fwd)
        return (out["logits"][:, world.ans_cue_pos].argmax(-1) - world.VAL0).clamp(0, world.K - 1)

    # --- generate the chain -----------------------------------------------
    gen = ids.clone()
    gen[:, world.off_chain:] = world.PAD
    gen[:, world.off_chain] = world.CHAIN
    cur = torch.full((B,), world.off_chain + 1, dtype=torch.long, device=ids.device)
    pred = torch.full((B,), -1, dtype=torch.long, device=ids.device)
    seen_ans = torch.zeros(B, dtype=torch.bool, device=ids.device)
    max_pos = world.seq_len - 1
    for _ in range(world.chain_len + 2):
        active = (pred < 0) & (cur <= max_pos)
        if not bool(active.any()):
            break
        logits = model(gen)["logits"]                               # (B, T, V)
        prev = (cur - 1).clamp(min=0)
        nxt = logits[torch.arange(B, device=ids.device), prev].argmax(-1)
        # a model that emits its ANS cue early is allowed to answer early
        just_answered = active & seen_ans
        pred = torch.where(just_answered, (nxt - world.VAL0).clamp(0, world.K - 1), pred)
        seen_ans = seen_ans | (active & (nxt == world.ANS))
        write = active & ~just_answered
        gen[torch.arange(B, device=ids.device)[write], cur[write]] = nxt[write]
        cur = cur + write.long()
    # models that never emitted ANS inside the budget: force the cue and read one token
    left = pred < 0
    if bool(left.any()):
        pos = cur.clamp(max=max_pos - 1)
        gen[torch.arange(B, device=ids.device)[left], pos[left]] = world.ANS
        logits = model(gen)["logits"]
        nxt = logits[torch.arange(B, device=ids.device), pos].argmax(-1)
        pred = torch.where(left, (nxt - world.VAL0).clamp(0, world.K - 1), pred)
    return pred


@torch.no_grad()
def run_stratified_eval(model, eval_sets: dict, train_n: int, is_carma: bool, cfg, args,
                        interv, device, step: int, arm: str, seed: int, meta: dict) -> List[dict]:
    """One long-format row per (eval world, stratum) plus an 'all' row per world."""
    was_training = model.training
    model.eval()
    rows = []
    # looped arms are scored at every depth in --eval-loops (default: the training
    # depth only); dense arms have no depth knob and get a single pass
    loop_list = list(args.eval_loops or [args.r]) if is_carma else [None]
    for n, es in eval_sets.items():
      for n_loops in loop_list:
        correct, strata = [], []
        for b, st in es.batches(args.eval_batch, device):
            pred = _answer_predictions(model, b["input_ids"], es.world, is_carma, cfg, args, interv,
                                       n_loops=n_loops)
            correct.append((pred == b["answer"]).long().cpu())
            strata.append(st.cpu())
        correct = torch.cat(correct); strata = torch.cat(strata)
        base = {"step": step, "arm": arm, "seed": seed, "train_vars": train_n, "eval_vars": n,
                "ood": int(n != train_n), "edge_order": args.edge_order, "hide_order": int(args.hide_order),
                "n_loops": "" if n_loops is None else n_loops, "train_loops": args.r if is_carma else "",
                "train_rebalance": int(args.train_rebalance), "residual_init": args.residual_init,
                "loop_embed": meta.get("loop_embed", ""),
                "tokens_per_example": es.world.seq_len, "chain_tokens": es.world.chain_len,
                "params": meta.get("params", ""), "flops_per_example": meta.get("flops_per_example", "")}
        k_all, n_all = int(correct.sum()), int(correct.numel())
        lo, hi = wilson_interval(k_all, n_all)
        rows.append({**base, "stratum": "all", "n": n_all, "acc": k_all / n_all,
                     "wilson_lo": lo, "wilson_hi": hi,
                     "copy_baseline": float(np.mean(list(es.copy_baseline.values()))), "chance": es.chance})
        for i, nm in enumerate(es.names):
            m = strata == i
            cnt = int(m.sum())
            if cnt == 0:
                continue
            k = int(correct[m].sum())
            lo, hi = wilson_interval(k, cnt)
            rows.append({**base, "stratum": nm, "n": cnt, "acc": k / cnt, "wilson_lo": lo, "wilson_hi": hi,
                         "copy_baseline": es.copy_baseline[nm], "chance": es.chance})
    if was_training:
        model.train()
    return rows


EVAL_FIELDS = ["step", "arm", "seed", "train_vars", "eval_vars", "ood", "edge_order", "hide_order",
               "n_loops", "train_loops", "train_rebalance", "residual_init", "loop_embed",
               "stratum", "n", "acc", "wilson_lo", "wilson_hi", "copy_baseline", "chance",
               "tokens_per_example", "chain_tokens", "params", "flops_per_example"]


class EvalLogger:
    """Long-format evaluation CSV: one row per (step, eval world, stratum)."""

    def __init__(self, path: pathlib.Path):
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
    """Answer accuracy and mean exit depth, overall and per hop-distance stratum."""
    row = {}
    logits = out["logits"]
    if logits.shape[1] <= world.ans_cue_pos:
        return row
    pred = logits[:, world.ans_cue_pos].argmax(-1)          # predicts the ANS value token
    gold = (world.VAL0 + batch["answer"]).to(device)
    correct = (pred == gold).float()
    row["toy_answer_acc"] = f"{float(correct.mean()):.4f}"
    depth = out.get("expected_depth")
    for i, name in enumerate(SCMWorld.stratum_names()):
        m = strat == i
        if bool(m.any()):
            row[f"toy_acc_{name}"] = f"{float(correct[m].mean()):.4f}"
            if depth is not None:
                row[f"depth_{name}"] = f"{float(depth[m].mean()):.4f}"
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
    g.add_argument("--dense-layers", type=int, default=0,
                   help="override the matched layer count of a dense arm (0 = automatic)")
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
                        "n_loops); default = --r only. Values above --r need --loop-embed sinusoidal")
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
    if args.smoke:
        apply_smoke_defaults(args)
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

    results = []
    for arm in arms:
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
    summary.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nwrote {summary}")
    for r in results:
        print(f"  {r['arm']:<9} seed {r['seed']}  steps {r['steps_done']:>6}  "
              f"tokens {r['tokens_seen']:>12,}  params {r['params']:>12,}  {r['exit']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
