#!/usr/bin/env python3
"""CARMA training harness -- single-GPU GCP VM, Spot-safe.

THIS SCRIPT LAUNCHES NOTHING BY ITSELF. It is the runnable artifact; starting a
run is a deliberate act (`python train.py --task text ...`).

Four arms:

  grounded      full CARMA. Causal engine on, reference graph read from the
                INPUT TOKENS, interventional machinery active.
  ablated       identical, with the causal engine REMOVED (causal.enabled=False)
                -- not built and zeroed, actually absent. Its causal loss terms
                are missing from the CSV rather than written as 0.0, so the two
                arms cannot be confused by a column of zeros.
  dense_params  dense, non-recurrent transformer from the same verified
                primitives, auto-sized to match CARMA's PARAMETER count.
  dense_flops   the same, auto-sized to match CARMA's forward FLOPs instead.
                Both dense controls exist because neither match alone is
                sufficient: a looped model spends more compute than a same-size
                dense one, so a parameter-matched control is compute-starved and
                a FLOP-matched control is parameter-rich. Run both.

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
import contextlib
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
    from carma.config import CarmaConfig, BackboneConfig, PRESETS
    from carma.model import CarmaModel
    from carma.primitives import RMSNorm, RotaryCache, build_stack, causal_mask
    from carma.budget import count_parameters, count_flops
    from tasks import build_task, procedural_metrics
except ImportError as exc:  # pragma: no cover
    sys.exit(f"cannot import the `carma` package ({exc}).\n"
             "Put train.py next to the carma/ directory, or set PYTHONPATH to it.")

PROCEDURAL = ("sudoku", "maze", "arith")      # fresh-generated, no corpus
ARMS = ("grounded", "ablated", "dense_params", "dense_flops")
DENSE_MATCH = {"dense_params": "params", "dense_flops": "flops"}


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
        torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in st["cuda"]])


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

    def __init__(self, n_vars: int = 12, n_values: int = 5, max_edges: int = 24):
        self.N, self.K, self.E = n_vars, n_values, max_edges
        self.PAD, self.BOS, self.EOS = 0, 1, 2
        self.GRAPH, self.OBS, self.DO, self.QRY, self.ANS = 3, 4, 5, 6, 7
        self.VAR0 = 8
        self.VAL0 = 8 + n_vars
        self.vocab_size = 8 + n_vars + n_values
        # explicit offsets so the decoders cannot drift from the encoder
        self.off_graph = 2                                   # after BOS, GRAPH
        self.off_obs = self.off_graph + 2 * max_edges + 1     # after OBS marker
        self.off_do = self.off_obs + n_vars                   # the DO marker
        self.seq_len = self.off_do + 3 + 2 + 2 + 1
        self.ans_pos = self.seq_len - 2          # ... ANS VAL_a EOS -> VAL_a
        self.ans_cue_pos = self.ans_pos - 1      # the ANS cue predicts it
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

        ids = np.full((B, self.seq_len), self.PAD, dtype=np.int64)
        c = 0
        ids[:, c] = self.BOS; c += 1
        ids[:, c] = self.GRAPH; c += 1
        for b in range(B):      # every edge fits by construction; order shuffled
            src, dst = np.nonzero(A[b])
            order = rng.permutation(len(src))
            for s, idx in enumerate(order):
                ids[b, c + 2 * s] = self.VAR0 + src[idx]
                ids[b, c + 2 * s + 1] = self.VAR0 + dst[idx]
        c += 2 * self.E
        ids[:, c] = self.OBS; c += 1
        ids[:, c:c + N] = self.VAL0 + Z; c += N
        ids[:, c] = self.DO; c += 1
        ids[:, c] = self.VAR0 + x; c += 1
        ids[:, c] = self.VAL0 + v; c += 1
        ids[:, c] = self.QRY; c += 1
        ids[:, c] = self.VAR0 + y; c += 1
        ids[:, c] = self.ANS; c += 1
        ids[:, c] = self.VAL0 + ans; c += 1
        ids[:, c] = self.EOS; c += 1
        assert c == self.seq_len, (c, self.seq_len)

        # ground truth handed to the causal engine
        effect = np.abs(Zc - Z).astype(np.float32) / max(1, K - 1)   # (B, N)
        return {
            "input_ids": torch.from_numpy(ids),
            "A": torch.from_numpy(A.astype(np.float32)),
            "obs_values": torch.from_numpy(Z),           # pre-intervention values
            "cf_values": torch.from_numpy(Zc),           # post-intervention values
            "do_node": torch.from_numpy(x),
            "do_value": torch.from_numpy(v),
            "query": torch.from_numpy(y),
            "answer": torch.from_numpy(ans),
            "effect": torch.from_numpy(effect),
            "hop": torch.from_numpy(hop),
            "n_edges": torch.from_numpy(A.sum((1, 2)).astype(np.int64)),
        }

    # ------------------------------------------------------------------
    # decoders: the ONLY channel by which any arm learns the graph or the
    # intervention. Everything here is recovered from `input_ids` alone.
    # ------------------------------------------------------------------
    def graph_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        """Parse the GRAPH section back into an adjacency matrix. (B, N, N)"""
        B = ids.shape[0]
        N, V0 = self.N, self.VAR0
        seg = ids[:, self.off_graph:self.off_graph + 2 * self.E]
        src = seg[:, 0::2] - V0
        dst = seg[:, 1::2] - V0
        valid = (src >= 0) & (src < N) & (dst >= 0) & (dst < N)
        A = torch.zeros(B, N, N, device=ids.device, dtype=torch.float32)
        b_idx = torch.arange(B, device=ids.device)[:, None].expand_as(src)
        s = torch.where(valid, src, torch.zeros_like(src))
        d = torch.where(valid, dst, torch.zeros_like(dst))
        A[b_idx[valid], s[valid], d[valid]] = 1.0
        return A

    def intervention_tokens(self, ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Parse `DO VAR_x VAL_v` back into (node, value). Both (B,)."""
        node = ids[:, self.off_do + 1] - self.VAR0
        value = ids[:, self.off_do + 2] - self.VAL0
        return node.clamp(0, self.N - 1), value.clamp(0, self.K - 1)

    def assert_parity(self, batch: dict) -> None:
        """The decoded view must equal the generator's truth, exactly.

        If this ever fails, some arm is being fed something the tokens do not
        contain -- which is the failure mode this whole decode path exists to
        prevent, so it is an assertion and not a warning.
        """
        ids = batch["input_ids"]
        A_dec = self.graph_tokens(ids)
        assert torch.equal(A_dec, batch["A"]), "decoded graph != generator graph"
        n_dec, v_dec = self.intervention_tokens(ids)
        assert torch.equal(n_dec, batch["do_node"]), "decoded do-node mismatch"
        assert torch.equal(v_dec, batch["do_value"]), "decoded do-value mismatch"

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
        out = model(ids, n_steps=args.r, a_given=world.graph_tokens(ids))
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

    def __init__(self, bb: BackboneConfig, n_layers: int):
        super().__init__()
        self.cfg = bb
        self.n_layers = n_layers
        self.embed = nn.Embedding(bb.vocab_size, bb.d_model)
        self.rope = RotaryCache(bb.d_head, bb.max_seq_len, bb.rope_theta)
        self.blocks = build_stack(bb, n_layers, moe_offset=0)
        self.final_norm = RMSNorm(bb.d_model, bb.norm_eps)
        self.lm_head = nn.Linear(bb.d_model, bb.vocab_size, bias=False)
        if bb.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        self._init_parameters()

    def _init_parameters(self) -> None:
        bb = self.cfg
        res_scale = (2.0 * max(1, self.n_layers)) ** -0.5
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
        for blk in self.blocks:
            x, st, _ = blk(x, cos, sin, mask)
            if st is not None:
                moe_stats.append(st)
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
def build_config(args, world: Optional[SCMWorld]) -> CarmaConfig:
    cfg = PRESETS[args.preset]()
    bb = cfg.backbone
    bb.attn_impl = args.attn
    bb.d_model = args.d_model or bb.d_model
    if args.n_core:
        bb.n_core_layers = args.n_core
    cfg.reasoning.r_max = args.r
    cfg.reasoning.r_min = 1
    cfg.memory.enabled = args.memory

    if args.task == "toy":
        bb.vocab_size = world.vocab_size
        bb.max_seq_len = max(world.seq_len, 64)
        cfg.causal.n_vars = world.N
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


def build_model(arm: str, cfg: CarmaConfig, args, device) -> Tuple[nn.Module, dict]:
    meta = {"arm": arm}
    if arm in DENSE_MATCH:
        L, rep = size_dense_to_match(cfg, DENSE_MATCH[arm],
                                     cfg.backbone.max_seq_len, args.r)
        model = DenseBaseline(cfg.backbone, L)
        model.cfg_loss = cfg.loss
        meta.update(rep)
    else:
        import copy
        c = copy.deepcopy(cfg)
        c.causal.enabled = (arm == "grounded")
        model = CarmaModel(c)
        meta["causal_enabled"] = c.causal.enabled
    model = model.to(device)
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
    if task == "toy":
        world = SCMWorld(args.toy_vars, args.toy_values, args.toy_max_edges)
    elif task in PROCEDURAL:
        world = build_task(task, args)            # same slot: fresh every batch
    else:
        world = None
    cfg = build_config(args, world)

    seed_everything(seed, args.deterministic)
    model, meta = build_model(arm, cfg, args, device)
    is_carma = arm not in DENSE_MATCH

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

    if args.compile and device.type == "cuda":
        model = torch.compile(model, dynamic=False)

    amp = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
           if (device.type == "cuda" and args.bf16) else contextlib.nullcontext())

    print(f"[run] {tag} | params {meta['params']:,} | steps {start_step}->{total_steps} "
          f"| {tokens_per_step:,} tok/step" + (f" | {meta}" if arm in DENSE_MATCH else ""), flush=True)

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

    for step in range(start_step, total_steps):
        lr = cosine_lr(step, args.warmup, total_steps, args.lr)
        for g in opt.param_groups:
            g["lr"] = lr

        # ---- batch ----------------------------------------------------
        extra, strat, batch = {}, None, None
        if task == "toy":
            batch = world.sample(sim_rng, args.batch)
            ids = batch["input_ids"].to(device)
            targets = ids
            strat = SCMWorld.strata(batch["hop"]).to(device)
            if step == start_step:
                world.assert_parity(batch)      # tokens carry the whole graph
            # EVERY arm sees the same thing: the token sequence. CARMA's causal
            # inputs are PARSED OUT OF THOSE TOKENS, never taken from the
            # generator, so the engine gets a structured read of information the
            # dense arms also have rather than a privileged side channel.
            if is_carma:
                extra["a_given"] = world.graph_tokens(ids)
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
            if args.pondernet:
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
            elif task in PROCEDURAL:
                row.update(procedural_metrics(out, ids, batch["answer_mask"].to(device),
                                              strat, world.stratum_names()))
            row["causal_supervision"] = args.causal_supervision
            row["dense_match"] = DENSE_MATCH.get(arm, "")
            row["dense_layers"] = meta.get("dense_layers", "")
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

    logger.close()
    return {"arm": arm, "seed": seed, "task": task, "steps_done": step + 1,
            "tokens_seen": tokens_seen, "exit": exit_reason, **meta}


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
    g.add_argument("--r", type=int, default=4, help="core loops during training")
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
    args.preset = "tiny"
    args.steps = 20
    args.batch = 2
    args.block = 64
    args.d_model = 64
    args.n_core = 2
    args.r = 2
    args.warmup = 2
    args.log_every = 5
    args.bf16 = False
    args.compile = False
    args.vocab = 256
    args.ckpt_minutes = 1e9          # only the final forced checkpoint
    args.toy_vars = 6
    args.toy_max_edges = 6
    args.arith_digits = 3
    args.maze_size = 5
    args.sudoku_size = 4
    args.sudoku_pool = 8
    args.align_every = 5
    args.align_batches = 8
    args.ckpt_dir = "checkpoints_smoke"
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
