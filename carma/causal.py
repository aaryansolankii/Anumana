"""The structural-causal engine.

This is the module that distinguishes CARMA from a transformer with extra
heads, so it is worth being precise about what it does and does not claim.

What it IS
----------
An amortised additive-noise structural causal model over N latent variables
extracted from the workspace.  For every input the engine emits

    Z    (B, N, d_var)   latent causal variables
    A    (B, N, N)       soft weighted adjacency, A[i, j] = strength of i -> j
    o    (B, N)          a scalar per variable inducing a total order

and realises the mechanism

    z_j = f_j( sum_i A[i,j] * m(z_i) ) + u_j                             (ANM)

with u_j the exogenous noise.  The additive form is not decoration: it makes
abduction EXACT, u_j = z_j - f_j(.), which in turn makes two properties hold
for ANY weights, trained or not:

  (P1) null-intervention identity -- abduct then predict with an empty
       intervention set reproduces the factual Z bit-for-bit;
  (P2) do-locality -- in hard mode, do(z_j := v) changes z_k only if k is a
       descendant of j in the thresholded graph.

Both are checked in the verification suite.  They are architectural
guarantees, not empirical results.

What it IS NOT
--------------
It is not a causal discovery guarantee.  Whether the learned A corresponds to
anything in the world depends entirely on training data and on identifiability
assumptions that observational data alone does not supply.  Continuous DAG
learning is also known to be exploitable by variance-ordering artefacts, so the
graph must be supervised or interventionally grounded, never read off an
observationally trained model and believed.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CausalConfig
from .primitives import RMSNorm


# ---------------------------------------------------------------------------
class VariableExtractor(nn.Module):
    """Cross-attend N learned variable queries onto the workspace slots."""

    def __init__(self, d_model: int, cfg: CausalConfig, n_heads: int = 4, norm_eps: float = 1e-5):
        super().__init__()
        self.n_vars, self.d_var = cfg.n_vars, cfg.d_var
        self.n_heads = n_heads
        assert cfg.d_var % n_heads == 0
        self.d_head = cfg.d_var // n_heads
        self.var_query = nn.Parameter(torch.randn(cfg.n_vars, cfg.d_var) * 0.02)
        self.norm_src = RMSNorm(d_model, norm_eps)
        self.k = nn.Linear(d_model, cfg.d_var, bias=False)
        self.v = nn.Linear(d_model, cfg.d_var, bias=False)
        self.q = nn.Linear(cfg.d_var, cfg.d_var, bias=False)
        self.out = nn.Linear(cfg.d_var, cfg.d_var, bias=False)
        self.scale = self.d_head ** -0.5

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        B, T, _ = src.shape
        h = self.norm_src(src)
        k = self.k(h).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v(h).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        q = self.q(self.var_query)[None].expand(B, -1, -1)
        q = q.view(B, self.n_vars, self.n_heads, self.d_head).transpose(1, 2)
        a = torch.softmax((q @ k.transpose(-2, -1)).float() * self.scale, -1).to(q.dtype)
        z = (a @ v).transpose(1, 2).reshape(B, self.n_vars, self.d_var)
        return self.out(z)


# ---------------------------------------------------------------------------
class GraphInducer(nn.Module):
    """Content-dependent low-rank adjacency with a soft topological-order prior."""

    def __init__(self, cfg: CausalConfig):
        super().__init__()
        self.cfg = cfg
        self.src = nn.Linear(cfg.d_var, cfg.adj_rank, bias=False)
        self.dst = nn.Linear(cfg.d_var, cfg.adj_rank, bias=False)
        self.global_logits = nn.Parameter(torch.zeros(cfg.n_vars, cfg.n_vars))
        # No output bias: only DIFFERENCES of the order scores are ever used
        # (edge i->j is gated by o_j - o_i), so an additive constant shared by
        # all variables cancels exactly and would never receive gradient.
        self.order_head = nn.Sequential(
            nn.Linear(cfg.d_var, cfg.d_var), nn.SiLU(), nn.Linear(cfg.d_var, 1, bias=False)
        )
        self.scale = cfg.adj_rank ** -0.5
        self.register_buffer(
            "no_self", 1.0 - torch.eye(cfg.n_vars), persistent=False
        )

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = z.shape
        logits = (self.src(z) @ self.dst(z).transpose(-2, -1)) * self.scale
        logits = logits + self.global_logits[None]
        order = self.order_head(z).squeeze(-1)                     # (B, N)

        a = torch.sigmoid(logits / self.cfg.adj_temperature)
        if self.cfg.use_var_ordering:
            # i -> j is allowed in proportion to how much i precedes j
            gap = order[:, None, :] - order[:, :, None]            # gap[b,i,j] = o_j - o_i
            a = a * torch.sigmoid(gap / self.cfg.adj_temperature)
        a = a * self.no_self[None]
        return a, order

    # ------------------------------------------------------------------
    def hard_graph(self, a: torch.Tensor, order: torch.Tensor,
                   tau: float = 0.5, top_k: Optional[int] = None):
        """Threshold to a graph that is acyclic BY CONSTRUCTION.

        Ties in `order` are broken by index, so the relation is a strict total
        order and the resulting edge set cannot contain a cycle, whichever
        readout rule is used.

        tau     absolute threshold on the soft weight
        top_k   if given, instead keep the k strongest ORDER-ADMISSIBLE
                incoming edges per node. Use this when the soft weights are
                uncalibrated -- at initialisation every weight sits near
                sigmoid(0)^2 = 0.25, so an absolute threshold of 0.5 returns
                the empty graph and any locality test over it is vacuous.
        """
        B, N, _ = a.shape
        idx = torch.arange(N, device=a.device, dtype=a.dtype)
        key = order + 1e-6 * idx[None]                              # tie-break
        precedes = (key[:, :, None] < key[:, None, :]).to(a.dtype)  # (B,i,j)
        if top_k is None:
            return (a > tau).to(a.dtype) * precedes, key
        k = min(top_k, N - 1)
        masked = a * precedes + (precedes - 1.0) * 1e9              # -inf where inadmissible
        _, topi = torch.topk(masked, k, dim=1)                      # over SOURCES i
        hard = torch.zeros_like(a).scatter_(1, topi, 1.0) * precedes
        return hard, key

    @staticmethod
    def topo_order(key: torch.Tensor) -> torch.Tensor:
        return torch.argsort(key, dim=-1)


# ---------------------------------------------------------------------------
def acyclicity(a: torch.Tensor, mode: str = "logdet", s: float = 1.0) -> torch.Tensor:
    """h(A) >= 0, with h(A) = 0 iff A is a DAG. Returns one value per batch item."""
    B, N, _ = a.shape
    w = a * a
    if mode == "expm":
        return torch.stack([torch.matrix_exp(w[b]).diagonal().sum() - N for b in range(B)])
    if mode == "logdet":
        eye = torch.eye(N, device=a.device, dtype=a.dtype)[None]
        m = s * eye - w
        sign, logabsdet = torch.linalg.slogdet(m)
        bad = sign <= 0
        h = -logabsdet + N * torch.log(torch.tensor(s, device=a.device, dtype=a.dtype))
        if bad.any():   # outside the DAGMA domain: fall back to the matrix exponential
            fb = torch.stack([torch.matrix_exp(w[b]).diagonal().sum() - N for b in range(B)])
            h = torch.where(bad, fb, h)
        return h
    raise ValueError(f"unknown acyclicity mode {mode!r}")


# ---------------------------------------------------------------------------
class Mechanisms(nn.Module):
    """Shared message/mechanism networks, specialised per variable by FiLM."""

    def __init__(self, cfg: CausalConfig):
        super().__init__()
        d = cfg.d_var
        self.msg = nn.Sequential(RMSNorm(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.film = nn.Parameter(torch.randn(cfg.n_vars, 2 * d) * 0.02)
        self.f = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.d_var = d
        # NOTE: there is deliberately no low-dimensional bottleneck on u.
        # u lives in R^{d_var} so that abduction is an exact inverse of the
        # mechanism; a bottleneck would destroy property (P1).

    def parents_agg(self, z: torch.Tensor, a_eff: torch.Tensor) -> torch.Tensor:
        """sum_i A[i, j] * m(z_i)  ->  (B, N, d)"""
        return a_eff.transpose(-2, -1) @ self.msg(z)

    def apply_f(self, agg: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film.chunk(2, dim=-1)
        return self.f(agg * (1 + gamma[None]) + beta[None])


# ---------------------------------------------------------------------------
class CausalEngine(nn.Module):
    def __init__(self, d_model: int, cfg: CausalConfig, norm_eps: float = 1e-5):
        super().__init__()
        self.cfg = cfg
        self.extract = VariableExtractor(d_model, cfg, norm_eps=norm_eps)
        self.graph = GraphInducer(cfg)
        self.mech = Mechanisms(cfg)
        self.readout = nn.Linear(cfg.d_var, d_model, bias=False)
        self.effect_head = nn.Sequential(
            nn.Linear(2 * cfg.d_var, cfg.d_var), nn.SiLU(), nn.Linear(cfg.d_var, 1)
        )

    # ---------------------------------------------------------------- observe
    def observe(self, src: torch.Tensor, a_given: Optional[torch.Tensor] = None):
        """Returns (Z, A_used, order, A_induced).

        When `a_given` is supplied -- or when graph_source == "given" and the
        caller passes nothing, in which case there is no graph and A_used is
        all zeros -- the structure head's output is still computed and
        returned as A_induced so it can be scored against the supplied graph,
        but it does NOT drive the mechanism. That separation is the point: a
        structure proposal is a hypothesis to be evaluated, not a graph to
        reason over.
        """
        z = self.extract(src)
        a_ind, order = self.graph(z)
        if a_given is not None:
            a_used = a_given.to(a_ind.dtype)
        elif self.cfg.graph_source == "induced":
            a_used = a_ind
        else:
            a_used = torch.zeros_like(a_ind)      # no graph supplied, no edges
        return z, a_used, order, a_ind

    # -------------------------------------------------------------- abduction
    def abduct(self, z: torch.Tensor, a_eff: torch.Tensor) -> torch.Tensor:
        """u = z - f(parents(z)).  Exact, by construction of the ANM."""
        return z - self.mech.apply_f(self.mech.parents_agg(z, a_eff))

    # ------------------------------------------------------------- prediction
    def predict_soft(
        self,
        u: torch.Tensor,
        a_eff: torch.Tensor,
        z_init: torch.Tensor,
        do_mask: Optional[torch.Tensor] = None,
        do_values: Optional[torch.Tensor] = None,
        n_steps: Optional[int] = None,
    ) -> torch.Tensor:
        """Fixed-point iteration. Differentiable; approximate for dense A."""
        n_steps = n_steps or self.cfg.n_message_steps
        z = z_init
        a_sur = a_eff
        if do_mask is not None:
            # graph surgery: cut every edge INTO an intervened node
            a_sur = a_eff * (1.0 - do_mask.to(a_eff.dtype))[:, None, :]
            z = torch.where(do_mask[..., None], do_values, z)
        for _ in range(n_steps):
            z_new = self.mech.apply_f(self.mech.parents_agg(z, a_sur)) + u
            if do_mask is not None:
                z_new = torch.where(do_mask[..., None], do_values, z_new)
            z = z_new
        return z

    def predict_hard(
        self,
        u: torch.Tensor,
        a_hard: torch.Tensor,
        key: torch.Tensor,
        z_init: torch.Tensor,
        do_mask: Optional[torch.Tensor] = None,
        do_values: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact ancestral sampling in topological order over the hard DAG.

        One sweep suffices because every parent precedes its child in `key`.
        This is the mode in which (P1) and (P2) hold exactly.
        """
        B, N, _ = z_init.shape
        a_sur = a_hard
        z = z_init
        if do_mask is not None:
            a_sur = a_hard * (1.0 - do_mask.to(a_hard.dtype))[:, None, :]
            z = torch.where(do_mask[..., None], do_values, z)

        order = GraphInducer.topo_order(key)                      # (B, N)
        for pos in range(N):
            j = order[:, pos]                                     # (B,)
            agg = self.mech.parents_agg(z, a_sur)                 # (B, N, d)
            zj = self.mech.apply_f(agg) + u                       # (B, N, d)
            sel = F.one_hot(j, N).to(z.dtype)[..., None]          # (B, N, 1)
            if do_mask is not None:
                keep = do_mask.gather(1, j[:, None])[..., None]   # (B,1,1)
                sel = sel * (1.0 - keep.to(sel.dtype))
            z = z * (1 - sel) + zj * sel
        return z

    # --------------------------------------------------- counterfactual query
    def counterfactual(
        self,
        src: torch.Tensor,
        do_mask: Optional[torch.Tensor] = None,
        do_values: Optional[torch.Tensor] = None,
        mode: str = "hard",
        tau: float = 0.5,
        top_k: Optional[int] = None,
        a_given: Optional[torch.Tensor] = None,
    ) -> dict:
        """Pearl's three steps: abduction -> action -> prediction."""
        z, a, order, a_induced = self.observe(src, a_given)
        if mode == "hard":
            a_eff, key = self.graph.hard_graph(a, order, tau, top_k)
            a_eff = a_eff * a                       # keep gradients on kept edges
        else:
            a_eff, key = a, order

        u = self.abduct(z, a_eff)                   # step 1: abduction (exact)

        if mode == "hard":
            z_cf = self.predict_hard(u, a_eff, key, z, do_mask, do_values)
            z_fact = self.predict_hard(u, a_eff, key, z, None, None)
        else:
            z_cf = self.predict_soft(u, a_eff, z, do_mask, do_values)
            z_fact = self.predict_soft(u, a_eff, z, None, None)

        return {
            "z_factual": z,
            "z_reconstructed": z_fact,
            "z_counterfactual": z_cf,
            "u": u,
            "A_soft": a,                # the graph the mechanism actually used
            "A_induced": a_induced,     # the structure head's proposal; scored, not trusted
            "A_effective": a_eff,
            "order": order,
            "order_key": key,
            # the acyclicity constraint applies to the PROPOSAL. A supplied
            # graph is a DAG by assumption and does not need to be penalised
            # into being one; the structure head does.
            "h_acyclicity": acyclicity(a_induced, self.cfg.acyclicity, self.cfg.dagma_s),
            "h_acyclicity_used": acyclicity(a, self.cfg.acyclicity, self.cfg.dagma_s),
            "delta": z_cf - z_fact,
        }

    # ------------------------------------------------------------------ graph
    @staticmethod
    def descendants(a_hard: torch.Tensor, j: int) -> torch.Tensor:
        """Boolean descendant mask of node j via transitive closure. (B, N)"""
        B, N, _ = a_hard.shape
        reach = (a_hard > 0)
        acc = reach[:, j].clone()
        for _ in range(N):
            nxt = acc | (reach & acc[:, :, None]).any(dim=1)
            if torch.equal(nxt, acc):
                break
            acc = nxt
        return acc

    # ---------------------------------------------------------------- forward
    def forward(self, src: torch.Tensor, do_mask=None, do_values=None,
                mode: str = "soft", a_given=None):
        out = self.counterfactual(src, do_mask, do_values, mode=mode, a_given=a_given)
        out["readout"] = self.readout(out["z_counterfactual"])    # (B, N, d_model)
        out["effect"] = self.effect_head(
            torch.cat([out["z_counterfactual"], out["z_reconstructed"]], dim=-1)
        ).squeeze(-1)                                              # (B, N)
        return out
