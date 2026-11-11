"""Metacognition: how long to think, how sure to be, what to do next.

Four heads, each with a different job and a different training signal:

  halting    PonderNet-style per-step continue/stop probability. The induced
             distribution over depths is a proper distribution BY CONSTRUCTION
             (the residual mass is assigned to the last step), which the
             verification suite checks to machine precision. Without the KL
             term pulling it toward a geometric prior, halting reliably
             degenerates to one extreme, so the penalty is not optional.

  confidence Evidential parameters (mu, nu, alpha, beta) of a Normal-Inverse-
             Gamma, giving separable aleatoric and epistemic uncertainty from
             one forward pass. Cheap, and known to be miscalibrated out of the
             box -- it needs post-hoc recalibration, which is why the config
             also carries a binned-calibration head.

  routing    A categorical choice over {fast, deep, retrieve, intervene}. This
             is a dispatch signal, not a claim about cognition.

  verifier   An energy score on (context, candidate). Lower is better. Trained
             against correctness labels it becomes a process reward model; the
             standing caveat from the test-time-compute literature is that a
             verifier optimised against hard enough gets gamed, so the search
             width it supports must stay modest.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MetacogConfig
from .primitives import RMSNorm

ROUTES = ("fast", "deep", "retrieve", "intervene")


# ---------------------------------------------------------------------------
def halting_distribution(lambdas: torch.Tensor) -> torch.Tensor:
    """PonderNet depth distribution from per-step halting probabilities.

    lambdas: (B, R) in (0, 1).  Returns p: (B, R) with sum_r p[:, r] == 1
    exactly, because the residual mass is placed on the final step.
    """
    B, R = lambdas.shape
    cont = torch.cumprod(1.0 - lambdas, dim=1)            # prod_{j<=r} (1-l_j)
    shifted = torch.cat([torch.ones(B, 1, dtype=lambdas.dtype, device=lambdas.device),
                         cont[:, :-1]], dim=1)            # prod_{j<r} (1-l_j)
    p = lambdas * shifted
    p = torch.cat([p[:, :-1], shifted[:, -1:]], dim=1)    # last step absorbs the rest
    return p


def kl_to_geometric(p: torch.Tensor, lam_p: float) -> torch.Tensor:
    """KL(p || Geometric(lam_p)) truncated to R steps and renormalised."""
    B, R = p.shape
    r = torch.arange(R, device=p.device, dtype=p.dtype)
    q = lam_p * (1 - lam_p) ** r
    q = q / q.sum()
    return (p * ((p + 1e-9).log() - q[None].log())).sum(-1)


def expected_depth(p: torch.Tensor) -> torch.Tensor:
    r = torch.arange(1, p.shape[1] + 1, device=p.device, dtype=p.dtype)
    return (p * r[None]).sum(-1)


# ---------------------------------------------------------------------------
class MetacognitiveController(nn.Module):
    def __init__(self, d_model: int, cfg: MetacogConfig, norm_eps: float = 1e-5,
                 halt_bias_init: float = -3.0):
        super().__init__()
        self.cfg = cfg
        dh = cfg.d_hidden
        self.norm = RMSNorm(d_model, norm_eps)
        self.trunk = nn.Sequential(nn.Linear(d_model, dh), nn.SiLU(), nn.Linear(dh, dh), nn.SiLU())

        self.halt_head = nn.Linear(dh, 1)
        self.route_head = nn.Linear(dh, cfg.route_options)
        self.calib_head = nn.Linear(dh, cfg.n_confidence_bins)
        if cfg.evidential:
            self.evid_head = nn.Linear(dh, 4)
        else:
            self.evid_head = nn.Linear(dh, 1)

        vlayers = []
        d = d_model * 2
        for _ in range(cfg.verifier_layers):
            vlayers += [nn.Linear(d, dh), nn.SiLU()]
            d = dh
        # No bias on the output: the verifier is trained by a DIFFERENCE of two
        # scores (contrastive, with in-batch negatives), and a shared additive
        # constant cancels exactly in that difference. A bias here would be an
        # unidentifiable parameter that never receives gradient.
        vlayers += [nn.Linear(d, 1, bias=False)]
        self.verifier = nn.Sequential(*vlayers)

        with torch.no_grad():
            # Start biased toward CONTINUING. A zero or positive halt bias is
            # reported to collapse the majority of runs into an inescapable
            # shallow-halt equilibrium (arXiv:2604.21999).
            self.halt_head.bias.fill_(halt_bias_init)

    # ------------------------------------------------------------------ core
    def features(self, h: torch.Tensor) -> torch.Tensor:
        """h: (B, T, D) -> pooled (B, dh). Mean-pool is deliberate: halting is
        a property of the whole state, not of one position."""
        return self.trunk(self.norm(h).mean(dim=1))

    def step_halt(self, h: torch.Tensor) -> torch.Tensor:
        """<= v7 halting: one probability per SEQUENCE from the mean-pooled
        state. Reads every position, including future ones, so in a decoder
        the PonderNet weighting it produces is not causal."""
        return torch.sigmoid(self.halt_head(self.features(h)).squeeze(-1))

    def step_halt_tokens(self, h: torch.Tensor) -> torch.Tensor:
        """v8 halting: one probability per POSITION from that position's
        state only (same weights as step_halt, no pooling). (B, T)"""
        return torch.sigmoid(self.halt_head(self.trunk(self.norm(h))).squeeze(-1))

    def route(self, h: torch.Tensor) -> torch.Tensor:
        return torch.log_softmax(self.route_head(self.features(h)), dim=-1)

    # ---------------------------------------------------------- uncertainty
    def evidential(self, h: torch.Tensor) -> dict:
        f = self.features(h)
        if not self.cfg.evidential:
            return {"logit": self.evid_head(f).squeeze(-1)}
        mu, lognu, logalpha, logbeta = self.evid_head(f).chunk(4, dim=-1)
        nu = F.softplus(lognu) + 1e-6
        alpha = F.softplus(logalpha) + 1.0 + 1e-6
        beta = F.softplus(logbeta) + 1e-6
        aleatoric = beta / (alpha - 1.0)
        epistemic = beta / (nu * (alpha - 1.0))
        return {
            "mu": mu.squeeze(-1), "nu": nu.squeeze(-1),
            "alpha": alpha.squeeze(-1), "beta": beta.squeeze(-1),
            "aleatoric": aleatoric.squeeze(-1), "epistemic": epistemic.squeeze(-1),
        }

    def calibration_logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.calib_head(self.features(h))

    # -------------------------------------------------------------- verifier
    def score(self, context: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        """Energy of a candidate given a context. Lower = better. (B,)"""
        c = self.norm(context).mean(dim=1)
        k = self.norm(candidate).mean(dim=1)
        return self.verifier(torch.cat([c, k], dim=-1)).squeeze(-1)

    # --------------------------------------------------------------- forward
    def forward(self, h: torch.Tensor) -> dict:
        f = self.features(h)
        out = {
            "halt_lambda": torch.sigmoid(self.halt_head(f).squeeze(-1)),
            "route_logprobs": torch.log_softmax(self.route_head(f), dim=-1),
            "calibration_logits": self.calib_head(f),
        }
        out.update(self.evidential(h))
        return out
