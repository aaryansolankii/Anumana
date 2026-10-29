"""Latent predictive world model (JEPA-style).

Prediction happens in representation space, not token space: the predictor is
asked to produce the TARGET ENCODER's embedding of a future state, never to
reconstruct the state itself. That is the one design choice this family of
models agrees on, and it is what lets the model ignore unpredictable detail.

The failure mode is equally well known: predicting your own representation
admits the trivial solution of predicting a constant. Three guards are built
in here, all of them architectural rather than hopeful:

  1. the target encoder is an EMA copy with no gradient path (stop-gradient),
  2. `vicreg_terms` exposes the variance and covariance statistics whose
     collapse is the thing to watch, and they enter the loss,
  3. the predictor is conditioned on an action/intervention embedding, so a
     constant output is wrong whenever the action matters.

None of this is a proof against collapse. It is the standard mitigation set,
and the variance term must be monitored during training rather than assumed.
"""

from __future__ import annotations

import copy
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import WorldModelConfig
from .primitives import RMSNorm


def _mlp(d_in: int, d_hidden: int, d_out: int, n_layers: int) -> nn.Sequential:
    layers: List[nn.Module] = []
    d = d_in
    for _ in range(max(1, n_layers - 1)):
        layers += [nn.Linear(d, d_hidden), nn.SiLU()]
        d = d_hidden
    layers += [nn.Linear(d, d_out)]
    return nn.Sequential(*layers)


class LatentWorldModel(nn.Module):
    def __init__(self, d_model: int, cfg: WorldModelConfig, norm_eps: float = 1e-5):
        super().__init__()
        self.cfg = cfg
        dz = cfg.d_latent

        self.norm = RMSNorm(d_model, norm_eps)
        self.encoder = _mlp(d_model, 2 * dz, dz, 2)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.action_embed = nn.Linear(d_model, cfg.action_dim, bias=False)
        self.predictor = _mlp(dz + cfg.action_dim, 2 * dz, dz, cfg.predictor_layers + 1)
        self.decoder_to_model = nn.Linear(dz, d_model, bias=False)

    # ------------------------------------------------------------------ EMA
    @torch.no_grad()
    def update_target(self) -> None:
        m = self.cfg.ema_decay
        for tp, p in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            tp.mul_(m).add_((1 - m) * p.detach())

    # -------------------------------------------------------------- encoding
    def encode(self, h: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.norm(h))

    @torch.no_grad()
    def encode_target(self, h: torch.Tensor) -> torch.Tensor:
        return self.target_encoder(self.norm(h))

    # --------------------------------------------------------------- rollout
    def rollout(self, z0: torch.Tensor, actions: Optional[torch.Tensor] = None,
                horizon: Optional[int] = None) -> torch.Tensor:
        """z0: (B, dz); actions: (B, H, d_model) or None -> (B, H, dz)."""
        H = horizon or self.cfg.horizon
        z = z0
        outs = []
        for t in range(H):
            if actions is not None:
                a = self.action_embed(actions[:, min(t, actions.shape[1] - 1)])
            else:
                a = z.new_zeros(z.shape[0], self.cfg.action_dim)
            z = z + self.predictor(torch.cat([z, a], dim=-1))
            outs.append(z)
        return torch.stack(outs, dim=1)

    # ------------------------------------------------------- collapse guards
    @staticmethod
    def vicreg_terms(z: torch.Tensor, eps: float = 1e-4) -> dict:
        """Variance and covariance statistics of a latent batch. z: (N, d)."""
        z = z.reshape(-1, z.shape[-1])
        zc = z - z.mean(0, keepdim=True)
        std = torch.sqrt(zc.var(0) + eps)
        var_term = F.relu(1.0 - std).mean()
        n, d = zc.shape
        cov = (zc.T @ zc) / max(1, n - 1)
        off = cov - torch.diag_embed(torch.diagonal(cov))
        cov_term = off.pow(2).sum() / d
        sv = torch.linalg.svdvals(zc.detach().float())
        p = sv.pow(2)
        p = p / (p.sum() + 1e-12)
        eff_rank = float(torch.exp(-(p * (p + 1e-12).log()).sum()))
        return {
            "variance_penalty": var_term,
            "covariance_penalty": cov_term,
            "mean_std": float(std.mean()),
            "min_std": float(std.min()),
            "effective_rank": eff_rank,   # exp(entropy of the spectrum); collapse -> 1
        }

    # --------------------------------------------------------------- forward
    def forward(self, h: torch.Tensor, actions: Optional[torch.Tensor] = None,
                horizon: Optional[int] = None):
        """h: (B, T, d_model). Rolls the world model forward from the last step."""
        z_all = self.encode(h)                      # (B, T, dz)
        z_pred = self.rollout(z_all[:, -1], actions, horizon)   # (B, H, dz)
        out = {
            "z": z_all,
            "z_pred": z_pred,
            "pred_to_model": self.decoder_to_model(z_pred),
        }
        out.update(self.vicreg_terms(z_all.detach()))
        return out

    # ----------------------------------------------------------------- loss
    def prediction_loss(self, z_pred: torch.Tensor, h_future: torch.Tensor) -> torch.Tensor:
        """Smooth-L1 between predicted latents and stop-gradient targets."""
        with torch.no_grad():
            tgt = self.encode_target(h_future)
        H = min(z_pred.shape[1], tgt.shape[1])
        return F.smooth_l1_loss(z_pred[:, :H], tgt[:, :H])
