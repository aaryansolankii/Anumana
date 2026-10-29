"""Global workspace: a hard capacity bottleneck between specialist modules.

The mechanism, stripped of the cognitive-science vocabulary, is this: every
module may propose content, but only `n_slots` vectors survive, and every
module reads the same surviving set. The competition is implemented the way
slot attention does it -- the attention softmax is normalised over SLOTS, not
over tokens, so tokens compete for a fixed budget of slots rather than each
slot independently pooling whatever it likes.

That inversion is the whole claim. A cross-attention layer whose softmax runs
the usual way is not a bottleneck: it is just pooling.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from .config import WorkspaceConfig
from .primitives import RMSNorm


class GlobalWorkspace(nn.Module):
    def __init__(self, d_model: int, cfg: WorkspaceConfig, norm_eps: float = 1e-5,
                 stochastic_slots: bool = False):
        super().__init__()
        self.cfg = cfg
        self.stochastic_slots = stochastic_slots
        self.d_model = d_model
        self.n_slots = cfg.n_slots
        self.n_heads = cfg.n_heads
        assert d_model % cfg.n_heads == 0
        self.d_head = d_model // cfg.n_heads

        self.slot_init_mu = nn.Parameter(torch.randn(cfg.n_slots, d_model) * 0.02)
        # sigma exists only in the stochastic-init ablation arm; with
        # deterministic init it would be a parameter that never moves
        self.slot_init_logsigma = (
            nn.Parameter(torch.full((cfg.n_slots, d_model), -3.0)) if stochastic_slots else None)

        # --- write path (tokens -> slots), competitive ----------------------
        self.norm_in = RMSNorm(d_model, norm_eps)
        self.norm_slots = RMSNorm(d_model, norm_eps)
        self.q_slots = nn.Linear(d_model, d_model, bias=False)
        self.k_in = nn.Linear(d_model, d_model, bias=False)
        self.v_in = nn.Linear(d_model, d_model, bias=False)
        self.gru = nn.GRUCell(d_model, d_model) if cfg.slot_gate else None
        self.write_mlp = nn.Sequential(
            RMSNorm(d_model, norm_eps),
            nn.Linear(d_model, 2 * d_model, bias=False),
            nn.SiLU(),
            nn.Linear(2 * d_model, d_model, bias=False),
        )

        # --- broadcast path (slots -> tokens), ordinary ---------------------
        self.norm_bcast = RMSNorm(d_model, norm_eps)
        self.q_tok = nn.Linear(d_model, d_model, bias=False)
        self.k_slots = nn.Linear(d_model, d_model, bias=False)
        self.v_slots = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        # Broadcasting is not free: a purpose-built ablation reports that
        # workspace broadcast amplifies internal noise even while the lesion
        # of the workspace collapses information access (arXiv:2512.19155).
        # A learned per-channel gate, initialised near zero, lets the model pay
        # for broadcast only where it earns its keep.
        self.bcast_gate = nn.Parameter(torch.full((d_model,), -2.0))

        self.scale = self.d_head ** -0.5

    # ------------------------------------------------------------------
    def init_slots(self, batch: int, device, dtype, generator=None,
                   stochastic: bool = False) -> torch.Tensor:
        mu = self.slot_init_mu[None].expand(batch, -1, -1).to(dtype)
        if not stochastic or self.slot_init_logsigma is None:
            return mu
        sigma = self.slot_init_logsigma.exp()[None].expand(batch, -1, -1)
        eps = torch.randn(mu.shape, device=device, dtype=dtype, generator=generator)
        return (mu + sigma * eps).to(dtype)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        return x.view(B, N, self.n_heads, self.d_head).transpose(1, 2)

    # ------------------------------------------------------------------
    def write(
        self,
        slots: torch.Tensor,            # (B, S, D)
        tokens: torch.Tensor,           # (B, T, D)
        key_padding_mask: Optional[torch.Tensor] = None,   # (B, T) True = keep
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = tokens.shape
        S = slots.shape[1]
        h = self.norm_in(tokens)
        k = self._split(self.k_in(h))                   # (B, H, T, dh)
        v = self._split(self.v_in(h))

        attn_last = None
        for _ in range(self.cfg.n_write_iters):
            q = self._split(self.q_slots(self.norm_slots(slots)))   # (B, H, S, dh)
            logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B,H,S,T)
            logits = logits / self.cfg.write_temperature
            if key_padding_mask is not None:
                logits = logits.masked_fill(~key_padding_mask[:, None, None, :], float("-inf"))

            # COMPETITION: normalise over slots, so slots compete for each token
            attn = torch.softmax(logits.float(), dim=2).to(logits.dtype)
            # then make each slot a weighted mean over the tokens it won
            denom = attn.sum(dim=-1, keepdim=True) + 1e-8
            upd = torch.matmul(attn / denom, v)                      # (B,H,S,dh)
            upd = upd.transpose(1, 2).reshape(B, S, D)

            if self.gru is not None:
                slots = self.gru(upd.reshape(B * S, D), slots.reshape(B * S, D)).view(B, S, D)
            else:
                slots = slots + upd
            slots = slots + self.write_mlp(slots)
            attn_last = attn
        return slots, attn_last

    # ------------------------------------------------------------------
    def broadcast(self, tokens: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        B, T, D = tokens.shape
        q = self._split(self.q_tok(self.norm_bcast(tokens)))
        k = self._split(self.k_slots(slots))
        v = self._split(self.v_slots(slots))
        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale   # (B,H,T,S)
        attn = torch.softmax(logits.float(), dim=-1).to(logits.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, T, D)
        return torch.sigmoid(self.bcast_gate) * self.out_proj(out)

    # ------------------------------------------------------------------
    def forward(self, tokens, slots=None, key_padding_mask=None):
        if slots is None:
            slots = self.init_slots(tokens.shape[0], tokens.device, tokens.dtype)
        slots, attn = self.write(slots, tokens, key_padding_mask)
        tokens = tokens + self.broadcast(tokens, slots)
        return tokens, slots, attn

    # ------------------------------------------------------------------
    @staticmethod
    def competition_stats(attn: torch.Tensor) -> dict:
        """Diagnostics for whether the bottleneck is actually binding.

        `slot_usage_entropy` near log(S) means every slot wins a similar share
        of tokens; near 0 means one slot absorbed everything (collapse).
        """
        share = attn.detach().mean(dim=(0, 1, 3))   # (S,)
        share = share / (share.sum() + 1e-9)
        S = share.numel()
        ent = float(-(share * (share + 1e-9).log()).sum())
        return {
            "slot_share": share.detach(),
            "slot_usage_entropy": ent,
            "max_entropy": float(torch.log(torch.tensor(float(S)))),
            "collapse_ratio": float(share.max() * S),
        }
