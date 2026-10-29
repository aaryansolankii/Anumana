"""Episodic key-value memory with top-k retrieval and surprise-gated writes.

Design notes
------------
The store itself (keys, values, usage) is a set of BUFFERS, not parameters:
it is state, not weights, and it is detached from the autograd graph in the
same way Memorizing-Transformer-style external memories are.

That raises an obvious problem -- if reads only ever touch detached storage,
the write-gate parameters receive no gradient from the language-modelling
loss and are effectively untrainable. The fix used here is a write-then-read
path: during training the candidate entry produced at the current step is
concatenated onto the retrieved set before the read softmax, scaled by the
write gate. The gate therefore gets gradient exactly when writing something
would have helped the current prediction, which is the signal you actually
want it trained on.

A standing caution from the literature: external memory modules of this shape
have repeatedly been shown to be removable without measurable loss once the
backbone is strong enough. This module is included because episodic recall is
part of the architecture's stated purpose, but it is the first component that
should face an ablation.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MemoryConfig
from .primitives import RMSNorm


class EpisodicMemory(nn.Module):
    def __init__(self, d_model: int, cfg: MemoryConfig, norm_eps: float = 1e-5):
        super().__init__()
        self.cfg = cfg
        self.norm = RMSNorm(d_model, norm_eps)
        self.q_proj = nn.Linear(d_model, cfg.d_key, bias=False)
        self.k_proj = nn.Linear(d_model, cfg.d_key, bias=False)
        self.v_proj = nn.Linear(d_model, cfg.d_value, bias=False)
        self.out_proj = nn.Linear(cfg.d_value, d_model, bias=False)
        self.read_gate = nn.Linear(d_model, 1)
        self.write_gate = nn.Linear(d_model, 1)
        # Inverse temperature for the cosine-similarity softmax. At exp(0)=1 the
        # softmax over similarities in [-1, 1] is nearly uniform, so a top-k read
        # returns the MEAN of k entries rather than the matching one -- an exact
        # read-after-write becomes impossible. exp(3) ~ 20 is the usual scale for
        # cosine retrieval and makes the read sharp from the first step.
        self.log_temp = nn.Parameter(torch.tensor(3.0))
        if cfg.surprise_gated:
            self.surprise_w = nn.Parameter(torch.tensor(1.0))

        self.register_buffer("mem_keys", torch.zeros(cfg.n_slots, cfg.d_key))
        self.register_buffer("mem_values", torch.zeros(cfg.n_slots, cfg.d_value))
        self.register_buffer("mem_filled", torch.zeros(cfg.n_slots, dtype=torch.bool))
        self.register_buffer("mem_age", torch.zeros(cfg.n_slots))
        self.register_buffer("write_ptr", torch.zeros((), dtype=torch.long))
        with torch.no_grad():
            self.write_gate.bias.fill_(cfg.write_gate_bias)

    # ------------------------------------------------------------------ util
    @torch.no_grad()
    def reset(self) -> None:
        self.mem_keys.zero_()
        self.mem_values.zero_()
        self.mem_filled.zero_()
        self.mem_age.zero_()
        self.write_ptr.zero_()

    @property
    def n_filled(self) -> int:
        return int(self.mem_filled.sum())

    # ----------------------------------------------------------------- write
    @torch.no_grad()
    def commit(self, keys: torch.Tensor, values: torch.Tensor, gate: torch.Tensor,
               threshold: float = 0.5) -> int:
        """Persist entries whose gate exceeds `threshold`, LRU-evicting."""
        keys = keys.reshape(-1, self.cfg.d_key)
        values = values.reshape(-1, self.cfg.d_value)
        gate = gate.reshape(-1)
        sel = (gate > threshold).nonzero(as_tuple=True)[0]
        self.mem_age += 1
        for i in sel.tolist():
            if bool(self.mem_filled.all()):
                slot = int(torch.argmax(self.mem_age))
            else:
                slot = int(self.write_ptr)
                self.write_ptr += 1
            self.mem_keys[slot] = keys[i]
            self.mem_values[slot] = values[i]
            self.mem_filled[slot] = True
            self.mem_age[slot] = 0
        return int(sel.numel())

    # ------------------------------------------------------------------ read
    def read(self, query: torch.Tensor, extra_keys=None, extra_values=None):
        """query: (B, T, d_key) -> (read (B,T,d_value), attn stats)"""
        B, T, _ = query.shape
        q = F.normalize(query, dim=-1)

        keys, values, mask = self.mem_keys, self.mem_values, self.mem_filled
        kk = F.normalize(keys, dim=-1)[None].expand(B, -1, -1)
        vv = values[None].expand(B, -1, -1)
        valid = mask[None, None, :].expand(B, T, -1)

        sim = torch.einsum("btd,bmd->btm", q, kk)
        sim = sim.masked_fill(~valid, float("-inf"))

        if extra_keys is not None:
            ek = F.normalize(extra_keys, dim=-1)
            esim = torch.einsum("btd,bsd->bts", q, ek)
            sim = torch.cat([sim, esim], dim=-1)
            vv = torch.cat([vv, extra_values], dim=1)

        k = min(self.cfg.top_k, sim.shape[-1])
        topv, topi = torch.topk(sim, k, dim=-1)
        finite = torch.isfinite(topv)
        topv = torch.where(finite, topv, torch.full_like(topv, -1e4))
        w = torch.softmax(topv * self.log_temp.exp(), dim=-1)
        w = w * finite.to(w.dtype)
        w = w / (w.sum(-1, keepdim=True) + 1e-9)

        gathered = torch.gather(
            vv[:, None].expand(-1, T, -1, -1), 2,
            topi[..., None].expand(-1, -1, -1, vv.shape[-1]),
        )
        read = (w[..., None] * gathered).sum(dim=2)
        stats = {"hit_fraction": float(finite.float().mean()),
                 "mean_top1_sim": float(topv[..., 0].mean())}
        return read, stats

    # --------------------------------------------------------------- forward
    def forward(self, h: torch.Tensor, surprise: Optional[torch.Tensor] = None,
                commit: bool = False):
        """h: (B, T, d_model). Returns a residual update plus diagnostics."""
        hn = self.norm(h)
        q = self.q_proj(hn)
        cand_k = self.k_proj(hn)
        cand_v = self.v_proj(hn)

        g_logit = self.write_gate(hn).squeeze(-1)
        if self.cfg.surprise_gated and surprise is not None:
            g_logit = g_logit + self.surprise_w * surprise
        g_write = torch.sigmoid(g_logit)                      # (B, T)

        # write-then-read: candidate entries join the retrieval set, scaled by
        # the gate, so the gate receives gradient from the task loss
        read, stats = self.read(q, extra_keys=cand_k,
                                extra_values=cand_v * g_write[..., None])

        g_read = torch.sigmoid(self.read_gate(hn))
        out = g_read * self.out_proj(read)

        if commit:
            n = self.commit(cand_k.detach(), cand_v.detach(), g_write.detach())
            stats["n_committed"] = n
        stats["mean_write_gate"] = float(g_write.mean())
        stats["n_filled"] = self.n_filled
        return out, stats
