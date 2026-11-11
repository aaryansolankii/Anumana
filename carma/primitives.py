"""Backbone primitives, written from scratch.

No `nn.MultiheadAttention`, no `nn.Transformer`, no fused SDPA by default -- the
attention is an explicit matmul/softmax so every tensor in the reasoning path is
inspectable by the verification suite.

Contents
--------
RMSNorm                 pre-norm, no mean subtraction, learned gain
RotaryCache             precomputed cos/sin tables for RoPE
GroupedQueryAttention   n_heads queries over n_kv_heads key/value groups, optional QK-norm
SwiGLU                  gated feed-forward
MoEFeedForward          top-k routed experts + shared expert, auxiliary-loss-free balancing
TransformerBlock        pre-norm residual block, dense or MoE
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import BackboneConfig


# ---------------------------------------------------------------------------
# normalisation
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """Root-mean-square layer norm (Zhang & Sennrich, 2019)."""

    def __init__(self, dim: int, eps: float = 1e-5, elementwise: bool = True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if elementwise else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()
        out = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        out = out.to(dtype)
        if self.weight is not None:
            out = out * self.weight
        return out


# ---------------------------------------------------------------------------
# rotary position embedding
# ---------------------------------------------------------------------------
class RotaryCache(nn.Module):
    """Precomputed RoPE tables (Su et al., 2021), NeoX-style half-split."""

    def __init__(self, d_head: int, max_seq_len: int, theta: float = 500_000.0):
        super().__init__()
        assert d_head % 2 == 0, "RoPE needs an even head dimension"
        self.d_head = d_head
        inv_freq = 1.0 / (theta ** (torch.arange(0, d_head, 2).float() / d_head))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)              # (T, d_head/2)
        emb = torch.cat((freqs, freqs), dim=-1)       # (T, d_head)
        self.register_buffer("cos", emb.cos()[None, None], persistent=False)
        self.register_buffer("sin", emb.sin()[None, None], persistent=False)

    def get(self, seq_len: int, offset: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        return (self.cos[:, :, offset:offset + seq_len],
                self.sin[:, :, offset:offset + seq_len])


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, Dh); cos/sin: (1, 1, T, Dh)."""
    return x * cos + rotate_half(x) * sin


# ---------------------------------------------------------------------------
# attention
# ---------------------------------------------------------------------------
class GroupedQueryAttention(nn.Module):
    """GQA (Ainslie et al., 2023): n_heads queries share n_kv_heads KV groups."""

    def __init__(self, cfg: BackboneConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.d_head = cfg.d_head
        self.scale = 1.0 / math.sqrt(cfg.d_head)

        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_head, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.d_head, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.d_head, bias=False)
        self.wo = nn.Linear(cfg.n_heads * cfg.d_head, cfg.d_model, bias=False)

        self.qk_norm = cfg.qk_norm
        if cfg.qk_norm:
            self.q_norm = RMSNorm(cfg.d_head, cfg.norm_eps)
            self.k_norm = RMSNorm(cfg.d_head, cfg.norm_eps)
        self.drop = nn.Dropout(cfg.dropout)

        # An explicit, position-free sink the model can always attend to. Left
        # implicit, a transformer manufactures one out of whatever token sits
        # at position 0 and uses it as a key bias; allocating it deliberately
        # keeps that mechanism out of the content representation.
        self.attn_impl = cfg.attn_impl
        self.use_sink = cfg.attention_sink
        if cfg.attention_sink:
            self.sink_k = nn.Parameter(torch.zeros(1, cfg.n_kv_heads, 1, cfg.d_head))
            self.sink_v = nn.Parameter(torch.zeros(1, cfg.n_kv_heads, 1, cfg.d_head))

    @staticmethod
    def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
        if n_rep == 1:
            return x
        b, h, t, d = x.shape
        return x[:, :, None].expand(b, h, n_rep, t, d).reshape(b, h * n_rep, t, d)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        return_weights: bool = False,
    ):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)

        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # the sink is prepended AFTER RoPE: it carries no position
        if self.use_sink:
            k = torch.cat([self.sink_k.expand(B, -1, -1, -1).to(k.dtype), k], dim=2)
            v = torch.cat([self.sink_v.expand(B, -1, -1, -1).to(v.dtype), v], dim=2)

        k = self._repeat_kv(k, self.n_rep)
        v = self._repeat_kv(v, self.n_rep)

        if attn_mask is not None and self.use_sink:
            # the sink is visible from every position
            attn_mask = torch.cat([torch.zeros_like(attn_mask[..., :1]), attn_mask], dim=-1)

        if self.attn_impl == "sdpa" and not return_weights:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask,
                dropout_p=self.drop.p if self.training else 0.0)
            out = out.transpose(1, 2).reshape(B, T, -1)
            return self.wo(out), None

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale   # (B, H, T, T[+1])
        if attn_mask is not None:
            scores = scores + attn_mask
        w = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        w = self.drop(w)
        out = torch.matmul(w, v).transpose(1, 2).reshape(B, T, -1)
        out = self.wo(out)
        return (out, w) if return_weights else (out, None)


def causal_mask(T: int, device, dtype) -> torch.Tensor:
    m = torch.full((T, T), torch.finfo(dtype).min, device=device, dtype=dtype)
    return torch.triu(m, diagonal=1)[None, None]


# ---------------------------------------------------------------------------
# feed-forward
# ---------------------------------------------------------------------------
class SwiGLU(nn.Module):
    """Gated FFN (Shazeer, 2020): (silu(W1 x) * W3 x) W2."""

    def __init__(self, d_model: int, d_hidden: int, dropout: float = 0.0):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_hidden, bias=False)
        self.w3 = nn.Linear(d_model, d_hidden, bias=False)
        self.w2 = nn.Linear(d_hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class MoEFeedForward(nn.Module):
    """Top-k routed experts with a shared expert and bias-based load balancing.

    Routing scores are sigmoids (not a softmax over experts), and the balancing
    bias is added ONLY to the selection scores, never to the combining weights,
    so balancing introduces no gradient term in the loss.
    """

    def __init__(self, cfg: BackboneConfig):
        super().__init__()
        self.n_experts = cfg.n_routed_experts
        self.top_k = cfg.n_active_experts
        self.n_shared = cfg.n_shared_experts
        self.bias_rate = cfg.moe_bias_update_rate

        d_exp = cfg.ffn_hidden // max(1, cfg.n_active_experts + cfg.n_shared_experts)
        d_exp = max(32, (d_exp // 32) * 32)
        self.d_expert_hidden = d_exp

        self.gate = nn.Linear(cfg.d_model, cfg.n_routed_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLU(cfg.d_model, d_exp, cfg.dropout) for _ in range(cfg.n_routed_experts)]
        )
        self.shared = (
            SwiGLU(cfg.d_model, d_exp * cfg.n_shared_experts, cfg.dropout)
            if cfg.n_shared_experts > 0 else None
        )
        # not parameters: updated by a rule, not by a gradient
        self.exact_compute = bool(getattr(cfg, "moe_exact_compute", False))
        self.register_buffer("expert_bias", torch.zeros(cfg.n_routed_experts))
        self.register_buffer("load_ema", torch.full((cfg.n_routed_experts,), 1.0 / cfg.n_routed_experts))

    def forward(self, x: torch.Tensor):
        B, T, D = x.shape
        flat = x.reshape(-1, D)
        n_tok = flat.shape[0]

        gate_logits = self.gate(flat)                              # (N, E)
        scores = torch.sigmoid(gate_logits)
        sel_scores = scores + self.expert_bias                     # selection only
        topv, topi = torch.topk(sel_scores, self.top_k, dim=-1)    # (N, k)
        weights = torch.gather(scores, 1, topi)                    # unbiased weights
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-9)

        out = torch.zeros_like(flat)
        counts = torch.zeros(self.n_experts, device=x.device, dtype=scores.dtype)
        if self.exact_compute:
            # every expert on every token; unrouted contributions weighted 0
            w_full = torch.zeros(n_tok, self.n_experts, device=x.device, dtype=weights.dtype)
            w_full.scatter_add_(1, topi, weights)
            for e in range(self.n_experts):
                counts[e] = (topi == e).sum()
                out = out + self.experts[e](flat) * w_full[:, e:e + 1].to(flat.dtype)
        for e in (range(self.n_experts) if not self.exact_compute else ()):
            tok_idx, slot_idx = (topi == e).nonzero(as_tuple=True)
            counts[e] = tok_idx.numel()
            if tok_idx.numel() == 0:
                continue
            w = weights[tok_idx, slot_idx].unsqueeze(-1)
            out.index_add_(0, tok_idx, self.experts[e](flat[tok_idx]) * w)

        if self.shared is not None:
            out = out + self.shared(flat)

        frac = counts / max(1, n_tok * self.top_k)
        with torch.no_grad():
            self.load_ema.mul_(0.99).add_(0.01 * frac)
        p = scores.detach().mean(0)
        p = p / (p.sum() + 1e-9)
        stats = {
            "load_fraction": frac.detach(),
            "routing_entropy": float(-(p * (p + 1e-9).log()).sum()),
            "max_over_mean_load": float(frac.max() * self.n_experts),
            "n_dead_experts": int((counts == 0).sum()),
            # router z-loss: keeps the router logits from drifting large, which
            # is the documented source of MoE training instability. Differentiable,
            # unlike the other entries here.
            "z_loss": torch.logsumexp(gate_logits, dim=-1).pow(2).mean(),
        }
        return out.view(B, T, D), stats

    @torch.no_grad()
    def update_balance_bias(self) -> None:
        """Called by the (hypothetical) optimiser step, not by autograd."""
        target = 1.0 / self.n_experts
        self.expert_bias += self.bias_rate * torch.sign(target - self.load_ema)


# ---------------------------------------------------------------------------
# block
# ---------------------------------------------------------------------------
class TransformerBlock(nn.Module):
    def __init__(self, cfg: BackboneConfig, use_moe: bool = False):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = GroupedQueryAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.is_moe = use_moe
        self.ffn = MoEFeedForward(cfg) if use_moe else SwiGLU(cfg.d_model, cfg.ffn_hidden, cfg.dropout)

    def forward(self, x, cos, sin, attn_mask=None, return_weights=False):
        a, w = self.attn(self.attn_norm(x), cos, sin, attn_mask, return_weights)
        x = x + a
        h = self.ffn_norm(x)
        if self.is_moe:
            f, stats = self.ffn(h)
        else:
            f, stats = self.ffn(h), None
        return x + f, stats, w


def build_stack(cfg: BackboneConfig, n_layers: int, moe_offset: int = 0) -> nn.ModuleList:
    """Interleave MoE layers at the configured frequency."""
    layers = []
    for i in range(n_layers):
        use_moe = cfg.use_moe and ((i + moe_offset) % cfg.moe_every == cfg.moe_every - 1)
        layers.append(TransformerBlock(cfg, use_moe=use_moe))
    return nn.ModuleList(layers)
