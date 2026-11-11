"""Global workspace: a hard capacity bottleneck between specialist modules.

The mechanism, stripped of the cognitive-science vocabulary, is this: every
module may propose content, but only `n_slots` vectors survive, and every
module reads the same surviving set. The competition is implemented the way
slot attention does it -- the attention softmax is normalised over SLOTS, not
over tokens, so tokens compete for a fixed budget of slots rather than each
slot independently pooling whatever it likes.

That inversion is the whole claim. A cross-attention layer whose softmax runs
the usual way is not a bottleneck: it is just pooling.

CAUSALITY (v8)
--------------
Up to v7 the write was the Slot Attention update: every slot became a weighted
mean over ALL T tokens and the result was broadcast back to EVERY position. In
a decoder that hands each position the content of every later token, including
the answer it is asked to predict (ABC 2110.02488 app. A.5, Luna 2106.01540 and
Perceiver AR 2202.07765 document the same leak class). v8 replaces it, for
every decoder, with a PREFIX-CUMULATIVE write that gives each position t its
own slot state built from tokens <= t:

    query      q_s        from the position-independent initial slots (one
                          write iteration), so the competition softmax over
                          slots is a per-token quantity:
                          w_{s,j} = softmax_s(q_s . k_j / sqrt(d) / temp)
    write      slots_{t,s} = prev_{t,s} + sum_{j<=t} w_{s,j} v_j / sum_{j<=t} w_{s,j}
                          (cumulative attention-weighted mean, normalised by
                          the cumulative attention mass of slot s)
    refine     slots_{t,s} += write_mlp(slots_{t,s})      (per position)
    broadcast  position t attends over ITS OWN S slots, slots_t.

`prev` is the per-position slot state from the previous visit (a later loop of
the looped core, or the next workspace layer of the dense arm); the first visit
starts every position from the initial slots. Queries always come from the
initial slots, never from `prev`: a query that depended on the carried state
would make the competition for token j differ between reading positions t,
which destroys the cumulative-sum factorisation (exact causal cost
O(T^2 * S * D) instead of O(T * S * D)).

Disabled in causal mode, deliberately:
  * extra write iterations (n_write_iters > 1). Iteration 2 queries with the
    slots produced by iteration 1, which are per position, so the same
    factorisation argument applies; an exact causal version is O(T^2 S D).
  * the GRU slot gate. With a single iteration and position-independent
    queries the GRU is a gated residual over a (B*T*S, D) batch: causal, but
    3x the O(T S D) activation memory for a role (integrating ACROSS write
    iterations, its job in Slot Attention) that no longer exists; the residual
    plus write_mlp already provide the update.

Memory: the slot state, the cumulative numerator and the write-MLP hidden are
each O(T * S * D) per visit (B * T * S * D values per batch), versus O(S * D)
for the non-causal write -- a factor of T more than v7.

write_mode = "perceiver" (control): softmax over TOKENS j <= t for each slot,
no competition between slots (Perceiver / ISAB-style bottleneck at the same
slot count, same parameters). Computed exactly with a causally masked
attention whose queries are the (slot, reading-position) pairs.

The non-causal module remains for encoder-style use only. Decoders construct
it with decoder=True, which raises unless allow_noncausal_legacy=True -- passed
by exactly one caller, the checkpoint audit that reloads pre-v8 weights.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import WorkspaceConfig
from .primitives import RMSNorm


class GlobalWorkspace(nn.Module):
    def __init__(self, d_model: int, cfg: WorkspaceConfig, norm_eps: float = 1e-5,
                 stochastic_slots: bool = False, decoder: bool = False,
                 allow_noncausal_legacy: bool = False):
        super().__init__()
        self.cfg = cfg
        self.causal = bool(getattr(cfg, "causal", False))
        self.write_mode = getattr(cfg, "write_mode", "competition")
        if self.write_mode not in ("competition", "perceiver"):
            raise ValueError(f"workspace.write_mode={self.write_mode!r}")
        self.causal_mlp = getattr(cfg, "causal_mlp", "slot")
        if self.causal_mlp not in ("slot", "token"):
            raise ValueError(f"workspace.causal_mlp={self.causal_mlp!r}")
        if not self.causal and self.write_mode != "competition":
            raise ValueError("write_mode='perceiver' exists only in causal mode")
        if decoder and not self.causal and not allow_noncausal_legacy:
            raise ValueError(
                "the non-causal workspace writes every slot from ALL positions and broadcasts "
                "it to every position: in a decoder each position can read future tokens. "
                "Set workspace.causal=True. (allow_noncausal_legacy exists only so the audit "
                "can reload pre-v8 checkpoints.)")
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
        self.gru = nn.GRUCell(d_model, d_model) if (cfg.slot_gate and not self.causal) else None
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

    @staticmethod
    def last(slots: torch.Tensor) -> torch.Tensor:
        """(B, S, D) slot set at the LAST position (or the global set in
        non-causal mode). For consumers that need one set per sequence."""
        return slots[:, -1] if slots.dim() == 4 else slots

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        return x.view(B, N, self.n_heads, self.d_head).transpose(1, 2)

    # ------------------------------------------------------------------
    def write(
        self,
        slots: torch.Tensor,            # (B, S, D) initial, or (B, T, S, D) per position
        tokens: torch.Tensor,           # (B, T, D)
        key_padding_mask: Optional[torch.Tensor] = None,   # (B, T) True = keep
        query_slots: Optional[torch.Tensor] = None,        # (B, S, D), causal mode
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if not self.causal:
            return self._write_global(slots, tokens, key_padding_mask)
        return self._write_causal(slots, tokens, key_padding_mask, query_slots)

    # ---- v8: per-position, prefix-cumulative ---------------------------
    def _write_causal(self, slots, tokens, key_padding_mask, query_slots):
        B, T, D = tokens.shape
        S, H, dh = self.n_slots, self.n_heads, self.d_head
        if slots.dim() == 3:                        # first visit: every position starts at init
            q_src = slots if query_slots is None else query_slots
            state = slots[:, None].expand(B, T, S, D)
        else:
            assert slots.shape[1] == T, "per-position slots must match the sequence length"
            q_src = (query_slots if query_slots is not None
                     else self.slot_init_mu[None].expand(B, -1, -1).to(tokens.dtype))
            state = slots
        h = self.norm_in(tokens)
        k = self._split(self.k_in(h))                                   # (B, H, T, dh)
        v_tok = self.v_in(h)
        if self.causal_mlp == "token":
            v_tok = v_tok + self.write_mlp(v_tok)                       # per token, O(T D^2)
        v = self._split(v_tok)
        q = self._split(self.q_slots(self.norm_slots(q_src)))           # (B, H, S, dh)
        logits = torch.matmul(q, k.transpose(-2, -1)) * (self.scale / self.cfg.write_temperature)
        attn = None
        if self.write_mode == "competition":
            # per-token competition: softmax over the SLOT axis -- local to token j
            w = torch.softmax(logits.float(), dim=2)                    # (B, H, S, T)
            if key_padding_mask is not None:
                w = w * key_padding_mask[:, None, None, :].to(w.dtype)
            num = torch.cumsum(w[..., None] * v.float()[:, :, None], dim=3)   # (B,H,S,T,dh)
            den = torch.cumsum(w, dim=3)[..., None]
            upd = (num / (den + 1e-8)).to(tokens.dtype)
            attn = w.to(tokens.dtype)
        else:
            # Perceiver control: softmax over tokens j <= t per slot. Queries are
            # (slot, reading position) pairs; the boolean mask admits key j for
            # reading position t iff j <= t. Masked keys get exactly zero weight.
            qq = q[:, :, :, None, :].expand(B, H, S, T, dh).reshape(B, H, S * T, dh)
            allow = torch.ones(T, T, dtype=torch.bool, device=tokens.device).tril()
            allow = allow[None].expand(S, T, T).reshape(S * T, T)
            if key_padding_mask is not None:
                allow = allow[None, None] & key_padding_mask[:, None, None, :]
            upd = F.scaled_dot_product_attention(
                qq, k, v, attn_mask=allow, scale=self.scale / self.cfg.write_temperature)
            upd = upd.view(B, H, S, T, dh)
        upd = upd.permute(0, 3, 2, 1, 4).reshape(B, T, S, D)            # (B, T, S, D)
        state = state + upd
        if self.causal_mlp == "slot":
            state = state + self.write_mlp(state)                       # per (t, s), O(T S D^2)
        return state, attn

    # ---- <= v7: global (encoder-style; leaks in a decoder) -------------
    def _write_global(self, slots, tokens, key_padding_mask):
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
        H, dh = self.n_heads, self.d_head
        q = self.q_tok(self.norm_bcast(tokens))
        if slots.dim() == 4:
            # Position t reads only its own slot state slots[:, t]. Computed
            # WITHOUT projecting the (T, S) slot states: for head h,
            #   q_h . (Wk_h s) = (Wk_h^T q_h) . s      and
            #   sum_s a_s (Wv_h s) = Wv_h (sum_s a_s s),
            # an exact identity that costs O(T D^2 + T H S D) instead of the
            # O(T S D^2) of applying k_slots / v_slots to every (t, s) state.
            qh = q.view(B, T, H, dh)
            Wk = self.k_slots.weight.view(H, dh, D)
            Wv = self.v_slots.weight.view(H, dh, D)
            qt = torch.einsum("bthd,hde->bthe", qh, Wk)                  # (B, T, H, D)
            logits = torch.einsum("bthe,btse->bths", qt, slots) * self.scale
            attn = torch.softmax(logits.float(), dim=-1).to(logits.dtype)
            mix = torch.einsum("bths,btse->bthe", attn, slots)          # (B, T, H, D)
            out = torch.einsum("bthe,hde->bthd", mix, Wv).reshape(B, T, D)
        else:
            qh = self._split(q)
            k = self._split(self.k_slots(slots))
            v = self._split(self.v_slots(slots))
            logits = torch.matmul(qh, k.transpose(-2, -1)) * self.scale   # (B,H,T,S)
            attn = torch.softmax(logits.float(), dim=-1).to(logits.dtype)
            out = torch.matmul(attn, v).transpose(1, 2).reshape(B, T, D)
        return torch.sigmoid(self.bcast_gate) * self.out_proj(out)

    # ------------------------------------------------------------------
    def forward(self, tokens, slots=None, key_padding_mask=None, query_slots=None):
        if slots is None:
            slots = self.init_slots(tokens.shape[0], tokens.device, tokens.dtype)
        slots, attn = self.write(slots, tokens, key_padding_mask, query_slots=query_slots)
        tokens = tokens + self.broadcast(tokens, slots)
        return tokens, slots, attn

    # ------------------------------------------------------------------
    @staticmethod
    def competition_stats(attn: Optional[torch.Tensor]) -> dict:
        """Diagnostics for whether the bottleneck is actually binding.

        `slot_usage_entropy` near log(S) means every slot wins a similar share
        of tokens; near 0 means one slot absorbed everything (collapse).
        Empty for the Perceiver control (no competition to measure).
        """
        if attn is None:
            return {}
        share = attn.detach().float().mean(dim=(0, 1, 3))   # (S,)
        share = share / (share.sum() + 1e-9)
        S = share.numel()
        ent = float(-(share * (share + 1e-9).log()).sum())
        return {
            "slot_share": share.detach(),
            "slot_usage_entropy": ent,
            "max_entropy": float(torch.log(torch.tensor(float(S)))),
            "collapse_ratio": float(share.max() * S),
        }
