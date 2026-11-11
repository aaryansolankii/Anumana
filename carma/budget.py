"""Parameter and FLOP accounting.

Parameter counts come from a real instantiation on the `meta` device, so they
are exact rather than a formula that drifts from the code. FLOPs are analytic
and written out matmul by matmul, so the numbers can be checked by hand.

Convention: one multiply-accumulate counts as 2 FLOPs. Attention score and
value matmuls are halved to account for causal masking. Only ACTIVE experts
contribute to the FLOP count; all experts contribute to the parameter count.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from .config import CarmaConfig


# ---------------------------------------------------------------- parameters
def count_parameters(cfg: CarmaConfig) -> Dict[str, int]:
    """Exact per-group counts via a meta-device instantiation (allocates no memory)."""
    from .model import CarmaModel
    with torch.device("meta"):
        m = CarmaModel(cfg, init=False, allow_noncausal_legacy=True)  # counted, never run
    return m.param_report()


# --------------------------------------------------------------------- FLOPs
def _attn_flops(D, H, Kv, dh, T):
    proj = 2 * T * (D * H * dh + 2 * D * Kv * dh + H * dh * D)
    sdpa = 2 * (2 * T * T * H * dh) * 0.5          # causal mask halves it
    return proj + sdpa


def _dense_ffn_flops(D, Fh, T):
    return 2 * T * 3 * D * Fh


def _moe_flops(D, de, E, Ea, Es, T):
    return 2 * T * (D * E + 3 * D * de * Ea + 3 * D * de * Es)


def _block_flops(bb, T, is_moe):
    D, H, Kv, dh = bb.d_model, bb.n_heads, bb.n_kv_heads, bb.d_head
    f = _attn_flops(D, H, Kv, dh, T)
    if is_moe:
        de = max(32, ((bb.ffn_hidden // max(1, bb.n_active_experts + bb.n_shared_experts)) // 32) * 32)
        f += _moe_flops(D, de, bb.n_routed_experts, bb.n_active_experts, bb.n_shared_experts, T)
    else:
        f += _dense_ffn_flops(D, bb.ffn_hidden, T)
    return f


def _stack_flops(bb, n_layers, offset, T):
    return sum(_block_flops(bb, T, bb.use_moe and ((i + offset) % bb.moe_every == bb.moe_every - 1))
               for i in range(n_layers))


def workspace_flops(ws, T: int, D: int, n_broadcast: int = 2) -> float:
    """Forward FLOPs of one workspace visit (write + n_broadcast broadcasts).

    Non-causal (<= v7): the slot state is (S, D), so the write MLP and the
    slot-side broadcast projections cost O(S D^2). Causal (v8): the slot state
    is per position, (T, S, D), so those same matmuls run T times -- the write
    MLP alone is 8 T S D^2 (workspace.causal_mlp="slot"; "token" makes it
    8 T D^2), the broadcast folds k_slots/v_slots around the slot mix
    (O(T D^2 + T H S D), exact), and the perceiver control adds the masked
    T x T score/value products (~2 S T^2 D)."""
    S = ws.n_slots
    kv = 2 * T * 2 * D * D                                   # k_in, v_in over tokens
    if not getattr(ws, "causal", False):
        write = ws.n_write_iters * (2 * S * D * D + 2 * 2 * S * T * D + 2 * S * D * D * 3) + kv
        bcast = 2 * T * D * D + 2 * S * 2 * D * D + 2 * 2 * T * S * D + 2 * T * D * D
        return write + n_broadcast * bcast
    write = kv + 2 * S * D * D                               # queries from the S initial slots
    if getattr(ws, "write_mode", "competition") == "perceiver":
        write += 2 * S * T * T * D                           # masked scores + values (~half used)
    else:
        write += 2 * S * T * D + 2 * S * T * D               # scores + cumulative weighted values
    if getattr(ws, "causal_mlp", "slot") == "slot":
        write += 2 * T * S * (D * 2 * D + 2 * D * D)         # write MLP per (position, slot)
    else:
        write += 2 * T * (D * 2 * D + 2 * D * D)             # write MLP per token value
    H = ws.n_heads
    bcast = (2 * T * D * D                                   # q_tok
             + 2 * T * D * D                                 # fold k_slots into the query
             + 2 * 2 * T * H * S * D                         # scores + slot mix, per head
             + 2 * T * D * D                                 # v_slots after the mix
             + 2 * T * D * D)                                # out_proj
    return write + n_broadcast * bcast


def count_flops(cfg: CarmaConfig, seq_len: int = 1024, n_steps: Optional[int] = None) -> Dict[str, float]:
    """Forward FLOPs for one sequence of `seq_len` tokens at `n_steps` core loops."""
    bb, rc = cfg.backbone, cfg.reasoning
    R = n_steps if n_steps is not None else rc.r_max
    T, D = seq_len, bb.d_model
    ws, ca, me, wm, mc = cfg.workspace, cfg.causal, cfg.memory, cfg.world_model, cfg.metacog
    S, Nv, dv = ws.n_slots, ca.n_vars, ca.d_var

    f = {}
    f["embedding"] = 0.0
    f["prelude"] = _stack_flops(bb, bb.n_prelude_layers, 0, T)
    core_once = _stack_flops(bb, bb.n_core_layers, bb.n_prelude_layers, T)
    f["recurrent_core"] = core_once * R
    f["coda"] = _stack_flops(bb, bb.n_coda_layers, bb.n_prelude_layers + bb.n_core_layers, T)
    f["state_injection"] = 2 * T * (2 * D) * D * R

    # workspace: write + broadcast (tokens x slots); broadcast runs twice per loop
    f["workspace"] = workspace_flops(ws, T, D) * R

    # causal engine (soft mode): extraction, graph, mechanisms
    extract = 2 * (T * 2 * D * dv + Nv * dv * dv + 2 * Nv * T * dv + Nv * dv * dv)
    graph = 2 * (2 * Nv * dv * ca.adj_rank + Nv * Nv * ca.adj_rank + 2 * Nv * dv * dv)
    mech_once = 2 * (2 * Nv * dv * dv + Nv * Nv * dv + 3 * Nv * dv * dv)
    f["causal_engine"] = (extract + graph + mech_once * (ca.n_message_steps + 1)
                          + 2 * Nv * dv * D + 2 * Nv * S * D) * R

    if me.enabled:
        f["episodic_memory"] = (2 * T * D * (me.d_key * 2 + me.d_value)
                                + 2 * T * me.n_slots * me.d_key
                                + 2 * T * me.top_k * me.d_value
                                + 2 * T * me.d_value * D) * R
    if wm.enabled:
        dz = wm.d_latent
        f["world_model"] = (2 * T * (D * 2 * dz + 2 * dz * dz)
                            + wm.horizon * 2 * ((dz + wm.action_dim) * 2 * dz + 2 * dz * dz)
                            + 2 * wm.horizon * dz * D
                            + 2 * wm.horizon * D * bb.vocab_size)
    f["metacognition"] = (2 * (D * mc.d_hidden + mc.d_hidden ** 2)
                          * (R + 1)
                          + 2 * (mc.d_hidden * (1 + mc.route_options + mc.n_confidence_bins + 4)))
    f["lm_head"] = 2 * T * D * bb.vocab_size

    f["TOTAL"] = sum(v for k, v in f.items() if k != "TOTAL")
    f["TOTAL_per_token"] = f["TOTAL"] / T
    f["_seq_len"] = T
    f["_n_steps"] = R
    return f


# --------------------------------------------------------------------- table
def budget_table(presets=("tiny", "small", "base", "large"), seq_len: int = 1024):
    import pandas as pd
    from .config import PRESETS
    rows = []
    for name in presets:
        cfg = PRESETS[name]()
        p = count_parameters(cfg)
        for steps in (1, cfg.reasoning.r_max):
            fl = count_flops(cfg, seq_len=seq_len, n_steps=steps)
            rows.append({
                "config": name,
                "d_model": cfg.backbone.d_model,
                "vocab": cfg.backbone.vocab_size,
                "r_steps": steps,
                "params_total": p["TOTAL_unique"],
                **{f"p_{k}": v for k, v in p.items() if k not in ("TOTAL_unique", "tied_embeddings")},
                "gflops_seq": fl["TOTAL"] / 1e9,
                "mflops_token": fl["TOTAL_per_token"] / 1e6,
                **{f"f_{k}": v for k, v in fl.items() if not k.startswith(("TOTAL", "_"))},
            })
    return pd.DataFrame(rows)
