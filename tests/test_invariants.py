"""Structural verification suite for CARMA.

Every check here is weight-independent: it must hold for an untrained model,
because it follows from the architecture rather than from what the model has
learned. Nothing in this file measures reasoning quality -- an untrained model
has none, and no amount of testing would reveal it if it did.

Run:  python tests/test_invariants.py
Writes verification_results.json and verification_report.md.
"""

from __future__ import annotations

import json
import math
import os
import platform
import sys
import time
from typing import Any, Dict, List

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from carma import (carma_tiny, carma_small, CarmaModel, CausalEngine, acyclicity,
                   halting_distribution, kl_to_geometric, MoEFeedForward,
                   EpisodicMemory, GlobalWorkspace, LatentWorldModel)
from carma.config import PRESETS, MemoryConfig
from carma.budget import count_parameters, count_flops

RESULTS: List[Dict[str, Any]] = []


def record(group, name, passed, measured, expected, note=""):
    RESULTS.append({"group": group, "id": name, "pass": bool(passed),
                    "measured": measured, "expected": expected, "note": note})
    flag = "PASS" if passed else "FAIL"
    print(f"  [{flag}] {name}: measured={measured} expected={expected} {note}")


# ===========================================================================
def test_shapes_and_finiteness(m, cfg):
    print("\nA. shapes, dtypes, finiteness")
    B, T = 2, 24
    ids = torch.randint(0, cfg.backbone.vocab_size, (B, T))
    with torch.no_grad():
        out = m(ids, n_steps=3)
    V = cfg.backbone.vocab_size
    record("A", "A1_logits_shape", tuple(out["logits"].shape) == (B, T, V),
           str(tuple(out["logits"].shape)), f"({B}, {T}, {V})")
    # v8: the causal workspace keeps one slot state PER POSITION
    record("A", "A2_slots_shape", tuple(out["slots"].shape) == (B, T, cfg.workspace.n_slots, cfg.backbone.d_model),
           str(tuple(out["slots"].shape)), f"({B}, {T}, {cfg.workspace.n_slots}, {cfg.backbone.d_model})",
           "per-position slot states (causal workspace)")
    record("A", "A3_adjacency_shape",
           tuple(out["causal"]["A_soft"].shape) == (B, cfg.causal.n_vars, cfg.causal.n_vars),
           str(tuple(out["causal"]["A_soft"].shape)), f"({B}, {cfg.causal.n_vars}, {cfg.causal.n_vars})")
    bad = [k for k, v in out.items() if torch.is_tensor(v) and not torch.isfinite(v).all()]
    record("A", "A4_all_outputs_finite", len(bad) == 0, f"{len(bad)} non-finite tensors", "0", str(bad))
    record("A", "A5_adjacency_in_unit_interval",
           bool(((out["causal"]["A_soft"] >= 0) & (out["causal"]["A_soft"] <= 1)).all()),
           f"[{out['causal']['A_soft'].min():.3f}, {out['causal']['A_soft'].max():.3f}]", "[0, 1]")
    record("A", "A6_no_self_loops",
           float(out["causal"]["A_soft"].diagonal(dim1=1, dim2=2).abs().max()) == 0.0,
           float(out["causal"]["A_soft"].diagonal(dim1=1, dim2=2).abs().max()), "0.0")

    # attention sink: an extra always-visible key column, exempt from the mask
    from carma.primitives import GroupedQueryAttention, causal_mask as _cm
    attn = GroupedQueryAttention(cfg.backbone)
    xx = torch.randn(1, 10, cfg.backbone.d_model)
    cs, sn = m.rope.get(10)
    with torch.no_grad():
        _, w = attn(xx, cs, sn, _cm(10, xx.device, xx.dtype), return_weights=True)
    record("A", "A7_attention_sink_column_present", w.shape[-1] == 11,
           w.shape[-1], 11, "T+1 keys: one position-free sink plus the sequence")
    first_row_tokens = float(w[0, :, 0, 2:].abs().max())
    record("A", "A8_causal_mask_still_holds_with_sink", first_row_tokens == 0.0,
           first_row_tokens, "0.0", "position 0 attends only to the sink and itself")
    record("A", "A9_rows_sum_to_one", float((w.sum(-1) - 1).abs().max()) < 1e-5,
           f"{float((w.sum(-1) - 1).abs().max()):.3e}", "< 1e-5")

    # loop conditioning: iterations must be distinguishable to the tied block
    record("A", "A10_loop_index_embedding_present",
           m.loop_embed is not None and m.loop_embed.num_embeddings == cfg.reasoning.r_max,
           getattr(m.loop_embed, "num_embeddings", None), cfg.reasoning.r_max,
           "a weight-tied loop without an iteration index carries an approximation-rate penalty")


def test_determinism(cfg):
    print("\nB. determinism and state initialisation")
    ids = torch.randint(0, cfg.backbone.vocab_size, (2, 16))

    import copy as _copy

    def run(seed_gen, std=None):
        torch.manual_seed(0)
        c2 = _copy.deepcopy(cfg)
        if std is not None:
            c2.reasoning.state_init_std = std
        mm = CarmaModel(c2).eval()
        g = torch.Generator().manual_seed(seed_gen)
        with torch.no_grad():
            return mm(ids, n_steps=3, generator=g)["logits"]

    a, b, c = run(1), run(1), run(2)
    record("B", "B1_bitwise_reproducible", bool(torch.equal(a, b)),
           float((a - b).abs().max()), "0.0 (identical)")
    record("B", "B2_default_init_is_deterministic", bool(torch.equal(a, c)),
           float((a - c).abs().max()), "0.0 across RNG seeds",
           "state_init_std=0: the latent state comes from the prelude, not from noise")
    d, e_ = run(1, std=0.4), run(2, std=0.4)
    record("B", "B3_stochastic_arm_is_stochastic", not torch.equal(d, e_),
           f"{float((d - e_).abs().max()):.4f}", "> 0",
           "the state_init_std>0 ablation arm remains available and does vary")


def test_halting(m, cfg):
    print("\nC. halting distribution")
    ids = torch.randint(0, cfg.backbone.vocab_size, (3, 16))
    worst = 0.0
    for R in range(cfg.reasoning.r_min, cfg.reasoning.r_max + 1):
        with torch.no_grad():
            p = m(ids, n_steps=R)["p_halt"]
        worst = max(worst, float((p.sum(-1) - 1).abs().max()))
    record("C", "C1_distribution_normalised", worst < 1e-6, f"{worst:.3e}", "< 1e-6",
           f"checked R = {cfg.reasoning.r_min}..{cfg.reasoning.r_max}")

    lam = torch.rand(64, cfg.reasoning.r_max).clamp(1e-4, 1 - 1e-4)
    p = halting_distribution(lam)
    record("C", "C2_nonnegative", bool((p >= 0).all()), float(p.min()), ">= 0")
    record("C", "C3_normalised_random_lambdas", float((p.sum(-1) - 1).abs().max()) < 1e-6,
           f"{float((p.sum(-1) - 1).abs().max()):.3e}", "< 1e-6")
    # degenerate ends
    p_hi = halting_distribution(torch.full((1, cfg.reasoning.r_max), 1 - 1e-6))
    p_lo = halting_distribution(torch.full((1, cfg.reasoning.r_max), 1e-6))
    record("C", "C4_lambda_to_1_halts_first", float(p_hi[0, 0]) > 0.999, float(p_hi[0, 0]), "> 0.999")
    record("C", "C5_lambda_to_0_runs_full", float(p_lo[0, -1]) > 0.999, float(p_lo[0, -1]), "> 0.999")
    kl = kl_to_geometric(p, cfg.reasoning.halt_prior_lambda)
    record("C", "C6_kl_finite_nonneg", bool(torch.isfinite(kl).all()) and float(kl.min()) > -1e-6,
           f"[{float(kl.min()):.4f}, {float(kl.max()):.4f}]", "finite, >= 0")

    with torch.no_grad():
        o = m(ids, n_steps=cfg.reasoning.r_max, adaptive=True)
    ok = cfg.reasoning.r_min <= o["n_steps_executed"] <= cfg.reasoning.r_max
    record("C", "C7_adaptive_depth_in_range", ok, o["n_steps_executed"],
           f"[{cfg.reasoning.r_min}, {cfg.reasoning.r_max}]")


def test_causal(m, cfg):
    print("\nD. causal engine")
    B, N, dv = 2, cfg.causal.n_vars, cfg.causal.d_var
    ids = torch.randint(0, cfg.backbone.vocab_size, (B, 16))

    # D0: with graph_source="given" and nothing supplied, the engine must not
    # invent a structure. Fabricating one is the failure mode the whole
    # differentiable-discovery literature was criticised for.
    with torch.no_grad():
        q0 = m.counterfactual_query(ids, torch.zeros(B, N, dtype=torch.bool),
                                    torch.zeros(B, N, dv), n_steps=1)
    n_edges0 = float((q0["factual"]["A_soft"] > 0).sum())
    record("D", "D0_no_supplied_graph_no_edges",
           cfg.causal.graph_source == "given" and n_edges0 == 0.0, n_edges0, "0",
           "the structure head still proposes a graph, but it does not drive the mechanism")

    # everything below supplies a graph, as the design requires
    a_given = (torch.rand(B, N, N) < 0.25).float() * torch.triu(torch.ones(N, N), 1)[None]
    with torch.no_grad():
        q = m.counterfactual_query(ids, torch.zeros(B, N, dtype=torch.bool),
                                   torch.zeros(B, N, dv), n_steps=1, a_given=a_given)
        f = q["factual"]
        soft = m.causal.counterfactual(q["slots"], None, None, mode="soft", a_given=a_given)

    e_hard = float((f["z_reconstructed"] - f["z_factual"]).abs().max())
    e_soft = float((soft["z_reconstructed"] - soft["z_factual"]).abs().max())
    scale = float(f["z_factual"].abs().max())
    record("D", "D1_P1_null_intervention_identity_hard", e_hard < 1e-5, f"{e_hard:.3e}",
           "< 1e-5", f"relative to |z|max = {scale:.3f}")
    record("D", "D2_P1_null_intervention_identity_soft", e_soft < 1e-5, f"{e_soft:.3e}", "< 1e-5")

    # ---- planted DAGs: the only way to test locality non-vacuously --------
    key = torch.arange(N, dtype=torch.float32)[None].expand(B, -1).contiguous()
    graphs = {
        "chain_0-1-2-3": ([(0, 1), (1, 2), (2, 3)], {0: {1, 2, 3}, 1: {2, 3}, 2: {3}, 3: set()}),
        "fork_0-{1,2}":  ([(0, 1), (0, 2)], {0: {1, 2}, 1: set(), 2: set()}),
        "collider_{0,1}-2": ([(0, 2), (1, 2)], {0: {2}, 1: {2}, 2: set()}),
        "diamond":       ([(0, 1), (0, 2), (1, 3), (2, 3)], {0: {1, 2, 3}, 1: {3}, 2: {3}, 3: set()}),
    }
    all_exact, all_nonzero = True, True
    for gname, (edges, expect) in graphs.items():
        A = torch.zeros(B, N, N)
        for (i, j) in edges:
            A[:, i, j] = 1.0
        z = torch.randn(B, N, dv)
        with torch.no_grad():
            u = m.causal.abduct(z, A)
            base = m.causal.predict_hard(u, A, key, z, None, None)
            rec_err = float((base - z).abs().max())
            for j, exp_desc in expect.items():
                dm = torch.zeros(B, N, dtype=torch.bool); dm[:, j] = True
                cf = m.causal.predict_hard(u, A, key, z, dm, torch.randn(B, N, dv) * 3.0)
                d = (cf - base).abs().amax(-1)[0]
                nondesc = [k for k in range(N) if k != j and k not in exp_desc]
                exact_zero = all(d[k].item() == 0.0 for k in nondesc)
                nonzero = all(d[k].item() > 0.0 for k in exp_desc)
                all_exact &= exact_zero
                all_nonzero &= nonzero
        record("D", f"D3_P1_on_{gname}", rec_err < 1e-5, f"{rec_err:.3e}", "< 1e-5")
    record("D", "D4_P2_nondescendants_exactly_zero", all_exact, "0.0 for every non-descendant",
           "exactly 0.0", "4 planted graphs, every node intervened")
    record("D", "D5_P2_descendants_strictly_move", all_nonzero, "all > 0", "> 0",
           "sensitive to init scale; see D9")

    # ---- acyclicity penalty ------------------------------------------------
    dag = torch.triu(torch.ones(1, N, N), diagonal=1)
    cyc = torch.zeros(1, N, N); cyc[0, 0, 1] = cyc[0, 1, 0] = 1.0
    h_dag = float(acyclicity(dag, "logdet", 1.0)[0])
    h_cyc = float(acyclicity(cyc, "logdet", 1.0)[0])
    h_dag_e = float(acyclicity(dag, "expm")[0])
    record("D", "D6_h_zero_on_dag", abs(h_dag) < 1e-6, f"{h_dag:.3e}", "0", "log-det form")
    record("D", "D7_h_zero_on_dag_expm", abs(h_dag_e) < 1e-6, f"{h_dag_e:.3e}", "0", "matrix-exp form")
    record("D", "D8_h_positive_on_cycle", h_cyc > 1e-3, f"{h_cyc:.4f}", "> 0",
           "log-det leaves its domain and falls back to matrix-exp")

    with torch.no_grad():
        ff = m.causal.counterfactual(q["slots"], None, None, mode="hard", top_k=3,
                                     a_given=m.causal.observe(q["slots"])[3])
    Ah = (ff["A_effective"] > 0).float()
    h_hard = float(acyclicity(Ah, "logdet", 1.0).max())
    record("D", "D9_induced_hard_graph_is_acyclic", abs(h_hard) < 1e-6, f"{h_hard:.3e}", "0",
           f"{int(Ah.sum(( 1,2))[0])} edges from the top-3 readout")

    # graph surgery: intervening must cut incoming edges
    dm = torch.zeros(B, N, dtype=torch.bool); dm[:, 1] = True
    a_sur = ff["A_effective"] * (1.0 - dm.float())[:, None, :]
    record("D", "D10_graph_surgery_cuts_parents", float(a_sur[:, :, 1].abs().max()) == 0.0,
           float(a_sur[:, :, 1].abs().max()), "0.0")

    # ---- per-hop gain, both init schemes ----------------------------------
    gains = {}
    for scheme in ("flat_0.02", "fan_in"):
        torch.manual_seed(0)
        c2 = carma_tiny(); c2.backbone.init_scheme = scheme
        m2 = CarmaModel(c2).eval()
        n2, dv2 = c2.causal.n_vars, c2.causal.d_var
        A = torch.zeros(1, n2, n2)
        for (i, j) in [(0, 1), (1, 2), (2, 3)]:
            A[:, i, j] = 1.0
        k2 = torch.arange(n2, dtype=torch.float32)[None]
        z = torch.randn(1, n2, dv2)
        with torch.no_grad():
            u = m2.causal.abduct(z, A)
            base = m2.causal.predict_hard(u, A, k2, z, None, None)
            dmm = torch.zeros(1, n2, dtype=torch.bool); dmm[:, 0] = True
            cf = m2.causal.predict_hard(u, A, k2, z, dmm, torch.randn(1, n2, dv2) * 3.0)
        d = (cf - base).abs().amax(-1)[0]
        gains[scheme] = (d[2] / d[1]).item() if d[1] > 0 else 0.0
    record("D", "D11_per_hop_gain_fan_in", gains["fan_in"] > 1e-2, f"{gains['fan_in']:.3e}",
           "> 1e-2", f"flat_0.02 scheme gives {gains['flat_0.02']:.2e} -- 2-hop horizon in fp32")


def test_workspace(m, cfg):
    print("\nE. global workspace")
    D = cfg.backbone.d_model
    ws = m.workspace
    for T in (8, 64):
        tok = torch.randn(2, T, D)
        slots = ws.init_slots(2, tok.device, tok.dtype)
        with torch.no_grad():
            s2, attn = ws.write(slots, tok)
        record("E", f"E1_slot_count_independent_of_T{T}", s2.shape[-2] == cfg.workspace.n_slots,
               s2.shape[-2], cfg.workspace.n_slots,
               "capacity per position does not grow with input length (state is (B,T,S,D))")
        err = float((attn.sum(dim=2) - 1).abs().max())
        record("E", f"E2_competition_normalised_over_slots_T{T}", err < 1e-5, f"{err:.3e}", "< 1e-5",
               "softmax runs over the slot axis: tokens compete for a fixed budget")
    st = GlobalWorkspace.competition_stats(attn)
    record("E", "E3_no_slot_collapse_at_init", st["collapse_ratio"] < 3.0,
           round(st["collapse_ratio"], 3), "< 3.0",
           f"entropy {st['slot_usage_entropy']:.3f} of max {st['max_entropy']:.3f}")

    # permutation equivariance of the slot update: permuting the slot
    # initialisation must permute the output identically. This is a
    # weight-free structural property of the write path.
    tok = torch.randn(1, 20, D)
    S = cfg.workspace.n_slots
    perm = torch.randperm(S)
    s0 = torch.randn(1, S, D)
    with torch.no_grad():
        o_a, _ = ws.write(s0.clone(), tok)
        o_b, _ = ws.write(s0[:, perm].clone(), tok)
    err = float((o_b - o_a[:, :, perm]).abs().max())
    record("E", "E4_slot_update_permutation_equivariant", err < 1e-5, f"{err:.3e}", "< 1e-5",
           "slots carry no positional identity; only the learned mu does")

    # the broadcast gate exists and starts closed
    g = float(torch.sigmoid(ws.bcast_gate.detach()).mean())
    record("E", "E5_broadcast_gate_starts_closed", g < 0.2, round(g, 4), "< 0.2",
           "broadcast is reported to amplify internal noise; the model must pay to open it")

    # v8: the prefix-cumulative write equals the explicit per-prefix formula
    import copy as _copy
    tok = torch.randn(2, 12, D)
    s0 = ws.init_slots(2, tok.device, tok.dtype)
    with torch.no_grad():
        st, w = ws.write(s0, tok)
        h = ws.norm_in(tok)
        v = ws._split(ws.v_in(h))
        worst = 0.0
        for t in range(12):
            wt = w[:, :, :, :t + 1].float()
            num = torch.einsum("bhsj,bhjd->bhsd", wt, v[:, :, :t + 1].float())
            upd = (num / (wt.sum(-1, keepdim=True) + 1e-8)).permute(0, 2, 1, 3).reshape(2, -1, D)
            ref = s0 + upd
            ref = ref + ws.write_mlp(ref)
            worst = max(worst, float((ref - st[:, t]).abs().max()))
    record("E", "E6_cumulative_write_matches_prefix_formula", worst < 1e-5, f"{worst:.3e}", "< 1e-5",
           "slots_t = cumsum(w v) / cumsum(w) over tokens <= t, then write_mlp")
    # the non-causal module survives for encoder-style use, and decoders refuse it
    from carma.config import WorkspaceConfig
    wc = _copy.deepcopy(cfg.workspace); wc.causal = False
    enc = GlobalWorkspace(D, wc)                      # encoder-style: allowed
    refused = False
    try:
        GlobalWorkspace(D, wc, decoder=True)
    except ValueError:
        refused = True
    record("E", "E7_noncausal_module_gated_off_for_decoders", refused and enc.gru is not None,
           f"encoder build ok, decoder build {'refused' if refused else 'ALLOWED'}", "refused",
           "only the audit of pre-v8 checkpoints may pass allow_noncausal_legacy")
    # the folded broadcast equals projecting every (t, s) state directly
    st4 = torch.randn(2, 12, cfg.workspace.n_slots, D)
    tk = torch.randn(2, 12, D)
    with torch.no_grad():
        got = ws.broadcast(tk, st4)
        H_, dh_ = ws.n_heads, ws.d_head
        qh = ws.q_tok(ws.norm_bcast(tk)).view(2, 12, H_, dh_)
        kh = ws.k_slots(st4).view(2, 12, -1, H_, dh_)
        vh = ws.v_slots(st4).view(2, 12, -1, H_, dh_)
        a_ = torch.softmax(torch.einsum("bthd,btshd->bths", qh, kh) * ws.scale, -1)
        ref = torch.sigmoid(ws.bcast_gate) * ws.out_proj(torch.einsum("bths,btshd->bthd", a_, vh).reshape(2, 12, D))
    err = float((got - ref).abs().max())
    record("E", "E9_folded_broadcast_equals_direct", err < 1e-5, f"{err:.3e}", "< 1e-5",
           "Wk/Wv folded around the slot mix: O(T D^2) instead of O(T S D^2), same function")
    record("E", "E8_gru_and_iterations_absent_in_causal_mode", ws.gru is None,
           f"gru={'absent' if ws.gru is None else 'present'}", "absent",
           "one write iteration, position-independent queries (see carma/workspace.py)")


def test_memory(cfg):
    print("\nF. episodic memory")
    D = cfg.backbone.d_model
    mc = MemoryConfig(n_slots=16, d_key=8, d_value=12, top_k=2)
    mem = EpisodicMemory(D, mc).eval()
    record("F", "F1_starts_empty", mem.n_filled == 0, mem.n_filled, 0)

    q = torch.randn(1, 1, mc.d_key)
    with torch.no_grad():
        r0, s0 = mem.read(q)
    record("F", "F2_empty_read_is_finite", bool(torch.isfinite(r0).all()) and float(r0.abs().max()) == 0.0,
           float(r0.abs().max()), "0.0 and finite")

    k = torch.randn(1, 3, mc.d_key); v = torch.randn(1, 3, mc.d_value)
    mem.commit(k, v, torch.ones(1, 3))
    with torch.no_grad():
        r1, s1 = mem.read(k[:, :1])
    err = float((r1[0, 0] - v[0, 0]).abs().max())
    record("F", "F3_read_after_write", err < 0.3, f"{err:.4f}", "< 0.3",
           f"top-1 cosine {s1['mean_top1_sim']:.4f}; top-{mc.top_k} softmax blends neighbours")
    with torch.no_grad():
        r1b, _ = mem.read(k[:, :1], )
    mem.cfg.top_k = 1
    with torch.no_grad():
        r1c, _ = mem.read(k[:, :1])
    err1 = float((r1c[0, 0] - v[0, 0]).abs().max())
    record("F", "F4_read_after_write_top1_exact", err1 < 1e-5, f"{err1:.3e}", "< 1e-5",
           "with top_k=1 retrieval is exact")
    mem.cfg.top_k = mc.top_k

    big_k = torch.randn(1, 40, mc.d_key); big_v = torch.randn(1, 40, mc.d_value)
    mem.commit(big_k, big_v, torch.ones(1, 40))
    record("F", "F5_capacity_bounded", mem.mem_keys.shape[0] == mc.n_slots and mem.n_filled == mc.n_slots,
           f"{mem.n_filled}/{mem.mem_keys.shape[0]}", f"{mc.n_slots}/{mc.n_slots}",
           "43 writes into 16 slots; LRU eviction, no growth")
    mem.reset()
    record("F", "F6_reset_clears", mem.n_filled == 0, mem.n_filled, 0)


def test_moe(cfg):
    print("\nG. mixture of experts")
    bb = cfg.backbone
    moe = MoEFeedForward(bb).eval()
    x = torch.randn(2, 32, bb.d_model)
    with torch.no_grad():
        y, st = moe(x)
    record("G", "G1_output_shape", tuple(y.shape) == tuple(x.shape), str(tuple(y.shape)), str(tuple(x.shape)))
    tot = float(st["load_fraction"].sum())
    record("G", "G2_load_fractions_sum_to_one", abs(tot - 1) < 1e-5, f"{tot:.6f}", "1.0")

    scores = torch.sigmoid(moe.gate(x.reshape(-1, bb.d_model)))
    topv, topi = torch.topk(scores + moe.expert_bias, bb.n_active_experts, dim=-1)
    w = torch.gather(scores, 1, topi); w = w / w.sum(-1, keepdim=True)
    record("G", "G3_exactly_k_experts_per_token",
           int(topi.shape[1]) == bb.n_active_experts and int((topi[:, 0] != topi[:, 1]).all()) == 1,
           topi.shape[1], bb.n_active_experts, "and distinct")
    record("G", "G4_combine_weights_normalised", float((w.sum(-1) - 1).abs().max()) < 1e-5,
           f"{float((w.sum(-1)-1).abs().max()):.3e}", "< 1e-5")

    # the balancing rule must actually reduce imbalance
    moe2 = MoEFeedForward(bb).eval()
    with torch.no_grad():
        moe2.gate.weight.mul_(0.0)
        moe2.gate.weight[0] += 1.0          # force everything toward expert 0
    # Controlled comparison, not a trajectory baseline: the same collapsed
    # router is run twice from the same seed, once with the balancing rule and
    # once without. Comparing a trajectory against its own early steps is
    # unreliable here because the EMA starts at exactly uniform and must first
    # move toward the true (lumpy) load before balancing pulls it back.
    def run_arm(apply_rule: bool):
        torch.manual_seed(1234)
        mo = MoEFeedForward(bb).eval()
        with torch.no_grad():
            mo.gate.weight.mul_(0.0)
            mo.gate.weight[0] += 1.0
        x_ = torch.randn(1, 64, bb.d_model)
        last_inst = None
        for _ in range(400):
            with torch.no_grad():
                _, s_ = mo(x_)
            last_inst = s_["max_over_mean_load"]
            if apply_rule:
                mo.update_balance_bias()
        return float(mo.load_ema.max()) * bb.n_routed_experts, last_inst

    with_rule, inst_with = run_arm(True)
    without_rule, inst_without = run_arm(False)
    record("G", "G5_bias_rule_flattens_ema_load", with_rule < without_rule - 1e-3,
           f"with rule {with_rule:.3f} vs without {without_rule:.3f}", "with < without",
           "400 steps, router deliberately collapsed onto one expert; max/mean of the EMA load")
    record("G", "G6_instantaneous_load_stays_lumpy", inst_with > 1.5,
           f"{inst_with:.3f}", "> 1.5 (still lumpy)",
           "expected: tied router scores make the per-step assignment oscillate between "
           "experts rather than spread within a step. The rule balances the average, not the step.")


def test_world_model(cfg):
    print("\nH. world model")
    D = cfg.backbone.d_model
    wm = LatentWorldModel(D, cfg.world_model).eval()
    h = torch.randn(4, 16, D)
    with torch.no_grad():
        o = wm(h)
    record("H", "H1_rollout_shape",
           tuple(o["z_pred"].shape) == (4, cfg.world_model.horizon, cfg.world_model.d_latent),
           str(tuple(o["z_pred"].shape)), f"(4, {cfg.world_model.horizon}, {cfg.world_model.d_latent})")
    d0 = max(float((a - b).abs().max())
             for a, b in zip(wm.target_encoder.parameters(), wm.encoder.parameters()))
    record("H", "H2_ema_target_starts_as_copy", d0 == 0.0, d0, "0.0")
    record("H", "H3_target_has_no_grad",
           all(not p.requires_grad for p in wm.target_encoder.parameters()), "all requires_grad=False", "True")
    with torch.no_grad():
        for p in wm.encoder.parameters():
            p.add_(torch.randn_like(p) * 0.1)
        before = max(float((a - b).abs().max())
                     for a, b in zip(wm.target_encoder.parameters(), wm.encoder.parameters()))
        wm.update_target()
        after = max(float((a - b).abs().max())
                    for a, b in zip(wm.target_encoder.parameters(), wm.encoder.parameters()))
    record("H", "H4_ema_moves_target_toward_online", after < before,
           f"{before:.5f} -> {after:.5f}", "decreasing")
    record("H", "H5_latents_not_collapsed_at_init", o["effective_rank"] > 2.0,
           round(o["effective_rank"], 2), "> 2.0",
           f"min per-dim std {o['min_std']:.4f}; collapse would drive rank to 1")

    # the predictor must not be an identity shortcut, or "prediction" is free
    wm2 = LatentWorldModel(D, cfg.world_model)
    z0 = torch.randn(8, cfg.world_model.d_latent)
    with torch.no_grad():
        z1 = wm2.rollout(z0, None, horizon=1)[:, 0]
    rel = float((z1 - z0).norm() / (z0.norm() + 1e-9))
    record("H", "H6_predictor_is_not_identity", rel > 1e-3, f"{rel:.4f}",
           "> 1e-3 relative change", "a predictor that returns its input predicts nothing")

    # no gradient may reach the target branch
    wm3 = LatentWorldModel(D, cfg.world_model)
    h2 = torch.randn(4, 8, D)
    out3 = wm3(h2)
    wm3.prediction_loss(out3["z_pred"], h2).backward()
    tgt_grads = [p.grad for p in wm3.target_encoder.parameters()]
    record("H", "H7_no_gradient_into_target_branch", all(g is None for g in tgt_grads),
           f"{sum(g is not None for g in tgt_grads)} target tensors with .grad", "0",
           "stop-gradient, not the EMA, is the operative anti-collapse ingredient")


def test_gradients(cfg):
    print("\nI. gradient flow")
    torch.manual_seed(0)
    m = CarmaModel(cfg); m.train()
    N0 = cfg.causal.n_vars
    ids = torch.randint(0, cfg.backbone.vocab_size, (2, 16))
    ag = (torch.rand(2, N0, N0) < 0.3).float() * torch.triu(torch.ones(N0, N0), 1)[None]
    out = m(ids, n_steps=3, collect_step_logits=True, a_given=ag)
    terms = m.loss(out, ids, a_given=ag)
    terms["total"].backward()
    named = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
    dead = [n for n, p in named if p.grad is None or p.grad.abs().sum() == 0]
    nonfin = [n for n, p in named if p.grad is not None and not torch.isfinite(p.grad).all()]
    record("I", "I1_every_parameter_reached", len(dead) == 0, f"{len(dead)} unreached of {len(named)}",
           "0", "causal graph supplied; " + "; ".join(dead[:5]))

    # and the converse, which is a property worth stating rather than a bug:
    # with no graph supplied the mechanism networks are genuinely inert
    m.zero_grad(set_to_none=True)
    o_ng = m(ids, n_steps=2, collect_step_logits=True)
    m.loss(o_ng, ids)["total"].backward()
    mech = [n for n, p in m.named_parameters()
            if n.startswith("causal.mech") and (p.grad is None or p.grad.abs().sum() == 0)]
    n_mech = sum(1 for n, _ in m.named_parameters() if n.startswith("causal.mech"))
    record("I", "I1b_mechanisms_inert_without_a_graph", len(mech) > 0,
           f"{len(mech)} of {n_mech} mechanism tensors receive no gradient", "> 0",
           "no graph means no edges means no messages: the SCM has nothing to compute")
    record("I", "I2_no_nonfinite_gradients", len(nonfin) == 0, len(nonfin), "0")
    gn = math.sqrt(sum(float(p.grad.pow(2).sum()) for _, p in named if p.grad is not None))
    record("I", "I3_global_grad_norm_finite", math.isfinite(gn) and gn > 0, f"{gn:.3f}", "finite, > 0")

    N, dv = cfg.causal.n_vars, cfg.causal.d_var
    m.zero_grad(set_to_none=True)
    dm = torch.zeros(2, N, dtype=torch.bool); dm[:, 1] = True
    o2 = m(ids, n_steps=2, do_mask=dm, do_values=torch.randn(2, N, dv))
    t2 = m.loss(o2, ids, effect_targets=torch.randn(2, N))
    has_iv = "intervention_consistency" in t2 and "effect_supervised" in t2
    t3 = m.loss(o2, ids)
    record("I", "I4_interventional_terms_conditional",
           has_iv and "intervention_consistency" not in t3,
           "present with supervision, absent without", "conditional",
           "Pearl layer-2/3 terms cannot be synthesised from observational data")

    # the kill-listed memory module must still be fully trainable when the
    # ablation switches it on, otherwise the ablation would not be a fair test
    import copy as _copy
    cfg_mem = _copy.deepcopy(cfg)
    cfg_mem.memory.enabled = True
    cfg_mem.causal.graph_source = "induced"
    torch.manual_seed(0)
    m2 = CarmaModel(cfg_mem); m2.train()
    N2, dv2 = cfg_mem.causal.n_vars, cfg_mem.causal.d_var
    o = m2(ids, n_steps=2, collect_step_logits=True,
           a_given=(torch.rand(2, N2, N2) < 0.3).float() * torch.triu(torch.ones(N2, N2), 1)[None])
    t = m2.loss(o, ids, effect_targets=torch.randn(2, N2),
                a_given=(torch.rand(2, N2, N2) < 0.3).float(),
                verifier_labels=torch.randint(0, 2, (2,)).float())
    t["total"].backward()
    nm2 = [(n, p) for n, p in m2.named_parameters() if p.requires_grad]
    dead2 = [n for n, p in nm2 if p.grad is None or p.grad.abs().sum() == 0]
    record("I", "I5_memory_arm_fully_trainable", len(dead2) == 0,
           f"{len(dead2)} unreached of {len(nm2)}", "0",
           "memory on, induced graph, all supervised terms active; " + "; ".join(dead2[:4]))


def test_compute_decoupling(cfg):
    print("\nJ. compute/parameter decoupling and budgets")
    p = count_parameters(cfg)
    torch.manual_seed(0)
    m = CarmaModel(cfg).eval()
    real = sum(x.numel() for x in {id(x): x for x in m.parameters()}.values())
    record("J", "J1_meta_count_matches_real", p["TOTAL_unique"] == real,
           f"{p['TOTAL_unique']:,} vs {real:,}", "equal")

    f1 = count_flops(cfg, seq_len=128, n_steps=1)["TOTAL"]
    f8 = count_flops(cfg, seq_len=128, n_steps=cfg.reasoning.r_max)["TOTAL"]
    record("J", "J2_flops_grow_with_depth", f8 > f1,
           f"{f1/1e9:.3f} -> {f8/1e9:.3f} GFLOP", "increasing",
           f"R = 1 -> {cfg.reasoning.r_max}; parameter count unchanged at {real:,}")

    ids = torch.randint(0, cfg.backbone.vocab_size, (1, 32))
    ts = {}
    for R in (1, cfg.reasoning.r_max):
        with torch.no_grad():
            m(ids, n_steps=R)
            t0 = time.time()
            for _ in range(3):
                m(ids, n_steps=R)
            ts[R] = (time.time() - t0) / 3
    record("J", "J3_walltime_grows_with_depth", ts[cfg.reasoning.r_max] > ts[1],
           f"{ts[1]*1000:.0f} ms -> {ts[cfg.reasoning.r_max]*1000:.0f} ms", "increasing")

    cfgj = json.loads(cfg.to_json())
    from carma.config import CarmaConfig
    rt = CarmaConfig.from_dict(cfgj)
    record("J", "J4_config_roundtrip", rt.to_json() == cfg.to_json(), "identical", "identical")


def test_depth_extrapolation_and_init(cfg):
    print("\nK. depth extrapolation and residual-init override (weight-independent)")
    import copy
    from dataclasses import asdict
    from carma.config import BackboneConfig
    ids = torch.randint(0, cfg.backbone.vocab_size, (2, 32))
    torch.manual_seed(0)
    m = CarmaModel(cfg).eval()
    with torch.no_grad():
        o = m(ids, n_steps=3 * cfg.reasoning.r_max)
    record("K", "K1_learned_table_clamps_depth", o["n_steps_executed"] == cfg.reasoning.r_max,
           f"asked {3 * cfg.reasoning.r_max}, ran {o['n_steps_executed']}", f"{cfg.reasoning.r_max}",
           "a learned loop-index table has r_max rows; deeper inference is undefined and must not be faked")

    c2 = copy.deepcopy(cfg)
    c2.reasoning.loop_index_embedding_kind = "sinusoidal"
    torch.manual_seed(0)
    m2 = CarmaModel(c2).eval()
    R3 = 3 * cfg.reasoning.r_max
    with torch.no_grad():
        o3 = m2(ids, n_steps=R3)
    codes = m2.loop_embed(torch.arange(R3))
    distinct = torch.unique(codes, dim=0).shape[0]
    record("K", "K2_sinusoidal_runs_past_r_max", o3["n_steps_executed"] == R3 and o3["halt_lambda"].shape[-1] == R3
           and torch.isfinite(o3["logits"]).all() and distinct == R3,
           f"ran {o3['n_steps_executed']} loops, {distinct} distinct loop codes", f"{R3} and {R3}",
           "the 2R / 3R evaluations need every loop index defined and distinguishable")

    n_target = 20
    c3 = copy.deepcopy(cfg)
    c3.backbone = BackboneConfig(**{**asdict(c3.backbone), "d_head": None, "init_n_res": n_target})
    torch.manual_seed(0)
    m3 = CarmaModel(c3)
    want = (2.0 * n_target) ** -0.5
    wo = m3.core[0].attn.wo.weight
    got = float(wo.std()) * (wo.shape[1] ** 0.5)          # undo the fan-in factor
    p0 = sum(x.numel() for x in {id(x): x for x in m.parameters()}.values())
    p3 = sum(x.numel() for x in {id(x): x for x in m3.parameters()}.values())
    record("K", "K3_init_n_res_override_sets_residual_scale",
           abs(m3.res_scale - want) < 1e-9 and abs(got - want) / want < 0.05 and p0 == p3,
           f"res_scale {m3.res_scale:.4f}, measured {got:.4f}, params {p3:,}", f"{want:.4f}, params {p0:,}",
           "the override changes the init scale and nothing else")

    # v8: init_out="zero" zeroes exactly the residual output projections
    c4 = copy.deepcopy(cfg)
    c4.backbone = BackboneConfig(**{**asdict(c4.backbone), "d_head": None, "init_out": "zero"})
    torch.manual_seed(0)
    m4 = CarmaModel(c4)
    outs = [getattr(mod, nm).weight for mod in m4.modules() for nm in ("wo", "w2", "out_proj")
            if isinstance(getattr(mod, nm, None), torch.nn.Linear)]
    nz = sum(int(w.abs().sum() != 0) for w in outs)
    o4 = m4(ids, n_steps=2, collect_step_logits=True)
    m4.loss(o4, ids)["total"].backward()
    gw = sum(int(w.grad is not None and w.grad.abs().sum() > 0) for w in outs)
    record("K", "K4_zero_init_out_projections", nz == 0 and gw > 0 and bool(torch.isfinite(o4["logits"]).all()),
           f"{nz} of {len(outs)} non-zero at init; {gw} receive gradient", f"0 of {len(outs)}; > 0",
           "--out-init zero: every residual branch starts at exactly 0 and is still trainable")


def test_causality_all_arms():
    """Section L (v8; v9 extends it to every task). For EVERY arm of train.py,
    on the toy task (full sequence INCLUDING the answer token, and the gold
    chain for CoT; weights shown, and the v8 two-token edge format used by
    unit / hidden) and on maze, sudoku and arith: replace
    every token after position p by random tokens and require the logits at
    positions <= p -- and, for per-position halting, p_halt -- to change by
    exactly 0.0 in fp32, for every p. Parameters are noise-perturbed first so
    zero-initialised branches cannot hide a leak. Negative controls rebuild the
    pre-v8 non-causal arms and require the same probe to DETECT them; the suite
    fails if any arm is non-causal or any control goes undetected."""
    print("\nL. causality of every arm (perturb tokens > p; logits at <= p must move by exactly 0.0)")
    import copy as _copy
    import numpy as _np
    import train as T
    args = T.build_parser().parse_args(["--task", "toy", "--preset", "tiny"])
    T.apply_smoke_defaults(args)
    args.harness_version = T.HARNESS_VERSION
    cpu = torch.device("cpu")

    def make_world(task, arm, a):
        if task == "toy":
            return T.SCMWorld(a.toy_vars, a.toy_values, a.toy_max_edges,
                              vocab_vars=max([a.toy_vars] + list(a.eval_vars)), cot=(arm == "dense_cot"),
                              edge_weights=a.edge_weights)
        return T.build_task(task, a)

    def probe(task, arm, a, legacy=False):
        torch.manual_seed(0)
        a = _copy.copy(a); a.task = task
        if legacy:
            a.harness_version = "v7"
        world = make_world(task, arm, a)
        cfg = T.build_config(a, world, max_seq_len=world.seq_len)
        model, _ = T.build_model(arm, cfg, a, cpu, legacy=legacy)
        iv = (T.InterventionEncoder(cfg.causal.n_vars, a.toy_values, cfg.causal.d_var)
              if (arm == "grounded" and task == "toy") else None)
        T_ = world.seq_len
        return T.causality_probe(model, arm, world, task, cfg, a, iv, n=3, seed=1,
                                 positions=list(range(T_ - 1)))

    n_arms = 0
    sparse_rows = []
    assert args.edge_weights == "shown"
    for task in ("toy", "maze", "sudoku", "arith"):
        for arm in T.ARMS:
            pr = probe(task, arm, args)
            n_arms += 1
            record("L", f"L1_{task}_{arm}", pr["causal"],
                   f"max|dlogit| {pr['max_dlogit']:.1e}, max|dp_halt| {pr['max_dhalt']:.1e} over p=0..{pr['seq_len']-2}",
                   "0.0 and 0.0", "fp32, noise-perturbed weights" + (", MoE exact path" if pr["has_moe"] else ""))
            if pr["has_moe"]:
                sparse_rows.append((task, arm, pr["max_dlogit_sparse_moe"]))

    # v9: the two-token edge format (--edge-weights hidden; unit parses it
    # through the same code path), i.e. the sequences v8 checkpoints were built on
    a_h = _copy.copy(args); a_h.edge_weights = "hidden"
    for arm in T.ARMS:
        pr = probe("toy", arm, a_h)
        record("L", f"L7_toy_hidden_format_{arm}", pr["causal"],
               f"max|dlogit| {pr['max_dlogit']:.1e}, max|dp_halt| {pr['max_dhalt']:.1e} over p=0..{pr['seq_len']-2}",
               "0.0 and 0.0", "v8 edge format (hidden / unit)")
        if pr["has_moe"]:
            sparse_rows.append(("toy_hidden", arm, pr["max_dlogit_sparse_moe"]))

    # v9.1: the clean-loop pair under --edge-weights unit itself (the format of
    # run_plan_v9.md phase W), beside shown (L1) and the hidden format (L7)
    a_u = _copy.copy(args); a_u.edge_weights = "unit"
    for arm in T.CLEAN_LOOP_ARMS:
        pr = probe("toy", arm, a_u)
        record("L", f"L8_toy_unit_format_{arm}", pr["causal"],
               f"max|dlogit| {pr['max_dlogit']:.1e}, max|dp_halt| {pr['max_dhalt']:.1e} over p=0..{pr['seq_len']-2}",
               "0.0 and 0.0", "--edge-weights unit (phase W)")

    # the sparse expert path used in training: kernel rounding only, bounded
    worst = max((v for _, _, v in sparse_rows), default=0.0)
    n_nz = sum(v > 0 for _, _, v in sparse_rows)
    record("L", "L6_sparse_moe_path_rounding_bounded", worst < 1e-4,
           f"max {worst:.1e}; nonzero in {n_nz} of {len(sparse_rows)} MoE arm-task pairs", "< 1e-4",
           "NOT exact: routed-token GEMM row sets depend on other tokens; --moe-compute exact is bitwise")

    # negative controls: the probe must catch the pre-v8 leak
    for arm in ("dense_workspace", "grounded", "looped_untied"):
        pr = probe("toy", arm, args, legacy=True)
        record("L", f"L2_detects_legacy_leak_{arm}", pr["max_dlogit"] > 0.0,
               f"max|dlogit| {pr['max_dlogit']:.3e}", "> 0 (leak detected)",
               "pre-v8 non-causal workspace rebuilt via allow_noncausal_legacy")

    # v9.1 negative control: looped_clean_ws with a NON-causal workspace swapped
    # in must be caught by the same probe (the probe has power on this arm)
    orig_bm = T.build_model

    def leaky_ws(arm, cfg, a_, device, legacy=None):
        model, meta = orig_bm(arm, cfg, a_, device, legacy=legacy)
        c = _copy.deepcopy(cfg.workspace); c.causal = False; c.n_slots = model.workspace.n_slots
        model.workspace = GlobalWorkspace(cfg.backbone.d_model, c, cfg.backbone.norm_eps)
        return model, meta
    T.build_model = leaky_ws
    try:
        pr = probe("toy", "looped_clean_ws", a_u)
    finally:
        T.build_model = orig_bm
    record("L", "L9_detects_noncausal_workspace_in_looped_clean_ws", pr["max_dlogit"] > 0.0,
           f"max|dlogit| {pr['max_dlogit']:.3e}", "> 0 (leak detected)",
           "the arm's workspace replaced by the pre-v8 global write")

    # the pre-training guard is a hard error on a procedural task
    import tempfile
    a_m = _copy.copy(args); a_m.task = "maze"
    a_m.ckpt_dir = tempfile.mkdtemp(); a_m.log_dir = tempfile.mkdtemp()
    orig = T.build_model

    def leaky(arm, cfg, a_, device, legacy=None):
        c = _copy.deepcopy(cfg); c.workspace.causal = False
        return orig(arm, c, a_, device, legacy=True)
    T.build_model = leaky
    refused, msg = False, ""
    try:
        T.run_one(a_m, "dense_workspace", 0, cpu)
    except SystemExit as e:
        refused, msg = True, str(e)[:70]
    finally:
        T.build_model = orig
    record("L", "L3_guard_refuses_noncausal_maze_run", refused, msg or "trained anyway", "SystemExit",
           "hard error before the first step, not a warning")

    # the answer token is never in the toy model input
    ok_all, detail = True, []
    for mode in T.EDGE_WEIGHT_MODES:
        for cot in (False, True):
            w = T.SCMWorld(12, 5, 24, cot=cot, edge_weights=mode)
            b = w.sample(_np.random.default_rng(3), 256)
            x = w.model_input(b["input_ids"], b["ans_cue"])
            try:
                w.assert_answer_absent(x, b["ans_cue"])
                ok = True
            except AssertionError:
                ok = False
            if not cot:
                ok = ok and x.shape[1] == w.ans_pos            # input ends at the cue
            ok_all &= ok
            detail.append(f"{mode}/{'cot' if cot else 'plain'}: len {x.shape[1]}{' (=ans_pos)' if not cot else ''}")
    record("L", "L4_answer_token_never_in_toy_input", ok_all, "; ".join(detail), "absent",
           "inputs are truncated at the ANS cue (CoT: blanked after each example's own cue)")

    # eval hygiene: hop3plus reaches the 200 floor at N=12 (it did not under v7)
    w12 = T.SCMWorld(12, 5, 24)                      # v9 default: weights shown; same random stream
    es = T.StratifiedEvalSet(w12, n_per=200, seed=12345)
    es_old = T.StratifiedEvalSet(w12, n_per=200, seed=12345, max_draws=400, legacy_early_stop=True)
    record("L", "L5_hop3plus_reaches_200_at_N12", es.counts["hop3plus"] >= 200,
           f"v8 {es.counts['hop3plus']} ({es.draws:,} draws); v7 rule {es_old.counts['hop3plus']} "
           f"({es_old.draws:,} draws)", ">= 200",
           "v7 stopped at the first batch with no example of an under-filled stratum")


# ===========================================================================
def test_identifiability():
    """Section M (v9). The task's targets must be a function of the model
    input. An oracle that is pure Python and reads ONLY the model-input tokens
    must score exactly 1.0 on every stratum (toy: weights shown or unit; maze,
    sudoku, arith), the v8 task (weights hidden) must be flagged with its
    Bayes ceiling, and the harness must refuse to train on it."""
    print("\nM. identifiability: a token-only oracle must score exactly 1.0 on every stratum")
    import copy as _copy
    import tempfile
    import numpy as _np
    import train as T
    import tasks as TK
    cpu = torch.device("cpu")
    names = T.SCMWorld.stratum_names()
    hops = ("hop1", "hop2", "hop3plus")

    def fmt(d, cnt):
        return " ".join(f"{k} {d[k]:.3f} (n={cnt[k]})" for k in d if cnt[k])

    # --- M1: shown and unit are identifiable, in every format variant -------
    variants = [("default_N12_K5_E24", dict(n_vars=12, n_values=5, max_edges=24), 200),
                ("hide_order", dict(n_vars=12, n_values=5, max_edges=24, hide_order=True), 100),
                ("topological_edges", dict(n_vars=12, n_values=5, max_edges=24, edge_order="topological"), 100),
                ("ood_N20_E40", dict(n_vars=20, n_values=5, max_edges=40, vocab_vars=20), 100),
                ("K8", dict(n_vars=12, n_values=8, max_edges=24), 100),
                ("cot_compact", dict(n_vars=12, n_values=5, max_edges=24, cot=True), 100)]
    sets = {}
    for mode in ("shown", "unit"):
        for vname, kw, n_per in variants:
            w = T.SCMWorld(edge_weights=mode, **kw)
            es = T.StratifiedEvalSet(w, n_per=n_per, seed=12345)
            sets[(mode, vname)] = es
            ok = all(es.oracle_ceiling[nm] == 1.0 for nm in names if es.counts[nm]) \
                and all(es.counts[nm] >= n_per for nm in names)
            note = "oracle reads the input truncated at the ANS cue"
            if w.cot:
                ok = ok and es.oracle_chain_all == 1.0
                note = f"free-running input (through CHAIN); gold chain reproduced {es.oracle_chain_all:.3f}"
            record("M", f"M1_oracle_{mode}_{vname}", ok, fmt(es.oracle_ceiling, es.counts),
                   "1.0 on every stratum", note)

    # --- M2: hidden (the v8 task) is NOT identifiable ------------------------
    w_h = T.SCMWorld(12, 5, 24, edge_weights="hidden")
    es_h = T.StratifiedEvalSet(w_h, n_per=200, seed=12345)
    oc = es_h.oracle_ceiling
    record("M", "M2_hidden_weights_unidentifiable",
           oc["nondesc"] == 1.0 and oc["self"] == 1.0 and all(1.0 / w_h.K < oc[h] < 0.6 for h in hops),
           fmt(oc, es_h.counts), "nondesc/self 1.0; every hop stratum in (1/K, 0.6)",
           "Monte Carlo Bayes ceiling: W resampled from the prior (64 draws), U re-abducted")
    es_s = sets[("shown", "default_N12_K5_E24")]
    record("M", "M2b_hidden_ceiling_near_single_path_closed_form",
           all(abs(oc[h] - 0.40) < 0.08 for h in hops),
           " ".join(f"{h} {oc[h]:.3f}" for h in hops), "each within 0.08 of 0.40",
           "single-path closed form at K=5: P(null do) + P(not null)/(K-1) = 0.2 + 0.8/4 = 0.40")

    # --- M3: the weight tokens are load-bearing (negative control) ----------
    w_s = es_s.world
    ids2 = es_s.data["input_ids"].clone()
    g0, g1 = w_s.off_graph, w_s.off_graph + 3 * w_s.E
    seg = ids2[:, g0:g1]
    seg[(seg >= w_s.WGT0) & (seg < w_s.WGT0 + w_s.K - 1)] = w_s.WGT0          # every weight -> 1
    p2, _ = w_s.oracle_answers({**es_s.data, "input_ids": ids2})
    hit2 = (p2 == es_s.data["answer"]).float()
    acc2 = {nm: float(hit2[es_s.strat == i].mean()) for i, nm in enumerate(names)}
    record("M", "M3_overwriting_weight_tokens_breaks_the_oracle",
           acc2["nondesc"] == 1.0 and acc2["self"] == 1.0 and all(acc2[h] < 0.6 for h in hops),
           fmt(acc2, es_s.counts), "hop strata < 0.6, nondesc/self 1.0",
           "all WGT tokens rewritten to WGT_1 in the input: the answer follows the tokens, not the generator")

    # --- M4: the oracle reads the model input and nothing else --------------
    junk = {k: torch.randint(0, 3, v.shape).to(v.dtype) if k not in ("input_ids", "ans_cue", "chain_len") else v
            for k, v in es_s.data.items()}
    p3, _ = w_s.oracle_answers(junk)
    p1, _ = w_s.oracle_answers(es_s.data)
    x_or = w_s.oracle_input(es_s.data["input_ids"], es_s.data["ans_cue"])
    es_c = sets[("shown", "cot_compact")]
    x_c = es_c.world.oracle_input(es_c.data["input_ids"], es_c.data["ans_cue"])
    spec = w_s.token_spec()
    plain = T.toy_oracle(spec, [int(v) for v in x_or[0].tolist()])
    ok4 = (torch.equal(p1, p3) and x_or.shape[1] == w_s.ans_pos and x_c.shape[1] == es_c.world.off_chain + 1
           and bool((x_c[:, -1] == es_c.world.CHAIN).all()) and plain["answer"] == int(p1[0])
           and isinstance(spec, tuple) and not any(torch.is_tensor(f) for f in spec))
    record("M", "M4_oracle_reads_only_model_input_tokens", ok4,
           f"predictions unchanged with every generator array randomised: {torch.equal(p1, p3)}; "
           f"input len {x_or.shape[1]} (= ans_pos, answer absent); CoT input len {x_c.shape[1]} (ends at CHAIN)",
           "token-only", "toy_oracle(spec, list[int]); spec is a tuple of token ids")

    # --- M5: format bookkeeping ---------------------------------------------
    rows = []
    ok5 = True
    for kw in (dict(), dict(hide_order=True), dict(edge_order="topological"), dict(cot=True), dict(vocab_vars=20)):
        ws_, wh, wu = (T.SCMWorld(12, 5, 24, edge_weights=m, **kw) for m in ("shown", "hidden", "unit"))
        bs, bh, bu = (w.sample(_np.random.default_rng(5), 256) for w in (ws_, wh, wu))
        E = ws_.E
        g = bs["input_ids"][:, 2:2 + 3 * E].reshape(-1, E, 3)
        stripped = torch.cat([bs["input_ids"][:, :2], g[:, :, :2].reshape(-1, 2 * E), bs["input_ids"][:, 2 + 3 * E:]], 1)
        pad_ok = bool(((g[:, :, 0] == ws_.PAD) == (g[:, :, 2] == ws_.PAD)).all())      # unused slot = PAD PAD PAD
        nv = kw.get("vocab_vars", 12)
        chain = (1 + 2 * 12) if kw.get("cot") else 0
        ok = (torch.equal(stripped, bh["input_ids"]) and pad_ok
              and ws_.seq_len == wh.seq_len + E and wh.seq_len == wu.seq_len == 2 * E + 12 + 11 + chain
              and wh.vocab_size == wu.vocab_size == 9 + nv + 5 and ws_.vocab_size == wh.vocab_size + 4
              and all(torch.equal(bs[k], bh[k]) for k in ("answer", "hop", "obs_values", "A", "W", "query"))
              and all(torch.equal(bu[k], bh[k]) for k in ("A", "hop", "do_node", "do_value", "query"))
              and torch.equal(bu["W"], bu["A"].long()))
        ok5 &= ok
        rows.append(f"{kw or 'default'}: T {wh.seq_len}->{ws_.seq_len}, vocab {wh.vocab_size}->{ws_.vocab_size}")
    record("M", "M5_shown_is_hidden_plus_one_weight_token_per_edge", ok5, "; ".join(rows),
           "T + E, vocab + (K-1), same worlds",
           "shown with its weight column deleted equals hidden token for token; one seed, same graphs/answers")

    # --- M6: assert_parity covers the weights -------------------------------
    ok6, n6 = True, 0
    for mode in T.EDGE_WEIGHT_MODES:
        for kw in (dict(), dict(hide_order=True), dict(cot=True), dict(edge_order="topological", hide_order=True)):
            w = T.SCMWorld(12, 5, 24, edge_weights=mode, **kw)
            b = w.sample(_np.random.default_rng(11), 256)
            try:
                w.assert_parity(b)
                if mode != "hidden":
                    ok6 &= torch.equal(w.weight_tokens(b["input_ids"]), b["W"])
                    ok6 &= torch.equal((b["W"] > 0).float(), w.graph_tokens(b["input_ids"]))
            except AssertionError:
                ok6 = False
            n6 += 1
    w = T.SCMWorld(12, 5, 24)
    b = w.sample(_np.random.default_rng(11), 64)
    row = int(torch.nonzero(b["n_edges"] > 0)[0])
    t = b["input_ids"].clone()
    t[row, w.off_graph + 2] = w.WGT0 + (int(t[row, w.off_graph + 2]) - w.WGT0 + 1) % (w.K - 1)
    caught = False
    try:
        w.assert_parity({**b, "input_ids": t})
    except AssertionError:
        caught = True
    hidden_raises = False
    try:
        T.SCMWorld(12, 5, 24, edge_weights="hidden").weight_tokens(b["input_ids"])
    except ValueError:
        hidden_raises = True
    record("M", "M6_parity_decodes_weights_from_tokens", ok6 and caught and hidden_raises,
           f"{n6} mode x format combinations decode A and W exactly; one altered weight token caught: {caught}; "
           f"hidden has nothing to parse: {hidden_raises}", "exact decode, tamper detected")

    # --- M7: the restricted / rebalanced training streams --------------------
    w = T.SCMWorld(12, 5, 24)
    b1 = w.sample_strata(_np.random.default_rng(2), 256, [names.index("hop1")])
    b2, mix = T.rebalanced_batch(w, 0, 3, 256)
    ok7 = True
    for bb in (b1, b2):
        try:
            w.assert_parity(bb)
        except AssertionError:
            ok7 = False
        pp, _ = w.oracle_answers(bb)
        ok7 &= bool((pp == bb["answer"]).all())
    ok7 &= bool((b1["hop"] == 1).all()) and all(abs(mix[k] - 0.25) < 0.02 for k in T.SCMWorld.REBALANCE_BUCKETS)
    record("M", "M7_sample_strata_and_rebalanced_identifiable", ok7,
           f"hop1-only batch all hop 1: {bool((b1['hop'] == 1).all())}; rebalanced mix "
           + " ".join(f"{k}={mix[k]:.2f}" for k in T.SCMWorld.REBALANCE_BUCKETS) + "; oracle 1.0 on both",
           "parity + oracle 1.0")

    # --- M8: the harness refuses unidentifiable training ---------------------
    def refused(fn):
        try:
            fn()
        except SystemExit as e:
            return str(e)
        return ""
    base = T.build_parser().parse_args(["--task", "toy", "--preset", "tiny"])
    T.apply_smoke_defaults(base)
    base.harness_version = T.HARNESS_VERSION
    base.ckpt_dir, base.log_dir = tempfile.mkdtemp(), tempfile.mkdtemp()
    m_a = refused(lambda: T.main(["--smoke", "--task", "toy", "--arms", "dense_flops", "--seeds", "0",
                                  "--edge-weights", "hidden", "--ckpt-dir", base.ckpt_dir, "--log-dir", base.log_dir]))
    a_ok = _copy.copy(base); a_ok.edge_weights, a_ok.allow_unidentifiable = "hidden", True
    m_b = refused(lambda: T.check_identifiability_flags(a_ok, ("dense_flops",)))
    record("M", "M8a_hidden_refused_without_allow_flag",
           "[identifiability]" in m_a and "--allow-unidentifiable" in m_a and m_b == ""
           and not os.listdir(base.ckpt_dir),
           (m_a[:60] + "...") if m_a else "trained anyway", "SystemExit; passes with --allow-unidentifiable",
           "raised in main() before any model is built; no checkpoint written")
    a_c = _copy.copy(base); a_c.hide_order = True
    m_c = refused(lambda: T.check_identifiability_flags(a_c, ("dense_cot",)))
    w_c = T.SCMWorld(12, 5, 24, cot=True, hide_order=True)
    es_ch = T.StratifiedEvalSet(w_c, n_per=100, seed=12345)
    record("M", "M8b_cot_with_hidden_order_refused",
           "[identifiability]" in m_c and es_ch.oracle_ceiling_all == 1.0 and es_ch.oracle_chain_all < 1.0,
           f"answer ceiling {es_ch.oracle_ceiling_all:.3f}, gold-chain ceiling {es_ch.oracle_chain_all:.3f}",
           "answer 1.0, chain < 1.0, SystemExit",
           "the chain is emitted in TRUE topological order, which relabelled tokens do not determine")

    # a world that hides its weights while claiming not to (the v8 defect) must be caught by the ORACLE
    class SecretWeights(T.SCMWorld):
        def sample(self, rng, batch):
            self.edge_weights = "hidden"
            try:
                return super().sample(rng, batch)
            finally:
                self.edge_weights = "unit"
    a_u = _copy.copy(base); a_u.edge_weights = "unit"
    a_u.ckpt_dir, a_u.log_dir = tempfile.mkdtemp(), tempfile.mkdtemp()
    orig_world = T.SCMWorld
    T.SCMWorld = SecretWeights
    try:
        m_d = refused(lambda: T.run_one(a_u, "dense_flops", 0, cpu))
    finally:
        T.SCMWorld = orig_world
    record("M", "M8c_oracle_guard_catches_a_world_that_hides_its_weights",
           "[identifiability]" in m_d and "does not reach 1.0" in m_d,
           (m_d[:70] + "...") if m_d else "trained anyway", "SystemExit before step 0",
           "v8's defect re-created under a `unit` label: weights sampled, not in the tokens")

    class NoisyArith(TK.ArithmeticTask):
        def sample(self, rng, batch):
            b = super().sample(rng, batch)
            b["input_ids"][:, self.ans_start + self.ans_len - 1] = self.DIG0 + torch.from_numpy(
                rng.integers(0, 10, size=batch))
            return b
    a_p = _copy.copy(base); a_p.task = "arith"
    a_p.ckpt_dir, a_p.log_dir = tempfile.mkdtemp(), tempfile.mkdtemp()
    orig_bt = T.build_task
    T.build_task = lambda name, a_: NoisyArith(a_.arith_digits)
    try:
        m_e = refused(lambda: T.run_one(a_p, "dense_flops", 0, cpu))
    finally:
        T.build_task = orig_bt
    record("M", "M8d_oracle_guard_covers_procedural_tasks", "[identifiability]" in m_e,
           (m_e[:70] + "...") if m_e else "trained anyway", "SystemExit before step 0",
           "an arithmetic task whose last answer digit is random is refused")

    # --- M9: maze, sudoku, arith have no hidden parameter --------------------
    def proc(task, n, bs=256):
        rng = _np.random.default_rng(2026)
        agg = {}
        for _ in range(n // bs):
            b = task.sample(rng, bs)
            for nm, (acc, cnt) in TK.oracle_ceiling(task, b).items():
                a = agg.setdefault(nm, [0.0, 0]); a[0] += acc * cnt; a[1] += cnt
        return {nm: v[0] / v[1] for nm, v in agg.items()}, {nm: v[1] for nm, v in agg.items()}
    s4 = TK.SudokuTask(4); s4.pool_size = 64
    s9 = TK.SudokuTask(9); s9.pool_size = 16
    for label, task, n in (("arith_4digit", TK.ArithmeticTask(4), 2048), ("maze_7x7", TK.MazeTask(7), 2048),
                           ("sudoku_4x4", s4, 2048), ("sudoku_9x9", s9, 512)):
        acc, cnt = proc(task, n)
        record("M", f"M9_oracle_{label}", all(v == 1.0 for v in acc.values()) and len(acc) >= 3,
               fmt(acc, cnt), "1.0 on every stratum",
               "prompt-only solver (tokens before the first scored position); no hidden parameter")
    mz = TK.MazeTask(5)
    grid = [[mz.WALL] * 5 for _ in range(5)]
    for r_, c_ in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)):     # a 4-cell ring
        grid[r_][c_] = mz.OPEN
    grid[0][0], grid[2][2] = mz.START, mz.GOAL
    ring = [mz.BOS] + [v for row_ in grid for v in row_] + [mz.SEP]
    su = TK.SudokuTask(4)
    two = [su.BOS] + [su.BLANK] * 16 + [su.SEP]
    record("M", "M9b_oracles_count_solutions_not_assume_one", mz.oracle(ring) is None and su.oracle(two) is None,
           f"maze with two shortest paths -> {mz.oracle(ring)}; empty sudoku -> {su.oracle(two)}", "None, None",
           "an ambiguous prompt scores as a miss, so a non-unique target cannot pass M9")

    # --- M10: v8 checkpoints still load (as hidden) ---------------------------
    a_h = _copy.copy(base); a_h.edge_weights, a_h.allow_unidentifiable = "hidden", True
    a_h.ckpt_dir, a_h.log_dir = tempfile.mkdtemp(), tempfile.mkdtemp()
    a_h.steps, a_h.eval_every = 4, 2
    res = T.run_one(a_h, "dense_flops", 0, cpu)
    p9 = os.path.join(a_h.ckpt_dir, res["tag"] + "_latest.pt")
    st = torch.load(p9, map_location="cpu", weights_only=False)
    for k in ("edge_weights", "allow_unidentifiable", "oracle_samples", "gate"):   # flags v8 did not have
        st["args"].pop(k, None)
    st["args"]["harness_version"] = "v8"
    v8_dir = tempfile.mkdtemp()
    p8 = os.path.join(v8_dir, res["tag"][:-len("_w-hidden")] + "_latest.pt")       # v8 tags: no suffix
    torch.save(st, p8)
    rows_a = T.audit_checkpoint(p8, cpu, batch=64)
    ind = {r["stratum"]: r for r in rows_a if r["eval_vars"] == a_h.toy_vars}
    ok_a = (bool(rows_a) and all(r["harness"] == "v8" and r["edge_weights"] == "hidden" for r in rows_a)
            and all(r["acc_true"] == r["acc_corrupt"] == r["acc_pad"] == r["acc_trunc"] for r in rows_a)
            and ind["nondesc"]["oracle_ceiling"] == 1.0 and ind["hop1"]["oracle_ceiling"] < 1.0)
    record("M", "M10a_v8_checkpoint_audits_as_hidden", ok_a,
           f"{len(rows_a)} audit rows, harness v8, edge_weights hidden, hop1 oracle ceiling "
           f"{ind['hop1']['oracle_ceiling']:.2f}", "loads; ceiling reported",
           "a checkpoint whose saved args predate --edge-weights")
    a_r = _copy.copy(base); a_r.ckpt_dir, a_r.log_dir = v8_dir, tempfile.mkdtemp()
    a_r.steps, a_r.eval_every = 4, 2
    m_f = refused(lambda: T.run_one(a_r, "dense_flops", 0, cpu))                   # shown: same file name
    a_r2 = _copy.copy(a_r); a_r2.edge_weights, a_r2.allow_unidentifiable, a_r2.steps = "hidden", True, 6
    res2 = T.run_one(a_r2, "dense_flops", 0, cpu)
    record("M", "M10b_v8_checkpoint_resumes_only_as_hidden",
           "--edge-weights='hidden'" in m_f and "v8 checkpoint" in m_f and res2["steps_done"] == 6
           and os.path.exists(os.path.join(v8_dir, res2["tag"] + "_latest.pt")),
           f"shown run refused: {bool(m_f)}; hidden run continued 4 -> {res2['steps_done']} steps",
           "refused under shown; continues under hidden --allow-unidentifiable")

    # --- M11: logs ------------------------------------------------------------
    import csv as _csv
    ev = [f for f in os.listdir(a_h.log_dir) if f.startswith("eval_")]
    with open(os.path.join(a_h.log_dir, ev[0]), newline="", encoding="utf-8") as fh:
        erows = list(_csv.DictReader(fh))
    ans = [r for r in erows if r["metric"] == "answer"]
    ok_l = (bool(ans) and all(r["edge_weights"] == "hidden" and r["oracle_ceiling"] != "" for r in ans)
            and all(float(r["oracle_ceiling"]) == 1.0 for r in ans if r["stratum"] in ("nondesc", "self")))
    old = os.path.join(tempfile.mkdtemp(), "eval_x.csv")
    with open(old, "w", newline="", encoding="utf-8") as fh:
        fh.write("step,arm,acc\n0,dense,0.4\n")
    redirected = T._csv_path_for(T.pathlib.Path(old), T.EVAL_FIELDS)
    same = T._csv_path_for(T.pathlib.Path(os.path.join(a_h.log_dir, ev[0])), T.EVAL_FIELDS)
    record("M", "M11_eval_csv_carries_oracle_ceiling", ok_l and redirected.name == f"eval_x_{T.HARNESS_VERSION}.csv"
           and same.name == ev[0],
           f"{len(ans)} answer rows with edge_weights + oracle_ceiling; old-header file -> {redirected.name}",
           "columns present; older CSVs never appended to")

    # --- M12: --gate ----------------------------------------------------------
    def grow(acc):
        return [{"eval_vars": base.toy_vars, "n_loops": "", "metric": "answer", "stratum": s_, "acc": v,
                 "wilson_lo": v - 0.01, "wilson_hi": min(1.0, v + 0.01), "n": 214}
                for s_, v in (("nondesc", 1.0), ("self", 1.0), ("hop1", acc))]
    a_g = _copy.copy(base); a_g.gate = "hop1:0.99"
    g_pass = T.run_gates("dense_flops", grow(0.995), a_g)
    g_fail = T.run_gates("dense_flops", grow(0.42), a_g)
    bad = refused(lambda: T.main(["--task", "toy", "--gate", "hop9:0.99"]))
    record("M", "M12_gate_flag", g_pass["gate_run"] == "pass" and g_fail["gate_run"] == "FAILED" and bool(bad),
           f"0.995 -> {g_pass['gate_run']}; 0.42 -> {g_fail['gate_run']}; unknown stratum rejected: {bool(bad)}",
           "pass / FAILED", "main() exits with status 3 when a gated run fails")


# ===========================================================================
def test_looped_clean_ws():
    """Section N (v9.1). looped_clean_ws must be looped_clean plus the causal
    slot workspace and nothing else: same forward, same loss, same init of
    every shared parameter under the same seed, the same global RNG stream
    afterwards; the workspace is dense_workspace's module, visited once per
    loop pass with the slot state carried (not detached) between passes; and
    with the workspace's broadcast gate forced to zero the logits are
    looped_clean's. Positive controls show the checks have power (gate open:
    the logits differ). The guards -- causality, oracle, copy gate -- apply."""
    print("\nN. looped_clean_ws = looped_clean + the causal slot workspace, and nothing else (v9.1)")
    import contextlib as _ctx
    import copy as _copy
    import csv as _csv
    import io as _io
    import tempfile
    import numpy as _np
    import torch.nn.functional as _F
    import train as T
    cpu = torch.device("cpu")
    WS, CL = "looped_clean_ws", "looped_clean"

    def mk(ew="unit", out_init="scaled", **kw):
        a = T.build_parser().parse_args(["--task", "toy", "--preset", "tiny", "--edge-weights", ew,
                                         "--out-init", out_init])
        T.apply_smoke_defaults(a)
        a.harness_version = T.HARNESS_VERSION
        for k, v in kw.items():
            setattr(a, k, v)
        return a

    def build(arm, a, seed=0, cfg_edit=None):
        world = T.SCMWorld(a.toy_vars, a.toy_values, a.toy_max_edges,
                           vocab_vars=max([a.toy_vars] + list(a.eval_vars)), edge_weights=a.edge_weights)
        cfg = T.build_config(a, world, max_seq_len=world.seq_len)
        if cfg_edit is not None:
            cfg_edit(cfg)
        T.seed_everything(seed)
        model, meta = T.build_model(arm, cfg, a, cpu)
        return model.eval(), meta, world, cfg, torch.get_rng_state().clone()

    def run(model, arm, world, cfg, a, ids, n_loops=None):
        return model(ids, **T.fwd_kwargs(arm, world, ids, cfg, a, None, n_loops))

    def noise_(params, seed):
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in params:
                sc = float(p.detach().float().std()) if p.numel() > 1 else 0.0
                p.add_(torch.randn(p.shape, generator=g) * max(sc, 0.02))

    # --- N1 / N2: same seed -> same shared parameters, same RNG stream --------
    worst, keys_ok, rng_ok, n_shared, n_extra = 0.0, True, True, 0, 0
    for ew in ("shown", "unit"):
        for oi in ("zero", "scaled"):
            a = mk(ew, oi)
            m0, _, _, _, r0 = build(CL, a)
            m1, _, _, _, r1 = build(WS, a)
            s0, s1 = m0.state_dict(), m1.state_dict()
            extra = [k for k in s1 if k not in s0]
            keys_ok &= set(s0) <= set(s1) and bool(extra) and all(k.startswith("workspace.") for k in extra)
            worst = max(worst, max(float((s0[k].float() - s1[k].float()).abs().max()) for k in s0))
            rng_ok &= bool(torch.equal(r0, r1))
            n_shared, n_extra = len(s0), len(extra)
    record("N", "N1_same_seed_shared_parameters_bit_identical", worst == 0.0 and keys_ok,
           f"max |d param| {worst:.1e} over {n_shared} shared tensors; {n_extra} extra tensors, all workspace.*",
           "0.0; extra keys only under workspace.", "shown and unit, --out-init zero and scaled")
    record("N", "N2_global_rng_state_after_build_identical", rng_ok,
           "torch global RNG state equal after build_model" if rng_ok else "RNG state differs",
           "equal", "the workspace is initialised from a private generator; later global draws coincide")

    # --- N3 / N4: gate forced to zero reproduces looped_clean; open, it does not
    d_closed, d_open, b_closed, b_open, n_case = 0.0, float("inf"), 0.0, float("inf"), 0
    for ew in ("shown", "unit"):
        a = mk(ew, "scaled")                       # scaled: the broadcast is live at init
        for weights in ("init", "noise"):
            m0, _, world, cfg, _ = build(CL, a)
            m1, _, _, _, _ = build(WS, a)
            if weights == "noise":                 # arbitrary (non-init) weights, incl. the workspace's
                noise_(list(m0.parameters()), 11)
                m1.load_state_dict(m0.state_dict(), strict=False)
                noise_(list(m1.workspace.parameters()), 12)
            m2 = _copy.deepcopy(m1).close_workspace_gate_()
            ids = world.sample(_np.random.default_rng(5), 4)["input_ids"]     # full sequence incl. the answer
            for nl in (1, a.r):
                with torch.no_grad():
                    ref = run(m0, CL, world, cfg, a, ids, nl)["logits"].float()
                    o_open = run(m1, WS, world, cfg, a, ids, nl)
                    o_closed = run(m2, WS, world, cfg, a, ids, nl)
                d_closed = max(d_closed, float((o_closed["logits"].float() - ref).abs().max()))
                d_open = min(d_open, float((o_open["logits"].float() - ref).abs().max()))
                b_closed = max(b_closed, max(o_closed["ws_bcast_rms"]))
                b_open = min(b_open, min(o_open["ws_bcast_rms"]))
                n_case += 1
    record("N", "N3_write_gate_zero_reproduces_looped_clean_logits", d_closed <= 1e-5 and b_closed == 0.0,
           f"max |d logit| {d_closed:.1e}, max broadcast RMS {b_closed:.1e} over {n_case} cases", "<= 1e-5 (and broadcast 0)",
           "shown and unit; init and noise-perturbed weights; 1 and R loops; gate = workspace.bcast_gate, "
           "the module's only path into the token stream")
    record("N", "N4_gate_open_changes_the_logits", d_open > 1e-3 and b_open > 0.0,
           f"min over the same {n_case} cases: |d logit| {d_open:.3f}, broadcast RMS {b_open:.4f}", "> 1e-3 and > 0",
           "positive control: the workspace is wired into the forward, so N3 is not vacuous")

    # --- N5: the module is dense_workspace's; slot default 8 -------------------
    a = mk("unit", "scaled", n_slots=8)
    md, _, _, _, _ = build("dense_workspace", a)
    a = mk("unit", "scaled")                       # --n-slots not given
    m1, meta1, world, cfg, _ = build(WS, a, cfg_edit=lambda c: setattr(c.workspace, "n_slots", 16))
    wd, w1 = md.workspace, m1.workspace
    shapes = lambda w: {k: tuple(v.shape) for k, v in w.state_dict().items()}
    cfg_same = all(getattr(wd.cfg, k) == getattr(w1.cfg, k) for k in
                   ("n_slots", "n_heads", "write_temperature", "causal", "write_mode", "causal_mlp"))
    a4 = mk("unit", "scaled", n_slots=4)
    m4, _, _, _, _ = build(WS, a4)
    record("N", "N5_workspace_is_dense_workspaces_module_default_8_slots",
           type(w1) is type(wd) is GlobalWorkspace and shapes(w1) == shapes(wd) and cfg_same and w1.causal
           and w1.write_mode == "competition" and w1.n_slots == 8 and meta1["n_slots"] == 8
           and m4.workspace.n_slots == 4,
           f"{type(w1).__name__}, causal {w1.causal}, write_mode {w1.write_mode}, {w1.n_slots} slots with a "
           f"preset default of 16 (4 with --n-slots 4); {len(shapes(w1))} tensors, shapes equal to dense_workspace's",
           "same class, config and parameter shapes; 8 slots", "dense_workspace built with --n-slots 8")

    # --- N6: one visit per loop pass; slot state carried, not detached ---------
    a = mk("unit", "scaled")
    m1, _, world, cfg, _ = build(WS, a)
    ids = world.sample(_np.random.default_rng(6), 3)["input_ids"]
    seen = []
    h = m1.workspace.register_forward_hook(lambda mod, inp, out: seen.append((inp[1], out[1])))
    counts = {}
    for nl in (1, a.r):
        seen.clear()
        o = run(m1, WS, world, cfg, a, ids, nl)
        counts[nl] = (len(seen), len(o["ws_bcast_rms"]), o["n_steps_executed"])
    seen.clear()
    o = run(m1, WS, world, cfg, a, ids, a.r)
    carried = seen[1][0] is seen[0][1]                       # visit 2 receives visit 1's slot state
    g = torch.autograd.grad(seen[1][1].sum(), seen[0][1], retain_graph=True)[0]
    per_pos = seen[0][1].dim() == 4 and seen[0][1].shape[1] == ids.shape[1]
    h.remove()
    record("N", "N6_one_visit_per_loop_pass_slots_carried_with_gradient",
           all(c == (nl, nl, nl) for nl, c in counts.items()) and carried and per_pos
           and float(g.abs().max()) > 0.0,
           f"visits {{loops: (calls, diagnostics, executed)}} = {counts}; visit 2 input is visit 1 output: {carried}; "
           f"per-position slots {tuple(seen[0][1].shape)}; max |d slots_2 / d slots_1| {float(g.abs().max()):.2e}",
           "calls == loops; carried; gradient > 0", "full BPTT: the slot state is not detached between passes")

    # --- N7: every workspace parameter is trained by plain CE ------------------
    m1.train()
    o = run(m1, WS, world, cfg, a, ids, a.r)
    terms = m1.loss(o, ids)
    ce = _F.cross_entropy(o["logits"][:, :-1].reshape(-1, o["logits"].shape[-1]), ids[:, 1:].reshape(-1))
    m1.zero_grad()
    terms["total"].backward()
    dead = [n for n, p in m1.workspace.named_parameters() if p.grad is None or float(p.grad.abs().max()) == 0.0]
    d_ce = float((terms["lm"] - ce).detach().abs())
    record("N", "N7_plain_ce_reaches_every_workspace_parameter",
           set(terms) == {"lm", "total"} and terms["total"] is terms["lm"] and d_ce == 0.0
           and not dead,
           f"loss terms {sorted(terms)}; total is lm: {terms['total'] is terms['lm']}; |lm - CE| "
           f"{d_ce:.1e}; workspace parameters without gradient: {dead or 'none'}",
           "lm == total == CE; none", "--out-init scaled (under zero, out_proj starts at 0 and gates the rest at step 0)")
    m1.eval()

    # --- N8: the arm definition differs from looped_clean in the workspace only -
    a = mk("unit", "zero")
    m0, meta0, _, _, _ = build(CL, a)
    m1, meta1, _, _, _ = build(WS, a)
    differ = sorted(k for k in meta0 if meta0[k] != meta1.get(k))
    added = sorted(k for k in meta1 if k not in meta0)
    n_ws = sum(p.numel() for p in m1.workspace.parameters())
    same_code = (T.LoopedCleanWS.forward is T.LoopedClean.forward and T.LoopedCleanWS.loss is T.LoopedClean.loss
                 and T.LoopedCleanWS._init_parameters is T.LoopedClean._init_parameters
                 and T.LoopedCleanWS._stack is T.LoopedClean._stack)
    no_moe = not any(hasattr(mm, "exact_compute") for mm in m1.modules())
    record("N", "N8_arm_definition_differs_only_in_the_workspace",
           differ == ["arm", "params", "trainable", "workspace"] and same_code and no_moe
           and added == ["n_slots", "workspace_causal", "workspace_params", "workspace_visits", "write_mode", "ws_mlp"]
           and meta1["params"] - meta0["params"] == n_ws == meta1["workspace_params"]
           and WS in T.LOOPED_ARMS and WS not in T.CARMA_ARMS and WS not in T.DENSE_MATCH
           and (meta1["moe"], meta1["pondernet"], meta1["aux_losses"], meta1["bptt"],
                meta1["loop_branch_scale"], meta1["sandwich_norm"]) == (False, False, False, "full", "1/R", True),
           f"meta keys that differ: {differ}; added: {added}; forward/loss/init are LoopedClean's own functions: "
           f"{same_code}; MoE modules: {not no_moe}; params {meta1['params']:,} = {meta0['params']:,} + {n_ws:,}",
           "arm, params, trainable, workspace", "not a CARMA arm: no auxiliary loss, PonderNet or halting path in run_one")

    # --- N9: init rule of the workspace = DenseBaseline's ----------------------
    a = mk("unit", "scaled")
    m1, _, world, cfg, _ = build(WS, a)
    ws = m1.workspace
    ratio = {n: float(mod.weight.std()) / (mod.in_features ** -0.5 * (m1.res_scale if mod is ws.out_proj else 1.0))
             for n, mod in ws.named_modules() if isinstance(mod, torch.nn.Linear)}
    a_z = mk("unit", "zero")
    m0z, _, world_z, cfg_z, _ = build(CL, a_z)
    m1z, _, _, _, _ = build(WS, a_z)
    ids = world_z.sample(_np.random.default_rng(7), 4)["input_ids"]
    with torch.no_grad():
        dz = float((run(m1z, WS, world_z, cfg_z, a_z, ids)["logits"] - run(m0z, CL, world_z, cfg_z, a_z, ids)["logits"]).abs().max())
    core_live = min(float(p.detach().abs().max()) for n, p in m1z.core.named_parameters()
                    if n.endswith(("wo.weight", "w2.weight"))) > 0.0      # the core's residual output projections
    record("N", "N9_workspace_init_follows_the_dense_rule",
           all(0.9 < v < 1.1 for v in ratio.values()) and float(m1z.workspace.out_proj.weight.abs().max()) == 0.0
           and dz == 0.0 and core_live,
           f"std / (fan-in rule, out_proj x res_scale): min {min(ratio.values()):.3f} max {max(ratio.values()):.3f} over "
           f"{len(ratio)} Linear layers; --out-init zero: out_proj max {float(m1z.workspace.out_proj.weight.abs().max()):.1e}, "
           f"|d logit| vs looped_clean at init {dz:.1e}, core wo/w2 non-zero: {core_live}",
           "ratios in (0.9, 1.1); out_proj 0; 0.0", "under the default --out-init zero the arm starts as looped_clean's function")

    # --- N10: tags -------------------------------------------------------------
    a = mk("unit", "zero")
    a8 = mk("unit", "zero", n_slots=8)
    tags = (T.run_tag("toy", WS, 0, a), T.run_tag("toy", WS, 0, a8), T.run_tag("toy", CL, 0, a))
    record("N", "N10_tag_always_carries_the_slot_count", tags[0] == tags[1] == "toy_looped_clean_ws_seed0_S8_w-unit"
           and tags[2] == "toy_looped_clean_seed0_w-unit", f"{tags[0]} (default) = {tags[1]} (--n-slots 8); {tags[2]}",
           "equal; looped_clean's v9 tag unchanged", "the default and an explicit --n-slots 8 are one run")

    # --- N11: the guards apply -------------------------------------------------
    def refused(fn):
        try:
            fn()
        except (SystemExit, ValueError) as e:
            return str(e)
        return ""

    def tmp(a_):
        a_ = _copy.copy(a_); a_.ckpt_dir, a_.log_dir = tempfile.mkdtemp(), tempfile.mkdtemp()
        return a_

    def grow(v):
        return [{"eval_vars": a.toy_vars, "n_loops": a.r, "metric": "answer", "stratum": s_, "acc": x,
                 "wilson_lo": x - 0.01, "wilson_hi": min(1.0, x + 0.01), "n": 200}
                for s_, x in (("nondesc", v), ("self", v), ("hop1", 0.5))]
    buf = _io.StringIO()
    with _ctx.redirect_stdout(buf):
        g_fail = T.run_gates(WS, grow(0.4), a)
        g_pass = T.run_gates(WS, grow(0.95), a)
    record("N", "N11a_copy_gate_applies", g_fail["gate_copy"] == "FAILED" and g_pass["gate_copy"] == "pass"
           and "REPORT AS A FAILED RUN" in buf.getvalue(),
           f"copy strata 0.40 -> {g_fail['gate_copy']} ('REPORT AS A FAILED RUN' printed: "
           f"{'REPORT AS A FAILED RUN' in buf.getvalue()}); 0.95 -> {g_pass['gate_copy']}", "FAILED / pass",
           "a workspace run that cannot copy is a failed run, not evidence about the workspace")

    class SecretWeights(T.SCMWorld):
        def sample(self, rng, batch):
            self.edge_weights = "hidden"
            try:
                return super().sample(rng, batch)
            finally:
                self.edge_weights = "unit"
    a_s = tmp(a)
    orig_world = T.SCMWorld
    T.SCMWorld = SecretWeights
    try:
        with _ctx.redirect_stdout(_io.StringIO()):
            m_o = refused(lambda: T.run_one(a_s, WS, 0, cpu))
    finally:
        T.SCMWorld = orig_world
    record("N", "N11b_oracle_guard_applies", "[identifiability]" in m_o and "does not reach 1.0" in m_o
           and not os.listdir(a_s.ckpt_dir), (m_o[:70] + "...") if m_o else "trained anyway",
           "SystemExit before step 0", "a `unit` world that hides its weights is refused for this arm too")

    a_l = tmp(a)
    orig_bm = T.build_model

    def leaky_ws(arm, cfg_, a_, device, legacy=None):
        model, meta = orig_bm(arm, cfg_, a_, device, legacy=legacy)
        c = _copy.deepcopy(cfg_.workspace); c.causal = False; c.n_slots = model.workspace.n_slots
        model.workspace = GlobalWorkspace(cfg_.backbone.d_model, c, cfg_.backbone.norm_eps)
        return model, meta
    T.build_model = leaky_ws
    try:
        with _ctx.redirect_stdout(_io.StringIO()):
            m_c = refused(lambda: T.run_one(a_l, WS, 0, cpu))
    finally:
        T.build_model = orig_bm
    m_leg = refused(lambda: T.build_model(WS, cfg, a, cpu, legacy=True))
    record("N", "N11c_causality_guard_applies_no_legacy_form", "[causal]" in m_c and "NOT causal" in m_c
           and not os.listdir(a_l.ckpt_dir) and "no pre-v8 form" in m_leg,
           ((m_c[:60] + "...") if m_c else "trained anyway") + f" | legacy build: {m_leg[:40] or 'built'}...",
           "SystemExit before step 0; legacy build refused", "non-causal workspace swapped in; the arm cannot be built non-causal")

    # --- N12: end to end on CPU, budget printed, default and explicit 8 resume -
    a_r = tmp(mk("unit", "zero", steps=4, eval_every=2))
    buf = _io.StringIO()
    with _ctx.redirect_stdout(buf):
        res = T.run_one(a_r, WS, 0, cpu)
        a_r2 = _copy.copy(a_r); a_r2.steps, a_r2.n_slots = 6, 8
        res2 = T.run_one(a_r2, WS, 0, cpu)
    log = buf.getvalue()
    twin, tmeta, world_t, cfg_t, _ = build(CL, mk("unit", "zero"))
    pb_ = world_t.sample(_np.random.default_rng(0), 64)                 # run_one's own probe example
    px = world_t.model_input(pb_["input_ids"][:1], torch.full_like(pb_["ans_cue"][:1], world_t.ans_cue_pos))
    f_clean = T.measure_flops_per_example(twin, px, **T.fwd_kwargs(CL, world_t, px, cfg_t, a_r))
    with open(os.path.join(a_r.log_dir, f"eval_{res['tag']}.csv"), newline="", encoding="utf-8") as fh:
        erows = list(_csv.DictReader(fh))
    ok_rows = (bool(erows) and all(r["arm"] == WS and r["harness"] == T.HARNESS_VERSION and r["n_slots"] == "8"
                                   and float(r["oracle_ceiling"]) == 1.0 for r in erows if r["metric"] == "answer"))
    record("N", "N12_cpu_run_prints_budget_and_resumes",
           res["steps_done"] == 4 and res2["steps_done"] == 6 and res["tag"] == res2["tag"]
           and res["causal_probe_dlogit"] == 0.0 and "gate_copy" in res and ok_rows
           and all(v == 1.0 for v in res["oracle_ceiling"].values())
           and res["looped_clean_params"] == tmeta["params"] and res["looped_clean_flops_per_example"] == f_clean
           and res["flops_per_example"] > f_clean and "vs looped_clean: params" in log and "[resume]" in log,
           f"{res['tag']}: 4 -> {res2['steps_done']} steps (resumed with --n-slots 8); causal probe "
           f"{res['causal_probe_dlogit']:.1e}; oracle ceiling {min(res['oracle_ceiling'].values()):.3f}; copy gate "
           f"{res['gate_copy']} (expected at 6 steps); params {res['params']:,} vs looped_clean {res['looped_clean_params']:,}; "
           f"MFLOP/ex {res['flops_per_example']/1e6:.2f} vs {res['looped_clean_flops_per_example']/1e6:.2f} "
           f"(x{res['flops_per_example']/res['looped_clean_flops_per_example']:.2f}, tiny preset)",
           "runs, resumes, twin budget = an independent looped_clean build", "tiny preset on CPU; no accuracy is claimed")

    # --- N13: --report reads v9 and v9.1 rows together, and nothing older ------
    src = os.path.join(a_r.log_dir, f"eval_{res['tag']}.csv")
    txt = open(src, encoding="utf-8").read()
    for name, old_arm, ver in (("eval_toy_looped_clean_seed0_w-unit.csv", CL, "v9"),
                               ("eval_toy_looped_clean_seed7_w-unit.csv", CL, "v8")):
        rows_ = list(_csv.DictReader(_io.StringIO(txt)))
        for r in rows_:
            r["arm"], r["harness"] = old_arm, ver
        with open(os.path.join(a_r.log_dir, name), "w", newline="", encoding="utf-8") as fh:
            w_ = _csv.DictWriter(fh, fieldnames=list(rows_[0])); w_.writeheader(); w_.writerows(rows_)
    rp = T.write_report(a_r.log_dir, "toy").read_text(encoding="utf-8")
    record("N", "N13_report_reads_v9_and_v9_1_rows_together",
           "| toy_looped_clean_seed0_w-unit |" in rp and f"| {res['tag']} |" in rp
           and "toy_looped_clean_seed7_w-unit" not in rp and "## looped_clean_ws" in rp,
           f"v9 run listed: {'| toy_looped_clean_seed0_w-unit |' in rp}; v9.1 run listed: {('| ' + res['tag'] + ' |') in rp}; "
           f"v8 run listed: {'toy_looped_clean_seed7_w-unit' in rp}", "True, True, False",
           "phase W reads the existing v9 looped_clean seed 0 beside the new runs; v8 rows (another task) stay out")


# ===========================================================================
def test_path_scoring_and_rescore():
    """Section O (v9.2). Per-example path statistics are computed from the
    model-input tokens and reproduce every answer; the P strata and the
    single-shift baseline are rows, not columns (the eval CSV header is the
    v9.1 header); the multi-path set holds >= 400 P >= 2 queries per hop
    stratum under a fixed seed; --rescore evaluates a checkpoint without
    training or writing to its run, reproduces the run's own final eval,
    refuses worlds beyond the checkpoint's vocabulary, and its per-pass
    readout is the model at the last pass and causal at every pass. v9.2.1:
    the readout control runs in strict fp32 against an eager forward with a
    strict and a relaxed tier, and a failed control is reported after every
    output file is written (exit status 4)."""
    print("\nO. per-example path statistics, the multi-path set and --rescore (v9.2)")
    import contextlib as _ctx
    import copy as _copy
    import csv as _csv
    import hashlib as _hl
    import io as _io
    import tempfile
    import numpy as _np
    import train as T
    cpu = torch.device("cpu")

    def mk(ew="unit", **kw):
        a = T.build_parser().parse_args(["--task", "toy", "--preset", "tiny", "--edge-weights", ew])
        T.apply_smoke_defaults(a)
        a.harness_version = T.HARNESS_VERSION
        a.r = a.r or 2
        a._lr_in_tag = False
        for k, v in kw.items():
            setattr(a, k, v)
        return a

    def read(path):
        with open(path, newline="", encoding="utf-8") as fh:
            return list(_csv.DictReader(fh))

    def np_paths(A, x, y):
        """Independent path counts by length from the generator's adjacency (matrix powers)."""
        n = A.shape[0]
        M, out = _np.eye(n, dtype=_np.int64), []
        for _ in range(n):
            out.append(int(M[x, y]))
            M = M @ A
        return out

    # --- O1: z_y + S * delta reproduces every answer, from tokens alone ---------
    n_tot, n_bad, cfgs = 0, 0, []
    for ew in ("unit", "shown"):
        for N, E, hide in ((6, 6, False), (12, 24, False), (12, 24, True), (20, 40, False)):
            w = T.SCMWorld(N, 5, E, edge_weights=ew, hide_order=hide)
            b = w.sample(_np.random.default_rng(11), 1500)
            ps = w.path_stats(b)
            n_tot += 1500
            n_bad += int((ps["exact"] != b["answer"]).sum()) + int((ps["hop"] != b["hop"]).sum())
            cfgs.append(f"{ew}/N{N}{'/hidden-order' if hide else ''}")
    record("O", "O1_path_sum_identity_reproduces_every_answer", n_bad == 0,
           f"{n_bad} mismatches (answer or shortest path) in {n_tot} examples over {len(cfgs)} worlds",
           "0", "answer = z_y + S(x->y) * (v - z_x) mod K, S = path count under unit weights; "
           "computed from the model-input tokens in label space; " + ", ".join(cfgs))

    # --- O2: token-derived P, L, P_{<=k} equal an independent computation --------
    w = T.SCMWorld(12, 5, 24, edge_weights="unit")
    b = w.sample(_np.random.default_rng(12), 800)
    ps = w.path_stats(b)
    A = b["A"].numpy().astype(_np.int64)
    bad, n_multi = 0, 0
    for e in range(800):
        bl = np_paths(A[e], int(b["do_node"][e]), int(b["query"][e]))
        nz = [l for l, c in enumerate(bl) if c]
        P, L = sum(bl), (max(nz) if nz else -1)
        zy = int(b["obs_values"][e, b["query"][e]])
        d = (int(b["do_value"][e]) - int(b["obs_values"][e, b["do_node"][e]])) % 5
        ref = (P, L, d, zy, (zy + (d if P else 0)) % 5, [sum(bl[:k + 1]) for k in range(1, T.PATH_K_MAX + 1)])
        got = (int(ps["P"][e]), int(ps["L"][e]), int(ps["delta"][e]), int(ps["copy"][e]), int(ps["single"][e]),
               ps["p_le"][e].tolist())
        bad += ref != got
        n_multi += P >= 2
    record("O", "O2_token_path_counts_equal_matrix_power_counts", bad == 0 and n_multi > 0,
           f"{bad} of 800 examples differ in (P, L, delta, copy, single shift, P<=k); {n_multi} have P >= 2",
           "0", "independent count from the generator's adjacency; N=12, unit")

    # --- O3: structure of the statistics -----------------------------------------
    st = T.SCMWorld.strata(b["hop"])
    self_ok = bool(((ps["P"] == 1) & (ps["L"] == 0) & (ps["single"] == b["answer"]))[st == 1].all())
    nd_ok = bool(((ps["P"] == 0) & (ps["L"] == -1) & (ps["single"] == ps["copy"]) & (ps["copy"] == b["answer"]))[st == 0].all())
    k_ok = True
    for k in range(1, T.PATH_K_MAX + 1):
        m = (ps["L"] >= 0) & (ps["L"] <= k)
        k_ok &= bool((ps["trunc"][m, k - 1] == b["answer"][m]).all()) and bool((ps["p_le"][m, k - 1] == ps["P"][m]).all())
    mono = bool((ps["p_le"][:, 1:] >= ps["p_le"][:, :-1]).all())
    record("O", "O3_self_nondescendant_and_truncation_structure", self_ok and nd_ok and k_ok and mono,
           f"self: P=1, L=0, single shift = answer: {self_ok}; non-descendant: P=0, L=-1, single shift = copy = answer: "
           f"{nd_ok}; paths<=k answer exact whenever k >= L: {k_ok}; P<=k non-decreasing in k: {mono}",
           "all True", "P counts the empty path, so one identity covers every stratum")

    # --- O4: nothing after the queried variable is read ---------------------------
    spec = w.token_spec()
    rng = _np.random.default_rng(13)
    same = True
    for e in range(200):
        full = b["input_ids"][e].tolist()
        base = T.path_stats(spec, w.model_input(b["input_ids"][e:e + 1]).tolist()[0])
        alt = list(full)
        for i in range(w.off_qry + 2, len(alt)):                 # everything after QRY VAR, incl. the answer
            alt[i] = int(rng.integers(0, w.vocab_size))
        same &= T.path_stats(spec, full) == base == T.path_stats(spec, alt)
    record("O", "O4_path_stats_read_nothing_after_the_query", same,
           "identical for the model input, the full sequence and 200 sequences with every later token randomised"
           if same else "statistics changed", "identical", "the statistics cannot carry the answer token")

    # --- O5: rows not columns; training-time evals ------------------------------
    V91_EVAL_FIELDS = ["step", "examples_seen", "arm", "seed", "lr", "train_vars", "eval_vars", "ood",
                       "edge_order", "hide_order", "n_loops", "train_loops", "train_rebalance", "train_strata",
                       "residual_init", "loop_embed", "n_slots", "pos_enc", "out_init", "toy_supervision",
                       "harness", "metric", "stratum", "n", "acc", "wilson_lo", "wilson_hi", "copy_baseline",
                       "chance", "tokens_per_example", "chain_tokens", "params", "flops_per_example",
                       "edge_weights", "oracle_ceiling"]
    runs = {}
    root = tempfile.mkdtemp()
    for arm in ("looped_clean", "dense_flops"):
        a = mk("unit", steps=6, eval_every=3, eval_multipath=True, multipath_per_stratum=8,
               ckpt_dir=os.path.join(root, arm, "checkpoints"), log_dir=os.path.join(root, arm, "logs"))
        with _ctx.redirect_stdout(_io.StringIO()):
            res = T.run_one(a, arm, 0, cpu)
        runs[arm] = (a, res, os.path.join(a.ckpt_dir, res["tag"] + "_latest.pt"),
                     os.path.join(a.log_dir, f"eval_{res['tag']}.csv"))
    a, res, ck, ev = runs["dense_flops"]
    er = read(ev)
    last = max(int(r["step"]) for r in er)
    fin = [r for r in er if int(r["step"]) == last and r["eval_vars"] == "6"]
    by = {(r["metric"], r["stratum"]): r for r in fin}
    metrics = sorted({r["metric"] for r in er})
    n_p = sum(int(by[("answer", p)]["n"]) for p in T.P_STRATA if ("answer", p) in by)
    ss_const = len({(r["eval_vars"], r["metric"], r["stratum"], r["acc"], r["n"]) for r in er
                    if r["metric"].startswith("single_shift")}) == \
        len({(r["eval_vars"], r["metric"], r["stratum"]) for r in er if r["metric"].startswith("single_shift")})
    record("O", "O5_p_strata_and_single_shift_are_rows_header_unchanged",
           T.EVAL_FIELDS == V91_EVAL_FIELDS and list(er[0]) == V91_EVAL_FIELDS
           and metrics == ["answer", "answer_multipath", "single_shift", "single_shift_multipath"]
           and n_p == int(by[("answer", "all")]["n"]) and by[("answer", "P=0")]["n"] == by[("answer", "nondesc")]["n"]
           and float(by[("single_shift", "nondesc")]["acc"]) == 1.0 and float(by[("single_shift", "self")]["acc"]) == 1.0
           and ss_const and not any(k in T.P_STRATA for k in res["steps_to_target"]) and "gate_copy" in res,
           f"header = v9.1 header: {list(er[0]) == V91_EVAL_FIELDS}; metrics {metrics}; P-strata n sum {n_p} = all "
           f"{by[('answer', 'all')]['n']}; n(P=0) = n(nondesc) = {by[('answer', 'P=0')]['n']}; single shift on "
           f"nondesc/self {by[('single_shift', 'nondesc')]['acc']}/{by[('single_shift', 'self')]['acc']}; "
           f"baseline rows constant across steps: {ss_const}",
           "v9.1 header; 4 metrics; counts consistent", "--eval-multipath training run on CPU; v9.2 appends to v9/v9.1 files")

    # --- O6: the single-shift baseline on the standard N=12 unit set -------------
    w12 = T.SCMWorld(12, 5, 24, vocab_vars=20, edge_weights="unit")
    es = T.StratifiedEvalSet(w12, n_per=200, seed=12345)
    A = es.data["A"].numpy().astype(_np.int64)
    hit = _np.zeros(es.n)
    for e in range(es.n):
        x, y = int(es.data["do_node"][e]), int(es.data["query"][e])
        P = sum(np_paths(A[e], x, y))
        zy = int(es.data["obs_values"][e, y])
        d = (int(es.data["do_value"][e]) - int(es.data["obs_values"][e, x])) % 5
        hit[e] = ((zy + (d if P else 0)) % 5) == int(es.data["answer"][e])
    ref = {nm: float(hit[(es.strat == i).numpy()].mean()) for i, nm in enumerate(es.names)}
    record("O", "O6_single_shift_baseline_on_the_standard_set",
           all(abs(ref[nm] - es.single_shift[nm]) < 1e-6 for nm in es.names)
           and 0.6 < es.single_shift["hop2"] < 0.9 and es.single_shift["nondesc"] == 1.0,
           "single shift " + "  ".join(f"{nm} {es.single_shift[nm]:.3f} (n={es.counts[nm]})" for nm in es.names)
           + f"; P strata {es.pcounts}", "equal to an independent computation from the generator's arrays",
           "N=12, unit, --eval-seed 12345: 'reachable, so shift once' already scores this without counting paths")

    # --- O7: the multi-path set ---------------------------------------------------
    mp = T.MultiPathEvalSet(w12)
    mp2 = T.MultiPathEvalSet(w12)
    det = all(torch.equal(mp.data[k], mp2.data[k]) for k in mp.data)
    overlap = len({tuple(r) for r in es.data["input_ids"].tolist()} & {tuple(r) for r in mp.data["input_ids"].tolist()})
    hops = {nm: mp.counts[nm] for nm in ("hop1", "hop2", "hop3plus")}
    record("O", "O7_multipath_set_400_per_hop_stratum_fixed_seed",
           min(hops.values()) >= 400 and mp.counts["nondesc"] == mp.counts["self"] == 0
           and int(mp.path["P"].min()) >= 2 and int(mp.path["hop"].min()) >= 1 and mp.oracle_ceiling_all == 1.0
           and det and overlap == 0 and T.MULTIPATH_SEED != 12345
           and max(mp.single_shift[nm] for nm in hops) < 0.35,
           f"{mp.n} examples, {hops} ({mp.draws:,} draws, seed {T.MULTIPATH_SEED}); P min {int(mp.path['P'].min())}, "
           f"max {int(mp.path['P'].max())}; oracle {mp.oracle_ceiling_all:.3f}; single shift "
           + "  ".join(f"{nm} {mp.single_shift[nm]:.3f}" for nm in hops)
           + f"; rebuilt identically: {det}; examples shared with the standard set: {overlap}",
           ">= 400 each, P >= 2, oracle 1.0, deterministic, disjoint", "N=12, unit weights")

    # --- O8: --rescore reproduces the run's final eval and writes nothing to the run
    def sha(p):
        with open(p, "rb") as fh:
            return _hl.sha256(fh.read()).hexdigest()

    def tree(d):
        return sorted((os.path.relpath(os.path.join(r_, f), d), os.path.getsize(os.path.join(r_, f)))
                      for r_, _, fs in os.walk(d) for f in fs)
    outs, ok_all, detail = {}, True, []
    for arm, (a, res, ck, ev) in runs.items():
        before = (sha(ck), tree(a.ckpt_dir), tree(a.log_dir))
        buf = _io.StringIO()
        with _ctx.redirect_stdout(buf):
            summ = T.rescore_checkpoint(ck, cpu, {"eval_vars": [4, 8], "multipath_per_stratum": 12})
        out = os.path.join(root, arm, f"rescore_{T.HARNESS_VERSION}")
        outs[arm] = (summ, out, buf.getvalue())
        untouched = before == (sha(ck), tree(a.ckpt_dir), tree(a.log_dir))
        run_rows = read(ev)
        last = max(int(r["step"]) for r in run_rows)
        key = lambda r: (r["eval_vars"], r["n_loops"], r["metric"], r["stratum"])
        rs = {key(r): r for r in read(os.path.join(out, f"eval_{res['tag']}.csv"))}
        fin = [r for r in run_rows if int(r["step"]) == last and not r["metric"].endswith("_multipath")]
        repro = all(key(r) in rs and all(r[c] == rs[key(r)][c] for c in
                                         ("n", "acc", "wilson_lo", "wilson_hi", "copy_baseline", "oracle_ceiling",
                                          "step", "examples_seen")) for r in fin)
        ex = read(os.path.join(out, f"examples_{res['tag']}.csv"))
        n_sets = sum(v["n"] for v in summ["sets"].values())
        std6 = [r for r in ex if r["set"] == "standard" and r["eval_vars"] == "6"]
        nl = str(a.r) if arm == "looped_clean" else ""
        per_ex = all(abs(sum(int(r["correct"]) for r in std6 if r["hop_stratum"] == s) /
                         max(1, sum(r["hop_stratum"] == s for r in std6)) - float(rs[("6", nl, "answer", s)]["acc"])) < 5e-5
                     for s in T.SCMWorld.stratum_names() if ("6", nl, "answer", s) in rs)
        cols = {"hop", "P", "L", "delta", "model_answer", "single_shift_answer", "copy_answer", "correct"} <= set(ex[0])
        files = set(os.listdir(out))
        want = {f"eval_{res['tag']}.csv", f"examples_{res['tag']}.csv", f"cells_{res['tag']}.csv",
                f"rescore_{res['tag']}.json", "results_toy.md"}
        rc_ = summ["run_eval_check"]
        self_check = rc_["status"] == "compared" and rc_["rows_compared"] > 0 \
            and rc_["rows_identical"] == rc_["rows_compared"] and not rc_["differences"]
        ok = untouched and repro and len(ex) == n_sets and per_ex and cols and want <= files and self_check \
            and summ["causal_probe_dlogit"] == 0.0 and os.path.dirname(out) == os.path.join(root, arm)
        ok_all &= ok
        detail.append(f"{arm}: {len(fin)} final-eval rows reproduced: {repro}; run directory and checkpoint "
                      f"untouched: {untouched}; {len(ex)} per-example rows = set sizes: {len(ex) == n_sets}; "
                      f"per-example 'correct' matches the eval rows: {per_ex}; --rescore's own check against "
                      f"the run log: {rc_.get('rows_identical')} of {rc_.get('rows_compared')} rows")
    record("O", "O8_rescore_reproduces_the_final_eval_and_trains_nothing", ok_all, " | ".join(detail),
           "reproduced; untouched; consistent", "default output directory = beside checkpoints/; CPU, tiny preset")

    # --- O9: per-pass readout ------------------------------------------------------
    summ, out, log = outs["looped_clean"]
    a, res, ck, ev = runs["looped_clean"]
    pa = read(os.path.join(out, f"passes_{res['tag']}.csv"))
    chk = summ["readout_checks"]
    targets = sorted({r["target"] for r in pa})
    mf = [r for r in pa if r["model"] == "checkpoint" and r["target"] == "model_final" and r["stratum"] == "all"
          and int(r["pass"]) == a.r]
    world = T.SCMWorld(a.toy_vars, a.toy_values, a.toy_max_edges, vocab_vars=8, edge_weights="unit")
    cfg = T.build_config(a, world, max_seq_len=T.SCMWorld(8, 5, 8, vocab_vars=8, edge_weights="unit").seq_len)
    torch.manual_seed(3)
    m, _ = T.build_model("looped_clean", cfg, a, cpu)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn(p.shape) * max(float(p.std()) if p.numel() > 1 else 0.0, 0.02))
    m.eval()
    ids = world.sample(_np.random.default_rng(4), 3)["input_ids"]
    x = world.model_input(ids)
    cue = torch.full((3,), x.shape[1] - 1)
    with torch.no_grad():
        o0 = m(x, n_steps=a.r)
        o1 = m(x, n_steps=a.r, pass_readout_pos=cue)
        d_same = float((o0["logits"] - o1["logits"]).abs().max())
        d_last = float((o1["pass_logits"][-1] - o1["logits"][torch.arange(3), cue]).abs().max())
        d_trunc = float((o1["pass_logits"][0] - m(x, n_steps=1)["logits"][torch.arange(3), cue]).abs().max())
        worst = 0.0
        for p_ in range(x.shape[1] - 1):                        # causality of every pass's readout
            alt = x.clone()
            alt[:, p_ + 1:] = torch.from_numpy(_np.random.default_rng(p_).integers(0, world.vocab_size, size=(3, x.shape[1] - p_ - 1)))
            pos = torch.full((3,), p_)
            worst = max(worst, float((m(x, n_steps=a.r, pass_readout_pos=pos)["pass_logits"]
                                      - m(alt, n_steps=a.r, pass_readout_pos=pos)["pass_logits"]).abs().max()))
    record("O", "O9_per_pass_readout_is_the_model_at_the_last_pass_and_causal",
           all(v["last_pass_dlogit"] <= T.READOUT_STRICT_BOUND and v["passed"]
               and v["last_pass_equals_model_answer"] == 1.0 and v["model_answer_matches_eval"]
               for v in chk.values()) and summ["controls_passed"] and summ["control_failures"] == []
           and sorted({r["model"] for r in pa}) == ["checkpoint", "untrained"]
           and sorted({int(r["pass"]) for r in pa}) == list(range(1, a.r + 1))
           and {f"paths_le_{k}" for k in range(1, 7)} | {"answer", "single_shift", "copy", "model_final"} == set(targets)
           and bool(mf) and d_same == 0.0 and d_last <= 1e-5 and d_trunc > 1e-4 and worst == 0.0
           and "untrained_readout_last_pass" in read(os.path.join(out, f"examples_{res['tag']}.csv"))[0],
           f"last-pass readout logits - model logits {max(v['last_pass_dlogit'] for v in chk.values()):.1e} on "
           f"{len(chk)} sets ({d_last:.1e} on noise-perturbed weights; strict bound {T.READOUT_STRICT_BOUND:g}, "
           f"strict fp32 against a separate eager forward); last-pass readout = model answer on "
           f"{min(v['last_pass_equals_model_answer'] for v in chk.values()):.4f}; "
           f"requesting the readout changes the logits by {d_same:.1e}; pass-1 readout vs a 1-pass run differ by "
           f"{d_trunc:.2e} (1/R against 1/1 branch scale); max |d pass-logit| at <= p after perturbing tokens > p: "
           f"{worst:.1e}; models {sorted({r['model'] for r in pa})}; {len(targets)} targets",
           "<= bound; 0.0; > 0; 0.0", "coda + final norm + head on the state after each pass of the R-pass forward; "
           "untrained-model control rows present (its values are a measurement, not an invariant)")

    # --- O10: world-size bounds of a rescore ---------------------------------------
    ex = read(os.path.join(out, f"examples_{res['tag']}.csv"))
    n4 = [r for r in ex if r["eval_vars"] == "4"]
    msg = ""
    try:
        with _ctx.redirect_stdout(_io.StringIO()):
            T.rescore_checkpoint(ck, cpu, {"eval_vars": [10]}, out_dir=tempfile.mkdtemp())
    except SystemExit as e:
        msg = str(e)
    record("O", "O10_smaller_world_rescored_larger_than_vocabulary_refused",
           len(n4) >= 5 * 8 and max(max(int(r["x"]), int(r["y"])) for r in n4) < 4
           and summ["vocab_vars"] == 8 and summ["eval_sizes"] == [4, 6, 8] and "vocabulary" in msg,
           f"N=4 world rescored with a model trained at N=6 (vocabulary for 8): {len(n4)} examples, largest "
           f"variable index {max(max(int(r['x']), int(r['y'])) for r in n4)}; N=10: {(msg[:60] + '...') if msg else 'accepted'}",
           "N=4 scored; N=10 SystemExit", "--eval-vars 8 on a model trained at 12 is this case: no unseen token, "
           "every offset moved")

    # --- O11: only the eval options are read from the command line ------------------
    e0 = T.explicit_cli([])
    e1 = T.explicit_cli(["--rescore", "x.pt", "--eval-vars", "8", "--no-untrained-control"])
    od = tempfile.mkdtemp()
    buf = _io.StringIO()
    with _ctx.redirect_stdout(buf):
        rc = T.main(["--rescore", ck, "--rescore-out", od, "--toy-values", "7", "--preset", "small",
                     "--multipath-per-stratum", "0", "--no-untrained-control"])
    sj = json.loads(open(os.path.join(od, f"rescore_{res['tag']}.json"), encoding="utf-8").read())
    pa2 = read(os.path.join(od, f"passes_{res['tag']}.csv"))
    ev2 = read(os.path.join(od, f"eval_{res['tag']}.csv"))
    record("O", "O11_rescore_takes_the_model_from_the_checkpoint",
           e0 == {} and e1 == {"rescore": ["x.pt"], "eval_vars": [8], "no_untrained_control": True} and rc == 0
           and sj["ignored_command_line_options"] == ["preset", "toy_values"] and sj["params"] == res["params"]
           and sj["eval_sizes"] == [6, 8] and {r["model"] for r in pa2} == {"checkpoint"}
           and not any(r["metric"].endswith("_multipath") for r in ev2) and sj["untrained_control"] is False,
           f"explicit options of an empty command line: {e0}; --toy-values 7 --preset small ignored: "
           f"{sj['ignored_command_line_options']}; params {sj['params']:,} = the run's; default sizes "
           f"{sj['eval_sizes']} = the run's; exit {rc}",
           "ignored; identical model", "main(['--rescore', ...]) path; --multipath-per-stratum 0 and "
           "--no-untrained-control honoured")

    # --- O12: guards and report -------------------------------------------------------
    rp = open(os.path.join(out, "results_toy.md"), encoding="utf-8").read()
    orig_probe = T.causality_probe
    T.causality_probe = lambda *a_, **k_: {"max_dlogit": 0.3, "max_dhalt": 0.0, "causal": False, "seq_len": 0,
                                           "has_moe": False, "max_dlogit_sparse_moe": 0.0}
    m_c, od_c = "", tempfile.mkdtemp()
    buf_c = _io.StringIO()
    try:
        with _ctx.redirect_stdout(buf_c):
            T.rescore_checkpoint(ck, cpu, {"multipath_per_stratum": 0}, out_dir=od_c)
    except SystemExit as e:
        m_c = str(e)
    finally:
        T.causality_probe = orig_probe
    tg = res["tag"]
    files_c = set(os.listdir(od_c))
    sj_c = json.loads(open(os.path.join(od_c, f"rescore_{tg}.json"), encoding="utf-8").read()) \
        if f"rescore_{tg}.json" in files_c else {}
    written_c = {f"eval_{tg}.csv", f"examples_{tg}.csv", f"cells_{tg}.csv", f"passes_{tg}.csv",
                 f"rescore_{tg}.json", "results_toy.md"} <= files_c
    st = torch.load(ck, map_location="cpu", weights_only=False)
    st["args"].pop("harness_version", None)
    old = os.path.join(tempfile.mkdtemp(), "old_latest.pt")
    torch.save(st, old)
    m_l = ""
    try:
        with _ctx.redirect_stdout(_io.StringIO()):
            T.rescore_checkpoint(old, cpu, {}, out_dir=tempfile.mkdtemp())
    except SystemExit as e:
        m_l = str(e)
    record("O", "O12_rescore_guards_and_report",
           "[causal]" in m_c and written_c and sj_c.get("controls_passed") is False
           and any("[causal]" in f_ for f_ in sj_c.get("control_failures", []))
           and "WARNING: rescore control failed: [causal]" in buf_c.getvalue()
           and "pre-v8" in m_l and "| single shift |" in rp and "**answer_multipath**" in rp
           and "**single_shift" not in rp and "| copy baseline |" in rp and "| oracle ceiling |" in rp,
           f"non-causal model failed: {'[causal]' in m_c} after every file was written: {written_c}, failure in the JSON: "
           f"{sj_c.get('control_failures', [''])[0].split(' ')[0]!r}; pre-v8 checkpoint refused: {'pre-v8' in m_l}; "
           f"report has single-shift row: {'| single shift |' in rp}, "
           f"multi-path table: {'**answer_multipath**' in rp}, no baseline-only table: {'**single_shift' not in rp}",
           "written then failed, refused, True, True, True",
           "v9.2.1: the causality probe still fails the rescore, but only after the files are written; "
           "a pre-v8 checkpoint is refused before scoring")

    # --- O13: readout control tiers; files first, non-zero exit after (v9.2.1) ------------------
    rc_t = T.readout_control
    tiers = [rc_t(0.0, 0.0)[0], rc_t(1e-4, 0.0)[0], rc_t(2.8e-3, 1.0)[0], rc_t(2.8e-3, 0.999)[0],
             rc_t(1e-2, 1.0)[0], rc_t(1.1e-2, 1.0)[0]]
    flags0 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    with T.strict_fp32(cpu):
        inside = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    after = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags0
    # (a) relaxed tier: strict bound forced below the measured gap -> pass on the relaxed rule
    sb, rb = T.READOUT_STRICT_BOUND, T.READOUT_RELAXED_BOUND
    ck_d = runs["dense_flops"][2]
    tg_d = runs["dense_flops"][1]["tag"]
    base_args = ["--multipath-per-stratum", "0", "--no-untrained-control"]
    try:
        T.READOUT_STRICT_BOUND = -1.0
        od_r = tempfile.mkdtemp()
        with _ctx.redirect_stdout(_io.StringIO()):
            rc_r = T.main(["--rescore", ck, "--rescore-out", od_r] + base_args)
        sj_r = json.loads(open(os.path.join(od_r, f"rescore_{tg}.json"), encoding="utf-8").read())
        # (b) both bounds forced below: the control fails; both checkpoints are still rescored
        T.READOUT_RELAXED_BOUND = -1.0
        od_f = tempfile.mkdtemp()
        buf_f = _io.StringIO()
        with _ctx.redirect_stdout(buf_f):
            rc_f = T.main(["--rescore", ck, ck_d, "--rescore-out", od_f] + base_args)
    finally:
        T.READOUT_STRICT_BOUND, T.READOUT_RELAXED_BOUND = sb, rb
    files_f = set(os.listdir(od_f))
    sj_f = json.loads(open(os.path.join(od_f, f"rescore_{tg}.json"), encoding="utf-8").read())
    sj_fd = json.loads(open(os.path.join(od_f, f"rescore_{tg_d}.json"), encoding="utf-8").read())
    want_f = {f"{p_}_{tg}.{e_}" for p_, e_ in (("eval", "csv"), ("examples", "csv"), ("cells", "csv"),
                                                ("passes", "csv"), ("rescore", "json"))} | \
             {f"{p_}_{tg_d}.{e_}" for p_, e_ in (("eval", "csv"), ("examples", "csv"), ("cells", "csv"),
                                                  ("rescore", "json"))} | {"results_toy.md"}
    log_f = buf_f.getvalue()
    relaxed_ok = rc_r == 0 and sj_r["controls_passed"] and all(
        v["verdict"].startswith("pass (relaxed)") for v in sj_r["readout_checks"].values())
    fail_ok = rc_f == T.RESCORE_CONTROL_EXIT == 4 and want_f <= files_f and sj_f["controls_passed"] is False \
        and all(f_.startswith("[readout]") for f_ in sj_f["control_failures"]) and sj_f["control_failures"] \
        and sj_fd["controls_passed"] is True and "WARNING: rescore control failed: [readout]" in log_f \
        and log_f.index("WARNING: rescore control failed") > log_f.index(f"[rescore] wrote")
    record("O", "O13_readout_control_tiers_and_files_before_failure",
           tiers == [True, True, True, False, True, False] and inside == (False, False) and after == (True, True)
           and relaxed_ok and fail_ok,
           f"tiers (0,-) (1e-4,-) (2.8e-3,1.0) (2.8e-3,0.999) (1e-2,1.0) (1.1e-2,1.0): {tiers}; strict_fp32 sets TF32 "
           f"{inside} and restores {after}; strict bound forced below the gap: exit {rc_r}, verdicts "
           f"{sorted({v['verdict'][:14] for v in sj_r['readout_checks'].values()})}; both bounds forced below: exit "
           f"{rc_f}, {len(want_f & files_f)} of {len(want_f)} files written for both checkpoints, "
           f"{len(sj_f['control_failures'])} failures in the looped JSON, dense JSON passed: {sj_fd['controls_passed']}; "
           f"WARNING after the files: {fail_ok}",
           "T T T F T F; (False, False); restored; 0 relaxed; 4, all files, failures recorded",
           "strict <= 1e-4; relaxed <= 1e-2 only with last-pass = model answer on 1.0; controls never stop a "
           "rescore before its files exist")

def test_key_memory():
    """Section P (v9.3). looped_clean_sum / looped_clean_mean = looped_clean +
    one KeyMemory; the two differ in one line (the normalised read). Checked:
    gamma = 0 gives looped_clean's logits exactly (also on noise-perturbed
    weights); shared parameters and the global RNG stream are bit-identical
    to looped_clean's under the same seed and the initial function is
    looped_clean's under --out-init zero; the module computes the D2 formula
    (independent float64 recurrence); the sum read counts duplicate writes and
    the mean read does not; the memory is causal and the probe detects an
    unmasked one; gradient reaches W_o from zero init; the budget against
    looped_clean is printed; --args-from reproduces a run's flags (same step-0
    loss as the source run); --rescore works on both arms with the L-strata
    cells and headline cells."""
    print("\nP. key-addressed memory arms looped_clean_sum / looped_clean_mean (v9.3)")
    import contextlib as _ctx
    import csv as _csv
    import inspect as _inspect
    import io as _io
    import tempfile
    import numpy as _np
    import train as T
    cpu = torch.device("cpu")
    MEM = ("looped_clean_sum", "looped_clean_mean")

    def mk(ew="unit", oi="zero", **kw):
        a = T.build_parser().parse_args(["--task", "toy", "--preset", "tiny", "--edge-weights", ew, "--out-init", oi])
        T.apply_smoke_defaults(a)
        a.harness_version = T.HARNESS_VERSION
        a.r = a.r or 2
        a._lr_in_tag = False
        for k, v in kw.items():
            setattr(a, k, v)
        return a

    def setup(a):
        w = T.SCMWorld(a.toy_vars, a.toy_values, a.toy_max_edges, vocab_vars=max([a.toy_vars] + list(a.eval_vars)),
                       edge_weights=a.edge_weights)
        return w, T.build_config(a, w, max_seq_len=w.seq_len)

    def build(arm, a, cfg, seed=0):
        T.seed_everything(seed)
        m, meta = T.build_model(arm, cfg, a, cpu)
        return m.eval(), meta, torch.get_rng_state().clone()

    def read(path):
        with open(path, newline="", encoding="utf-8") as fh:
            return list(_csv.DictReader(fh))

    # --- P1 / P2: gamma = 0, shared parameters, RNG, initial function -------------------
    p1, p2, d1, d2 = True, True, [], []
    for ew in ("unit", "shown"):
        for oi in ("zero", "scaled"):
            a = mk(ew, oi)
            w, cfg = setup(a)
            ids = w.sample(_np.random.default_rng(5), 4)["input_ids"]
            base, bmeta, brng = build("looped_clean", a, cfg)
            with torch.no_grad():
                lg0 = base(ids, n_steps=a.r)["logits"]
            for arm in MEM:
                m, meta, rng = build(arm, a, cfg)
                sd0, sd = base.state_dict(), m.state_dict()
                shared = set(sd0) == {k for k in sd if not k.startswith("memory.")} and \
                    all(torch.equal(sd0[k], sd[k]) for k in sd0)
                with torch.no_grad():
                    d_init = float((m(ids, n_steps=a.r)["logits"] - lg0).abs().max())
                    m.close_memory_()
                    d_closed = float((m(ids, n_steps=a.r)["logits"] - lg0).abs().max())
                # noise-perturbed weights (memory included), then the gate closed: still looped_clean's
                m2, _, _ = build(arm, a, cfg)
                g = torch.Generator().manual_seed(11)
                with torch.no_grad():
                    for p_ in m2.parameters():
                        p_.add_(torch.randn(p_.shape, generator=g) * 0.05)
                    twin, _, _ = build("looped_clean", a, cfg)
                    twin.load_state_dict({k: v for k, v in m2.state_dict().items() if not k.startswith("memory.")})
                    d_open_noise = float((m2(ids, n_steps=a.r)["logits"] - twin(ids, n_steps=a.r)["logits"]).abs().max())
                    m2.close_memory_()
                    d_closed_noise = float((m2(ids, n_steps=a.r)["logits"] - twin(ids, n_steps=a.r)["logits"]).abs().max())
                ok1 = d_closed == 0.0 and d_closed_noise == 0.0 and d_open_noise > 1e-4
                ok2 = shared and torch.equal(rng, brng) and ((d_init == 0.0) if oi == "zero" else (d_init > 1e-4))
                p1 &= ok1
                p2 &= ok2
                d1.append(f"{ew}/{oi}/{arm[13:]}: closed {d_closed:.1e}, noisy closed {d_closed_noise:.1e} "
                          f"(open {d_open_noise:.2f})")
                d2.append(f"{ew}/{oi}/{arm[13:]}: shared {shared}, rng {torch.equal(rng, brng)}, init diff {d_init:.2g}")
            ms, _, _ = build("looped_clean_sum", a, cfg)
            mm, _, _ = build("looped_clean_mean", a, cfg)
            same_mem = all(torch.equal(ms.state_dict()[k], mm.state_dict()[k]) for k in ms.state_dict())
            p2 &= same_mem
    record("P", "P1_gamma_zero_reproduces_looped_clean_logits_exactly", p1, "; ".join(d1),
           "0.0 (required <= 1e-5)", "close_memory_() sets gamma = 0; also on noise-perturbed weights (memory and "
           "shared), against looped_clean with the same shared weights")
    record("P", "P2_shared_parameters_rng_and_initial_function_are_looped_clean", p2, "; ".join(d2),
           "bit-identical; zero init: 0.0; scaled: differs",
           "memory drawn from a private generator; W_o = 0 under --out-init zero; sum and mean draw identical "
           "memory weights")

    # --- P3: the module computes the D2 formula; the arms differ in one line -----------
    torch.manual_seed(7)
    D, Tn = 24, 9
    mem_s = T.KeyMemory(D, 6, 5, normalise=False)
    mem_m = T.KeyMemory(D, 6, 5, normalise=True)
    mem_m.load_state_dict(mem_s.state_dict())
    with torch.no_grad():
        for p_ in mem_s.parameters():
            p_.add_(torch.randn(p_.shape) * 0.3)
        mem_m.load_state_dict(mem_s.state_dict())
        h = torch.randn(2, Tn, D)
        out_s, o_s = mem_s(h)
        out_m, o_m = mem_m(h)
        hd = h.double()
        beta = torch.sigmoid(hd @ mem_s.w_beta.weight.double().T + mem_s.w_beta.bias.double())[..., 0]
        k = torch.nn.functional.normalize(hd @ mem_s.w_k.weight.double().T, dim=-1)
        q = torch.nn.functional.normalize(hd @ mem_s.w_q.weight.double().T, dim=-1)
        v = hd @ mem_s.w_v.weight.double().T
        ref_s, ref_m = torch.zeros(2, Tn, 5, dtype=torch.float64), torch.zeros(2, Tn, 5, dtype=torch.float64)
        for b_ in range(2):
            Fm = torch.zeros(5, 6, dtype=torch.float64)
            Z = None
            for t_ in range(Tn):
                Fm = Fm + beta[b_, t_] * torch.outer(v[b_, t_], k[b_, t_])          # F_t = sum_{j<=t} beta v k^T
                ref_s[b_, t_] = Fm @ q[b_, t_]
                z = sum(beta[b_, j] * (k[b_, j] @ q[b_, t_]).abs() for j in range(t_ + 1))
                ref_m[b_, t_] = ref_s[b_, t_] / (mem_s.eps + z)
        ref_out = hd + mem_s.gamma.double() * (ref_s @ mem_s.w_o.weight.double().T)
    e_s = float((o_s.double() - ref_s).abs().max() / ref_s.abs().max())
    e_m = float((o_m.double() - ref_m).abs().max() / ref_m.abs().max())
    e_out = float((out_s.double() - ref_out).abs().max())
    src = _inspect.getsource(T.KeyMemory.forward).split("\n")
    norm_lines = [l_ for l_ in src if "self.normalise" in l_]
    build_lines = [l_ for l_ in _inspect.getsource(T.build_model).split("\n") if "MEMORY_ARMS[arm]" in l_ and "normalise" in l_]
    record("P", "P3_memory_is_the_D2_formula_and_the_arms_differ_in_one_line",
           e_s < 1e-5 and e_m < 1e-5 and e_out < 1e-5 and len(norm_lines) == 1 and len(build_lines) == 1
           and T.MEMORY_ARMS == {"looped_clean_sum": False, "looped_clean_mean": True}
           and (T.MEM_DK, T.MEM_DV) == (32, 64),
           f"rel. error vs float64 recurrence F_t = sum beta v k^T, o = F q: sum {e_s:.1e}, mean {e_m:.1e}, "
           f"output {e_out:.1e}; lines of KeyMemory.forward reading the flag: {len(norm_lines)} "
           f"({norm_lines[0].strip()[:60]}...); d_k, d_v = {T.MEM_DK}, {T.MEM_DV}",
           "< 1e-5; 1 line", "the reference is an explicit loop over t in float64 with the cumulative outer "
           "product; the mean read divides by eps + sum_{j<=t} beta_j |k_j . q_t|")

    # --- P4: the sum read counts duplicate writes, the mean read does not ---------------
    x = torch.randn(1, 1, D)
    rs, rm = [], []
    with torch.no_grad():
        for n_ in range(1, 6):
            hh = x.repeat(1, n_, 1)                                   # n identical writes, query at the last
            rs.append(mem_s(hh)[1][0, -1])
            rm.append(mem_m(hh)[1][0, -1])
    lin = max(float((rs[n_ - 1] - n_ * rs[0]).abs().max() / rs[0].abs().max()) for n_ in range(1, 6))
    flat = max(float((rm[n_ - 1] - rm[0]).abs().max() / rm[0].abs().max()) for n_ in range(1, 6))
    record("P", "P4_sum_read_counts_writes_mean_read_does_not", lin < 1e-5 and flat < 1e-5,
           f"n identical writes, n = 1..5: sum read / (n x single) - 1 max {lin:.1e}; mean read change {flat:.1e}",
           "sum linear in n; mean constant", "the property D2 tests: a normalised read is count-blind")

    # --- P5: causal module; the probe detects an unmasked memory -----------------------
    with torch.no_grad():
        worst = 0.0
        for p_ in range(Tn - 1):
            h2 = h.clone()
            h2[:, p_ + 1:] = torch.randn(2, Tn - p_ - 1, D) * 3
            for mm_ in (mem_s, mem_m):
                worst = max(worst, float((mm_(h)[0][:, :p_ + 1] - mm_(h2)[0][:, :p_ + 1]).abs().max()))
    a = mk("unit")
    w, cfg = setup(a)
    leaks = {}
    orig_fwd = T.KeyMemory.forward

    def unmasked(self, hh):                                          # the same read over ALL positions
        beta = torch.sigmoid(self.w_beta(hh)).transpose(1, 2)
        k_ = torch.nn.functional.normalize(self.w_k(hh), dim=-1)
        q_ = torch.nn.functional.normalize(self.w_q(hh), dim=-1)
        S = (q_ @ k_.transpose(1, 2)) * beta
        o = S @ self.w_v(hh)
        o = o / (self.eps + S.abs().sum(-1, keepdim=True)) if self.normalise else o
        return hh + self.gamma * self.w_o(o), o
    T.KeyMemory.forward = unmasked
    try:
        for arm in MEM:
            T.seed_everything(0)
            m, _ = T.build_model(arm, cfg, a, cpu)
            leaks[arm] = T.causality_probe(m, arm, w, "toy", cfg, a, None, n=3, seed=1,
                                           positions=list(range(w.seq_len - 1)))["max_dlogit"]
    finally:
        T.KeyMemory.forward = orig_fwd
    record("P", "P5_memory_causal_and_unmasked_memory_detected",
           worst == 0.0 and all(v_ > 0.0 for v_ in leaks.values()),
           f"module: max |d out| at <= p after perturbing h > p: {worst:.1e}; the arm's causality probe on an "
           f"unmasked memory: " + ", ".join(f"{k_[13:]} {v_:.2e}" for k_, v_ in leaks.items()),
           "0.0; > 0 (leak detected)", "section L probes both arms on toy (shown, hidden format, unit), maze, sudoku "
           "and arith; this is the negative control that the probe has power on these arms")

    # --- P6: gradient reaches the memory from zero init -------------------------------------
    a = mk("unit")
    w, cfg = setup(a)
    gnorm = {}
    for arm in MEM:
        m, _, _ = build(arm, a, cfg)
        m.train()
        bt = w.sample(_np.random.default_rng(2), 8)["input_ids"]
        out = m(bt, n_steps=a.r)
        m.loss(out, bt)["total"].backward()
        gnorm[arm] = (float(m.memory.w_o.weight.grad.abs().max()), float(m.memory.w_o.weight.detach().abs().max()),
                      float(out["mem_gamma"]), len(out["mem_write_rms"]))
    record("P", "P6_gradient_reaches_W_o_from_zero_init",
           all(g_ > 0.0 and w0 == 0.0 and gm == 1.0 and nv == a.r for g_, w0, gm, nv in gnorm.values()),
           "; ".join(f"{k_[13:]}: max |grad W_o| {v_[0]:.2e}, max |W_o| {v_[1]}, gamma {v_[2]}, visits {v_[3]}"
                     for k_, v_ in gnorm.items()),
           "> 0 with W_o = 0; gamma 1; R visits", "gamma starts at 1 so W_o is not stuck at its zero init")

    # --- P7 / P8: a source run, then both memory arms with --args-from ------------------------
    root = tempfile.mkdtemp()
    src_a = mk("unit", steps=6, eval_every=3, eval_multipath=True, multipath_per_stratum=8,
               ckpt_dir=os.path.join(root, "src", "checkpoints"), log_dir=os.path.join(root, "src", "logs"))
    with _ctx.redirect_stdout(_io.StringIO()):
        src_res = T.run_one(src_a, "looped_clean", 0, cpu)
    src_ck = os.path.join(src_a.ckpt_dir, src_res["tag"] + "_latest.pt")
    saved = torch.load(src_ck, map_location="cpu", weights_only=False)["args"]
    logs, recs = {}, {}
    for arm in MEM:
        d_ = os.path.join(root, arm[13:])
        buf = _io.StringIO()
        with _ctx.redirect_stdout(buf):
            rc = T.main(["--args-from", src_ck, "--arms", arm, "--seeds", "0",
                         "--ckpt-dir", os.path.join(d_, "checkpoints"), "--log-dir", os.path.join(d_, "logs")])
        logs[arm] = (rc, buf.getvalue(), d_)
    a_chk = T.build_parser().parse_args([])
    with _ctx.redirect_stdout(_io.StringIO()):
        rec = T.apply_args_from(a_chk, {"lr": 1e-3}, src_ck)
    skip_ok = all(k_ not in rec["taken"] for k_ in T.ARGS_FROM_SKIP) and rec["explicit_on_command_line"] == {"lr": 1e-3}
    taken_ok = all(getattr(a_chk, k_) == saved[k_] for k_ in rec["taken"]) and len(rec["taken"]) > 50 \
        and a_chk.steps == 6 and a_chk.edge_weights == "unit" and a_chk.preset == "tiny"
    src_rows = read(os.path.join(src_a.log_dir, f"{src_res['tag']}.csv"))
    loss0 = {"looped_clean": src_rows[0]["loss_total"]}
    budget_ok, b_detail = True, []
    tags = {}
    for arm, (rc, log, d_) in logs.items():
        cks_ = sorted(f_ for f_ in os.listdir(os.path.join(d_, "checkpoints")) if f_.endswith("_latest.pt"))
        tag = tags[arm] = cks_[0][:-len("_latest.pt")] if len(cks_) == 1 else "?"
        rows_ = read(os.path.join(d_, "logs", f"{tag}.csv"))
        loss0[arm] = rows_[0]["loss_total"]
        vs = [l_ for l_ in log.split("\n") if "vs looped_clean: params" in l_]
        m_, _, _ = build(arm, mk("unit"), setup(mk("unit"))[1])
        n_mem = sum(p_.numel() for p_ in m_.memory.parameters())
        Dm = m_.cfg.d_model
        expect = Dm * 1 + 1 + Dm * T.MEM_DK * 2 + Dm * T.MEM_DV + T.MEM_DV * Dm + 1
        budget_ok &= rc == 0 and len(vs) == 1 and f"(+{n_mem:,}," in vs[0] and n_mem == expect \
            and "[args-from]" in log and "looped_clean at the same R is the control" in vs[0]
        b_detail.append(f"{arm[13:]}: exit {rc}, memory {n_mem:,} params (formula {expect:,}); "
                        f"{vs[0].strip()[:150] if vs else 'no budget line'}")
    record("P", "P7_budget_against_looped_clean_printed", budget_ok, " | ".join(b_detail),
           "one 'vs looped_clean' line per run; memory params = D(1+2 d_k+d_v) + d_v D + 2",
           "real small-preset figures: verification/flops_v93.json")
    record("P", "P8_args_from_reproduces_the_run_flags", skip_ok and taken_ok and len(set(loss0.values())) == 1,
           f"{len(rec['taken'])} options taken; never taken: {sorted(T.ARGS_FROM_SKIP)[:4]}...; explicit --lr kept: "
           f"{skip_ok}; taken values equal the saved ones: {taken_ok}; step-0 loss: "
           + ", ".join(f"{k_} {v_}" for k_, v_ in loss0.items()),
           "taken = saved; skip list never taken; one step-0 loss",
           "zero-init memory + same seed + same flags => same first batch and same initial function, so the "
           "step-0 loss of a D2 run must equal the source run's: a launch check")

    # --- P9: --rescore on both memory arms -------------------------------------------------------
    ok9, det9 = True, []
    for arm, (rc, log, d_) in logs.items():
        tag = tags[arm]
        ck = os.path.join(d_, "checkpoints", f"{tag}_latest.pt")
        buf = _io.StringIO()
        with _ctx.redirect_stdout(buf):
            summ = T.rescore_checkpoint(ck, cpu, {"eval_vars": [4], "multipath_per_stratum": 12})
        out = os.path.join(d_, f"rescore_{T.HARNESS_VERSION}")
        files = set(os.listdir(out))
        want = {f"{p_}_{tag}.csv" for p_ in ("eval", "examples", "cells", "passes")} | {f"rescore_{tag}.json"}
        cells = read(os.path.join(out, f"cells_{tag}.csv"))
        ex = read(os.path.join(out, f"examples_{tag}.csv"))
        lrows = [c_ for c_ in cells if c_["set"] == "multipath" and c_["L_stratum"] != "all"
                 and c_["delta"] == "delta!=0"]

        def in_l(e_, ln):
            lv = int(e_["L"])
            return lv >= 5 if ln == "L>=5" else lv == int(ln[2:])
        cons = len(lrows) >= 2
        for c_ in lrows:
            sel = [e_ for e_ in ex if e_["set"] == "multipath" and in_l(e_, c_["L_stratum"]) and int(e_["delta"]) != 0]
            cons &= int(c_["n"]) == len(sel) and \
                abs(float(c_["acc"]) - sum(int(e_["correct"]) for e_ in sel) / len(sel)) < 5e-5
        hl = summ["headline_cells"].get("multipath_N6", {})
        for key_, (col, val) in {"P>=3,delta!=0": ("P", 3), "L>=5,delta!=0": ("L", 5)}.items():
            n_ex = sum(1 for e_ in ex if e_["set"] == "multipath" and int(e_[col]) >= val and int(e_["delta"]) != 0)
            cons &= hl.get(key_, {}).get("n", 0) == n_ex
        sel = lrows
        rc_ = summ["run_eval_check"]
        ok = want <= files and summ["controls_passed"] and all(v_["passed"] for v_ in summ["readout_checks"].values()) \
            and rc_["status"] == "compared" and rc_["rows_identical"] == rc_["rows_compared"] > 0 and cons \
            and "[cells] multipath N=6:" in buf.getvalue() and summ["arm"] == arm
        ok9 &= ok
        det9.append(f"{arm[13:]}: files {len(want & files)}/{len(want)}, controls passed {summ['controls_passed']}, "
                    f"own eval {rc_.get('rows_identical')}/{rc_.get('rows_compared')} rows, {len(lrows)} multipath "
                    f"L-strata cells (delta!=0) and the headline cells consistent with the per-example CSV: {cons}")
    record("P", "P9_rescore_works_on_the_memory_arms", ok9, " | ".join(det9),
           "all files; controls pass; own eval reproduced; L-strata cells consistent",
           "per-pass readout and --eval-loops need nothing new: the memory carries no state between passes")


# ===========================================================================
def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    cfg = carma_tiny()
    m = CarmaModel(cfg).eval()
    print(f"CARMA verification suite | config={cfg.name} "
          f"| params={sum(p.numel() for p in m.parameters()):,} | torch {torch.__version__}")

    test_shapes_and_finiteness(m, cfg)
    test_determinism(cfg)
    test_halting(m, cfg)
    test_causal(m, cfg)
    test_workspace(m, cfg)
    test_memory(cfg)
    test_moe(cfg)
    test_world_model(cfg)
    test_gradients(cfg)
    test_compute_decoupling(cfg)
    test_depth_extrapolation_and_init(cfg)
    test_causality_all_arms()
    test_identifiability()
    test_looped_clean_ws()
    test_path_scoring_and_rescore()
    test_key_memory()

    n_pass = sum(r["pass"] for r in RESULTS)
    print(f"\n{'='*70}\n{n_pass}/{len(RESULTS)} checks passed")

    meta = {"torch": torch.__version__, "python": platform.python_version(),
            "platform": platform.platform(), "config": cfg.name,
            "n_pass": n_pass, "n_total": len(RESULTS),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open("verification_results.json", "w") as fh:
        json.dump({"meta": meta, "results": RESULTS}, fh, indent=2)

    groups = {"A": "Shapes, dtypes, finiteness", "B": "Determinism",
              "C": "Halting distribution", "D": "Causal engine",
              "E": "Global workspace", "F": "Episodic memory",
              "G": "Mixture of experts", "H": "World model",
              "I": "Gradient flow", "J": "Compute/parameter decoupling",
              "K": "Depth extrapolation and initialisation",
              "L": "Causality of every arm on every task (v8; v9 adds sudoku, arith and both edge formats; "
                   "v9.1 adds looped_clean_ws)",
              "M": "Identifiability: a token-only oracle scores 1.0 on every stratum (v9)",
              "N": "looped_clean_ws = looped_clean + the causal slot workspace, one variable (v9.1)",
              "O": "Per-example path statistics, the multi-path set and --rescore (v9.2; v9.2.1 controls)",
              "P": "Key-addressed memory arms looped_clean_sum / looped_clean_mean (v9.3)"}
    lines = ["# CARMA structural verification", "",
             f"`{cfg.name}` | torch {torch.__version__} | {meta['timestamp']}", "",
             f"**{n_pass} of {len(RESULTS)} checks passed.**", "",
             "Every check is weight-independent: it follows from the architecture, not from",
             "training. The model is untrained, so nothing here speaks to reasoning quality.",
             "Section M checks the TASKS, not the model: whether each target is a function of",
             "the tokens the model is given.", ""]
    for g, title in groups.items():
        rs = [r for r in RESULTS if r["group"] == g]
        if not rs:
            continue
        lines += [f"## {g}. {title}", "", "| check | result | measured | expected | note |",
                  "|---|---|---|---|---|"]
        for r in rs:
            lines.append(f"| {r['id']} | {'PASS' if r['pass'] else 'FAIL'} | "
                         f"{r['measured']} | {r['expected']} | {r['note']} |")
        lines.append("")
    with open("verification_report.md", "w") as fh:
        fh.write("\n".join(lines))
    print("wrote verification_results.json and verification_report.md")
    return 0 if n_pass == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
