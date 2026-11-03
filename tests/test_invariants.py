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
    record("A", "A2_slots_shape", tuple(out["slots"].shape) == (B, cfg.workspace.n_slots, cfg.backbone.d_model),
           str(tuple(out["slots"].shape)), f"({B}, {cfg.workspace.n_slots}, {cfg.backbone.d_model})")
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
        record("E", f"E1_slot_count_independent_of_T{T}", s2.shape[1] == cfg.workspace.n_slots,
               s2.shape[1], cfg.workspace.n_slots, "capacity does not grow with input length")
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
    err = float((o_b - o_a[:, perm]).abs().max())
    record("E", "E4_slot_update_permutation_equivariant", err < 1e-5, f"{err:.3e}", "< 1e-5",
           "slots carry no positional identity; only the learned mu does")

    # the broadcast gate exists and starts closed
    g = float(torch.sigmoid(ws.bcast_gate).mean())
    record("E", "E5_broadcast_gate_starts_closed", g < 0.2, round(g, 4), "< 0.2",
           "broadcast is reported to amplify internal noise; the model must pay to open it")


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
            m(ids, n_steps=R)                      # warm-up, not timed
            times = []
            for _ in range(5):
                t0 = time.perf_counter()
                m(ids, n_steps=R)
                times.append(time.perf_counter() - t0)
            ts[R] = min(times)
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
    record("K", "K2_sinusoidal_runs_past_r_max", o3["n_steps_executed"] == R3 and o3["halt_lambda"].shape[1] == R3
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
              "I": "Gradient flow", "J": "Compute/parameter decoupling"}
    lines = ["# CARMA structural verification", "",
             f"`{cfg.name}` | torch {torch.__version__} | {meta['timestamp']}", "",
             f"**{n_pass} of {len(RESULTS)} checks passed.**", "",
             "Every check is weight-independent: it follows from the architecture, not from",
             "training. The model is untrained, so nothing here speaks to reasoning quality.", ""]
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
