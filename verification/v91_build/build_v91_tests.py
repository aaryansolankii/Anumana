"""build_v91_tests.py -- apply the v9.1 changes to the pristine v9 tests/test_invariants.py.
Re-runnable: reads v9_ref/tests/test_invariants.py (sha checked), writes v91/tests/test_invariants.py (CRLF)."""
import hashlib
SRC, DST = "v9_ref/tests/test_invariants.py", "v91/tests/test_invariants.py"
raw = open(SRC, "rb").read()
assert hashlib.sha256(raw).hexdigest() == "de0b184bbbb83125a06e1d8d0bae0595ae9dd0c8d9e06f83748e7c0aa75b61a3", "not the v9 suite"
t = raw.decode("utf-8").replace("\r\n", "\n")
n_edits = 0


def sub(old, new, count=1):
    global t, n_edits
    assert t.count(old) == count, f"expected {count} occurrence(s), found {t.count(old)}: {old[:90]!r}"
    t = t.replace(old, new)
    n_edits += 1


# ---- T1: section L, the unit format for the clean-loop pair ---------------------
sub('''    # the sparse expert path used in training: kernel rounding only, bounded
''', '''    # v9.1: the clean-loop pair under --edge-weights unit itself (the format of
    # run_plan_v9.md phase W), beside shown (L1) and the hidden format (L7)
    a_u = _copy.copy(args); a_u.edge_weights = "unit"
    for arm in T.CLEAN_LOOP_ARMS:
        pr = probe("toy", arm, a_u)
        record("L", f"L8_toy_unit_format_{arm}", pr["causal"],
               f"max|dlogit| {pr['max_dlogit']:.1e}, max|dp_halt| {pr['max_dhalt']:.1e} over p=0..{pr['seq_len']-2}",
               "0.0 and 0.0", "--edge-weights unit (phase W)")

    # the sparse expert path used in training: kernel rounding only, bounded
''')

# ---- T2: section L, negative control for the new arm ----------------------------
sub('''    # the pre-training guard is a hard error on a procedural task
''', '''    # v9.1 negative control: looped_clean_ws with a NON-causal workspace swapped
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
''')

# ---- T3: the redirected CSV name follows the harness version --------------------
sub('''ok_l and redirected.name == "eval_x_v9.csv"''',
    '''ok_l and redirected.name == f"eval_x_{T.HARNESS_VERSION}.csv"''')

# ---- T4: section N -----------------------------------------------------------------
sub('''# ===========================================================================
def main():
''', '''# ===========================================================================
def test_looped_clean_ws():
    """Section N (v9.1). looped_clean_ws must be looped_clean plus the causal
    slot workspace and nothing else: same forward, same loss, same init of
    every shared parameter under the same seed, the same global RNG stream
    afterwards; the workspace is dense_workspace's module, visited once per
    loop pass with the slot state carried (not detached) between passes; and
    with the workspace's broadcast gate forced to zero the logits are
    looped_clean's. Positive controls show the checks have power (gate open:
    the logits differ). The guards -- causality, oracle, copy gate -- apply."""
    print("\\nN. looped_clean_ws = looped_clean + the causal slot workspace, and nothing else (v9.1)")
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
def main():
''')

sub('''    test_identifiability()

    n_pass''', '''    test_identifiability()
    test_looped_clean_ws()

    n_pass''')
sub('''"L": "Causality of every arm on every task (v8; v9 adds sudoku, arith and both edge formats)",''',
    '''"L": "Causality of every arm on every task (v8; v9 adds sudoku, arith and both edge formats; "
                   "v9.1 adds looped_clean_ws)",''')
sub('''"M": "Identifiability: a token-only oracle scores 1.0 on every stratum (v9)"}''',
    '''"M": "Identifiability: a token-only oracle scores 1.0 on every stratum (v9)",
              "N": "looped_clean_ws = looped_clean + the causal slot workspace, one variable (v9.1)"}''')

out = t.replace("\n", "\r\n").encode("utf-8")
open(DST, "wb").write(out)
print(f"{n_edits} edits applied; {DST}: {len(out)} bytes, {t.count(chr(10))} lines, sha256 {hashlib.sha256(out).hexdigest()}")
