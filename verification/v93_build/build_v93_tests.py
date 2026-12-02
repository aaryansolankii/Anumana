# Patch v9.2.1 tests/test_invariants.py -> v9.3: section P (key-addressed memory arms).
import sys, hashlib
SRC, DST = sys.argv[1], sys.argv[2]
raw = open(SRC, "rb").read()
assert hashlib.sha256(raw).hexdigest().startswith("a5d689108d6be377"), "not the v9.2.1 test file"
t = raw.decode("utf-8").replace("\r\n", "\n")


def sub(old, new, count=1):
    global t
    n = t.count(old)
    assert n == count, (n, old[:120])
    t = t.replace(old, new)


SECTION_P = r'''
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
def main():'''

sub('''

# ===========================================================================
def main():''', SECTION_P)
sub('''    test_path_scoring_and_rescore()
''', '''    test_path_scoring_and_rescore()
    test_key_memory()
''')
sub('''"O": "Per-example path statistics, the multi-path set and --rescore (v9.2; v9.2.1 controls)"}''',
    '''"O": "Per-example path statistics, the multi-path set and --rescore (v9.2; v9.2.1 controls)",
              "P": "Key-addressed memory arms looped_clean_sum / looped_clean_mean (v9.3)"}''')

open(DST, "w", encoding="utf-8", newline="\r\n").write(t)
print("ok", DST, len(t))
