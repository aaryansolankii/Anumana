"""build_v92_tests.py -- apply the v9.2 changes to the pristine v9.1 tests/test_invariants.py.
Re-runnable: reads v91_ref/tests/test_invariants.py (sha checked), writes v92/tests/test_invariants.py (CRLF)."""
import hashlib
SRC, DST = "v91_ref/tests/test_invariants.py", "v92/tests/test_invariants.py"
raw = open(SRC, "rb").read()
assert hashlib.sha256(raw).hexdigest() == "be115ff145670676c2e2c3a82786bfd8e2e7a9097fe3f4e4d9c88d02057e66ab", "not the v9.1 suite"
t = raw.decode("utf-8").replace("\r\n", "\n")
n_edits = 0


def sub(old, new, count=1):
    global t, n_edits
    assert t.count(old) == count, f"expected {count} occurrence(s), found {t.count(old)}: {old[:90]!r}"
    t = t.replace(old, new)
    n_edits += 1


sub('''# ===========================================================================
def main():
''', '''# ===========================================================================
def test_path_scoring_and_rescore():
    """Section O (v9.2). Per-example path statistics are computed from the
    model-input tokens and reproduce every answer; the P strata and the
    single-shift baseline are rows, not columns (the eval CSV header is the
    v9.1 header); the multi-path set holds >= 400 P >= 2 queries per hop
    stratum under a fixed seed; --rescore evaluates a checkpoint without
    training or writing to its run, reproduces the run's own final eval,
    refuses worlds beyond the checkpoint's vocabulary, and its per-pass
    readout is the model at the last pass and causal at every pass."""
    print("\\nO. per-example path statistics, the multi-path set and --rescore (v9.2)")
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
                    if r["metric"].startswith("single_shift")}) == \\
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
        self_check = rc_["status"] == "compared" and rc_["rows_compared"] > 0 \\
            and rc_["rows_identical"] == rc_["rows_compared"] and not rc_["differences"]
        ok = untouched and repro and len(ex) == n_sets and per_ex and cols and want <= files and self_check \\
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
           all(v["last_pass_dlogit"] <= T.READOUT_ROUNDING_BOUND and v["model_answer_matches_eval"]
               for v in chk.values())
           and sorted({r["model"] for r in pa}) == ["checkpoint", "untrained"]
           and sorted({int(r["pass"]) for r in pa}) == list(range(1, a.r + 1))
           and {f"paths_le_{k}" for k in range(1, 7)} | {"answer", "single_shift", "copy", "model_final"} == set(targets)
           and bool(mf) and d_same == 0.0 and d_last <= 1e-5 and d_trunc > 1e-4 and worst == 0.0
           and "untrained_readout_last_pass" in read(os.path.join(out, f"examples_{res['tag']}.csv"))[0],
           f"last-pass readout logits - model logits {max(v['last_pass_dlogit'] for v in chk.values()):.1e} on "
           f"{len(chk)} sets ({d_last:.1e} on noise-perturbed weights; bound {T.READOUT_ROUNDING_BOUND:g}: the readout "
           f"recomputes the head on (B, D), so kernel rounding is allowed, 6.6e-07 was seen at d_model 512); "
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
    m_c = ""
    try:
        with _ctx.redirect_stdout(_io.StringIO()):
            T.rescore_checkpoint(ck, cpu, {}, out_dir=tempfile.mkdtemp())
    except SystemExit as e:
        m_c = str(e)
    finally:
        T.causality_probe = orig_probe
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
           "[causal]" in m_c and "pre-v8" in m_l and "| single shift |" in rp and "**answer_multipath**" in rp
           and "**single_shift" not in rp and "| copy baseline |" in rp and "| oracle ceiling |" in rp,
           f"non-causal model refused: {'[causal]' in m_c}; pre-v8 checkpoint refused: {'pre-v8' in m_l}; "
           f"report has single-shift row: {'| single shift |' in rp}, "
           f"multi-path table: {'**answer_multipath**' in rp}, no baseline-only table: {'**single_shift' not in rp}",
           "refused, refused, True, True, True", "the causality probe is a hard error in --rescore as in training")


# ===========================================================================
def main():
''')

sub('''    test_looped_clean_ws()

    n_pass''', '''    test_looped_clean_ws()
    test_path_scoring_and_rescore()

    n_pass''')
sub('''              "N": "looped_clean_ws = looped_clean + the causal slot workspace, one variable (v9.1)"}''',
    '''              "N": "looped_clean_ws = looped_clean + the causal slot workspace, one variable (v9.1)",
              "O": "Per-example path statistics, the multi-path set and --rescore (v9.2)"}''')

out = t.replace("\n", "\r\n").encode("utf-8")
open(DST, "wb").write(out)
print(f"{n_edits} edits applied; {DST}: {len(out)} bytes, {t.count(chr(10))} lines, sha256 {hashlib.sha256(out).hexdigest()}")
