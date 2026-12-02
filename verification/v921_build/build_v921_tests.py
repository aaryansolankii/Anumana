# Patch v9.2 tests/test_invariants.py -> v9.2.1 (O9 and O12 updated, O13 added).
import sys, hashlib
SRC, DST = sys.argv[1], sys.argv[2]
raw = open(SRC, "rb").read()
assert hashlib.sha256(raw).hexdigest().startswith("a1b1e4ea462a10ff"), "not the v9.2 test file"
t = raw.decode("utf-8").replace("\r\n", "\n")


def sub(old, new, count=1):
    global t
    n = t.count(old)
    assert n == count, (n, old[:120])
    t = t.replace(old, new)


# ---- O9: the v9.2.1 control --------------------------------------------------------------
sub('''           all(v["last_pass_dlogit"] <= T.READOUT_ROUNDING_BOUND and v["model_answer_matches_eval"]
               for v in chk.values())
''', '''           all(v["last_pass_dlogit"] <= T.READOUT_STRICT_BOUND and v["passed"]
               and v["last_pass_equals_model_answer"] == 1.0 and v["model_answer_matches_eval"]
               for v in chk.values()) and summ["controls_passed"] and summ["control_failures"] == []
''')
sub('''           f"{len(chk)} sets ({d_last:.1e} on noise-perturbed weights; bound {T.READOUT_ROUNDING_BOUND:g}: the readout "
           f"recomputes the head on (B, D), so kernel rounding is allowed, 6.6e-07 was seen at d_model 512); "
''', '''           f"{len(chk)} sets ({d_last:.1e} on noise-perturbed weights; strict bound {T.READOUT_STRICT_BOUND:g}, "
           f"strict fp32 against a separate eager forward); last-pass readout = model answer on "
           f"{min(v['last_pass_equals_model_answer'] for v in chk.values()):.4f}; "
''')

# ---- O12: a non-causal model is scored, written, then fails --------------------------------
sub('''    m_c = ""
    try:
        with _ctx.redirect_stdout(_io.StringIO()):
            T.rescore_checkpoint(ck, cpu, {}, out_dir=tempfile.mkdtemp())
    except SystemExit as e:
        m_c = str(e)
    finally:
        T.causality_probe = orig_probe
''', '''    m_c, od_c = "", tempfile.mkdtemp()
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
    sj_c = json.loads(open(os.path.join(od_c, f"rescore_{tg}.json"), encoding="utf-8").read()) \\
        if f"rescore_{tg}.json" in files_c else {}
    written_c = {f"eval_{tg}.csv", f"examples_{tg}.csv", f"cells_{tg}.csv", f"passes_{tg}.csv",
                 f"rescore_{tg}.json", "results_toy.md"} <= files_c
''')
sub('''           "[causal]" in m_c and "pre-v8" in m_l and "| single shift |" in rp and "**answer_multipath**" in rp
''', '''           "[causal]" in m_c and written_c and sj_c.get("controls_passed") is False
           and any("[causal]" in f_ for f_ in sj_c.get("control_failures", []))
           and "WARNING: rescore control failed: [causal]" in buf_c.getvalue()
           and "pre-v8" in m_l and "| single shift |" in rp and "**answer_multipath**" in rp
''')
sub('''f"non-causal model refused: {'[causal]' in m_c}; pre-v8 checkpoint refused: {'pre-v8' in m_l}; "
''', '''f"non-causal model failed: {'[causal]' in m_c} after every file was written: {written_c}, failure in the JSON: "
           f"{sj_c.get('control_failures', [''])[0].split(' ')[0]!r}; pre-v8 checkpoint refused: {'pre-v8' in m_l}; "
''')
sub('''           "refused, refused, True, True, True", "the causality probe is a hard error in --rescore as in training")
''', '''           "written then failed, refused, True, True, True",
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
                                                ("passes", "csv"), ("rescore", "json"))} | \\
             {f"{p_}_{tg_d}.{e_}" for p_, e_ in (("eval", "csv"), ("examples", "csv"), ("cells", "csv"),
                                                  ("rescore", "json"))} | {"results_toy.md"}
    log_f = buf_f.getvalue()
    relaxed_ok = rc_r == 0 and sj_r["controls_passed"] and all(
        v["verdict"].startswith("pass (relaxed)") for v in sj_r["readout_checks"].values())
    fail_ok = rc_f == T.RESCORE_CONTROL_EXIT == 4 and want_f <= files_f and sj_f["controls_passed"] is False \\
        and all(f_.startswith("[readout]") for f_ in sj_f["control_failures"]) and sj_f["control_failures"] \\
        and sj_fd["controls_passed"] is True and "WARNING: rescore control failed: [readout]" in log_f \\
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
''')

# ---- docstring / titles ----------------------------------------------------------------
sub('''    readout is the model at the last pass and causal at every pass."""''',
    '''    readout is the model at the last pass and causal at every pass. v9.2.1:
    the readout control runs in strict fp32 against an eager forward with a
    strict and a relaxed tier, and a failed control is reported after every
    output file is written (exit status 4)."""''')
sub('''"O": "Per-example path statistics, the multi-path set and --rescore (v9.2)"}''',
    '''"O": "Per-example path statistics, the multi-path set and --rescore (v9.2; v9.2.1 controls)"}''')

open(DST, "w", encoding="utf-8", newline="\r\n").write(t)
print("ok", DST, len(t))
