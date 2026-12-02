# Patch v9.2 train.py -> v9.2.1. Exact-string substitutions with count checks.
import sys, hashlib
SRC, DST = sys.argv[1], sys.argv[2]
raw = open(SRC, "rb").read()
assert hashlib.sha256(raw).hexdigest().startswith("cc7a9eac552cc044"), "not the v9.2 train.py"
t = raw.decode("utf-8").replace("\r\n", "\n")


def sub(old, new, count=1):
    global t
    n = t.count(old)
    assert n == count, (n, old[:120])
    t = t.replace(old, new)


# ---- 1. docstring ------------------------------------------------------------------
sub('''=============================================================================
v9.2 -- PER-EXAMPLE SCORING AND --rescore (experiment 1 of research_v10.md).
''', '''=============================================================================
v9.2.1 -- --rescore CONTROLS ONLY. No model, task, eval-set or training change.
  * The per-pass readout control runs in strict fp32: autocast off and TF32
    matmuls off (on cuda the rest of --rescore keeps the training evals' TF32
    numerics). The last-pass readout is compared with a separate EAGER fp32
    forward of the same model. Pass if max |readout logits - model logits| <=
    READOUT_STRICT_BOUND (1e-4). Otherwise pass only if it is <=
    READOUT_RELAXED_BOUND (1e-2) AND the last-pass readout gives the model's
    answer on every example (last_pass_equals_model_answer == 1.0, both read
    with the model's own rule: full-vocabulary argmax, clamped to the value
    range). On a GPU under v9.2 the gap was 1.9e-3 to 2.8e-3 with TF32 on.
  * Controls never stop a rescore before its files exist. The causality probe,
    the oracle guard, the path-identity check and the readout control are
    evaluated, every output file is written, failures go into
    rescore_<tag>.json ("control_failures") and a WARNING line, and only then
    does the process exit non-zero (status 4; after all checkpoints of the
    call). Incompatible inputs (not a toy checkpoint, pre-v8 checkpoint,
    world larger than the vocabulary) are still refused before scoring.
  * Output directory default: rescore_v9.2.1/ beside checkpoints/.

=============================================================================
v9.2 -- PER-EXAMPLE SCORING AND --rescore (experiment 1 of research_v10.md).
''')

# ---- 2. versions -----------------------------------------------------------------------
sub('HARNESS_VERSION = "v9.2"\n', 'HARNESS_VERSION = "v9.2.1"\n')
sub('CAUSAL_HARNESS_VERSIONS = ("v8", "v9", "v9.1", "v9.2")',
    'CAUSAL_HARNESS_VERSIONS = ("v8", "v9", "v9.1", "v9.2", "v9.2.1")')
sub('REPORT_HARNESS_VERSIONS = ("v9", "v9.1", "v9.2")      # v9.2 adds rows (strata, baselines), no column',
    'REPORT_HARNESS_VERSIONS = ("v9", "v9.1", "v9.2", "v9.2.1")   # v9.2 adds rows (strata, baselines), no column;'
    ' v9.2.1 changes --rescore controls only')

# ---- 3. bounds + helpers ---------------------------------------------------------------
sub('''READOUT_ROUNDING_BOUND = 1e-4          # |pass-R readout logits - model logits|: kernel rounding only
''', '''READOUT_STRICT_BOUND = 1e-4            # |pass-R readout logits - eager fp32 model logits|
READOUT_RELAXED_BOUND = 1e-2           # allowed only with last_pass_equals_model_answer == 1.0
READOUT_ROUNDING_BOUND = READOUT_STRICT_BOUND      # v9.2 name, kept for callers
RESCORE_CONTROL_EXIT = 4               # process exit status when a --rescore control failed


@contextlib.contextmanager
def strict_fp32(device):
    """fp32 with no autocast and no TF32 matmuls (restored on exit)."""
    tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    ac = torch.autocast(device_type=device.type, enabled=False) if device.type == "cuda" \\
        else contextlib.nullcontext()
    try:
        with ac:
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32


def readout_control(dlogit: float, equals_model: float) -> Tuple[bool, str]:
    """The per-pass readout control: is the last pass the model?"""
    if dlogit <= READOUT_STRICT_BOUND:
        return True, f"pass: |d logit| {dlogit:.1e} <= {READOUT_STRICT_BOUND:g}"
    if dlogit <= READOUT_RELAXED_BOUND and equals_model == 1.0:
        return True, (f"pass (relaxed): |d logit| {dlogit:.1e} > {READOUT_STRICT_BOUND:g} but <= "
                      f"{READOUT_RELAXED_BOUND:g}, and the last-pass readout gives the model's answer on "
                      f"every example")
    return False, (f"FAIL: |d logit| {dlogit:.1e}, last-pass readout = model answer on {equals_model:.4f} "
                   f"(need <= {READOUT_STRICT_BOUND:g}, or <= {READOUT_RELAXED_BOUND:g} with 1.0)")
''')
assert "import contextlib" in t

# ---- 4. pass_readouts ----------------------------------------------------------------
sub('''    final (n,): the model's own answer (the scoring rule of every eval: full-
    vocabulary argmax, clamped to the value range -- equal to the last pass's
    answer whenever the model's top token is a value token);
    last_pass_dlogit: max |pass-R readout logits - model logits|. The readout
    recomputes coda + norm + head for every pass, the last included, so this
    is kernel rounding (the head sees (B, D) instead of (B, T, D)); it must
    stay below READOUT_ROUNDING_BOUND."""
    w = es.world
    ans, isval, final, dmax = [], [], [], 0.0
    for b, _ in es.batches(args.eval_batch, device):
        x = w.model_input(b["input_ids"], b["ans_cue"])
        cue = b["ans_cue"].clamp(max=x.shape[1] - 1)
        out = model(x, **fwd_kwargs(arm, w, x, cfg, args, interv), pass_readout_pos=cue)
        pl = out["pass_logits"].float()                                   # (R, B, V)
        lg = out["logits"][torch.arange(x.shape[0], device=x.device), cue].float()
        dmax = max(dmax, float((pl[-1] - lg).abs().max()))
        ans.append(pl[..., w.VAL0:w.VAL0 + w.K].argmax(-1).cpu())
        top = pl.argmax(-1)
        isval.append(((top >= w.VAL0) & (top < w.VAL0 + w.K)).cpu())
        final.append((lg.argmax(-1) - w.VAL0).clamp(0, w.K - 1).cpu())
    return {"answers": torch.cat(ans, 1), "is_value": torch.cat(isval, 1), "final": torch.cat(final),
            "last_pass_dlogit": dmax}
''', '''    final (n,): the model's own answer from a SEPARATE eager forward without
    the readout (the scoring rule of every eval: full-vocabulary argmax,
    clamped to the value range);
    last_rule (n,): the last-pass readout read with that same rule;
    last_pass_dlogit: max |pass-R readout logits - reference logits|.
    v9.2.1: both forwards run under strict_fp32 (no autocast, no TF32). The
    readout recomputes coda + norm + head on (B, D) instead of (B, T, D), so
    the difference is kernel rounding; see readout_control for the bounds."""
    w = es.world
    ans, isval, final, last_rule, dmax = [], [], [], [], 0.0
    with strict_fp32(device):
        for b, _ in es.batches(args.eval_batch, device):
            x = w.model_input(b["input_ids"], b["ans_cue"])
            cue = b["ans_cue"].clamp(max=x.shape[1] - 1)
            kw = fwd_kwargs(arm, w, x, cfg, args, interv)
            out = model(x, **kw, pass_readout_pos=cue)
            pl = out["pass_logits"].float()                               # (R, B, V)
            ref = model(x, **kw)["logits"][torch.arange(x.shape[0], device=x.device), cue].float()
            dmax = max(dmax, float((pl[-1] - ref).abs().max()))
            ans.append(pl[..., w.VAL0:w.VAL0 + w.K].argmax(-1).cpu())
            top = pl.argmax(-1)
            isval.append(((top >= w.VAL0) & (top < w.VAL0 + w.K)).cpu())
            final.append((ref.argmax(-1) - w.VAL0).clamp(0, w.K - 1).cpu())
            last_rule.append((top[-1] - w.VAL0).clamp(0, w.K - 1).cpu())
    return {"answers": torch.cat(ans, 1), "is_value": torch.cat(isval, 1), "final": torch.cat(final),
            "last_rule": torch.cat(last_rule), "last_pass_dlogit": dmax}
''')

# ---- 5. rescore: causality probe deferred ---------------------------------------------
sub('''    if not pr["causal"]:
        raise SystemExit(f"[causal] {path}: the rebuilt model reads later tokens (max |d logit| "
                         f"{pr['max_dlogit']:.3e}); its accuracies are not interpretable. Refusing to rescore.")
''', '''    failures: List[str] = []           # v9.2.1: controls are reported after every file is written
    if not pr["causal"]:
        failures.append(f"[causal] {path}: the rebuilt model reads later tokens (max |d logit| "
                        f"{pr['max_dlogit']:.3e}); its accuracies are not interpretable")
''')

# ---- 6. oracle and path-identity guards deferred -----------------------------------------
sub('''        if a.edge_weights != "hidden" and es.oracle_ceiling_all < 1.0:
            raise SystemExit(f"[identifiability] {label} N={n}: the token-only oracle scores "
                             f"{es.oracle_ceiling_all:.4f} < 1.0; refusing to rescore.")
        if a.edge_weights != "hidden" and not bool((es.path["exact"] == es.data["answer"]).all()):
            raise SystemExit(f"[rescore] {label} N={n}: z_y + S * delta does not reproduce every answer; the "
                             f"path statistics would be wrong.")
''', '''        if a.edge_weights != "hidden" and es.oracle_ceiling_all < 1.0:
            failures.append(f"[identifiability] {label} N={n}: the token-only oracle scores "
                            f"{es.oracle_ceiling_all:.4f} < 1.0")
        if a.edge_weights != "hidden" and not bool((es.path["exact"] == es.data["answer"]).all()):
            failures.append(f"[rescore] {label} N={n}: z_y + S * delta does not reproduce every answer; the "
                            f"path statistics are wrong")
''')

# ---- 7. readout checks ---------------------------------------------------------------------
sub('''            checks[f"{label}_N{n}"] = {
                "last_pass_dlogit": rd["last_pass_dlogit"],
                "last_pass_value_token_share": float(rd["is_value"][-1].float().mean()),
                "last_pass_equals_model_answer": float((rd["answers"][-1] == pred).float().mean()),
                "model_answer_matches_eval": bool((rd["final"] == pred).all())}
''', '''            eq = float((rd["last_rule"] == rd["final"]).float().mean())
            ok_, verdict = readout_control(rd["last_pass_dlogit"], eq)
            checks[f"{label}_N{n}"] = {
                "last_pass_dlogit": rd["last_pass_dlogit"],
                "last_pass_equals_model_answer": eq,
                "passed": ok_, "verdict": verdict,
                "strict_bound": READOUT_STRICT_BOUND, "relaxed_bound": READOUT_RELAXED_BOUND,
                "last_pass_value_token_share": float(rd["is_value"][-1].float().mean()),
                "last_pass_value_readout_equals_eval_answer": float((rd["answers"][-1] == pred).float().mean()),
                "model_answer_matches_eval": bool((rd["final"] == pred).all()),
                "eval_answers_differing_from_fp32_reference": int((rd["final"] != pred).sum())}
''')

sub('''        for k, v in checks.items():
            print(f"      [readout] {k}: last-pass readout logits - model logits {v['last_pass_dlogit']:.1e} "
                  f"(bound {READOUT_ROUNDING_BOUND:g}); the model's top token is a value token on "
                  f"{v['last_pass_value_token_share']:.3f} of examples; last-pass readout = model answer on "
                  f"{v['last_pass_equals_model_answer']:.3f}", flush=True)
        bad = {k: v for k, v in checks.items()
               if v["last_pass_dlogit"] > READOUT_ROUNDING_BOUND or not v["model_answer_matches_eval"]}
        if bad:
            raise SystemExit(f"[rescore] per-pass readout control failed (the last pass must be the model): {bad}")
''', '''        for k, v in checks.items():
            print(f"      [readout] {k}: last-pass readout logits - eager fp32 model logits "
                  f"{v['last_pass_dlogit']:.1e}; last-pass readout = model answer on "
                  f"{v['last_pass_equals_model_answer']:.4f}; {v['verdict']} | the model's top token is a value "
                  f"token on {v['last_pass_value_token_share']:.3f} of examples; eval answers differing from the "
                  f"fp32 reference: {v['eval_answers_differing_from_fp32_reference']}", flush=True)
            if not v["passed"]:
                failures.append(f"[readout] {k}: per-pass readout control {v['verdict']}")
''')

# ---- 8. summary: failures recorded, raise after writing ---------------------------------------
sub('''               "readout_checks": checks, "untrained_control": untrained is not None,
''', '''               "readout_checks": checks, "untrained_control": untrained is not None,
               "control_failures": failures, "controls_passed": not failures,
''')
sub(''' + f"  [{summary['wall_s']} s]", flush=True)
    return summary
''', ''' + f"  [{summary['wall_s']} s]", flush=True)
    if failures:
        for f_ in failures:
            print(f"  WARNING: rescore control failed: {f_}", flush=True)
        raise SystemExit(f"[rescore] {path}: {len(failures)} control(s) failed after all files were written "
                         f"to {out}: {failures}")
    return summary
''')

# ---- 9. main: every checkpoint is rescored, then a non-zero exit ----------------------------
sub('''        cli = explicit_cli(argv)
        for c in args.rescore:
            print(f"\\n== rescore {c}", flush=True)
            rescore_checkpoint(c, dev, cli, out_dir=args.rescore_out, run_log=args.rescore_run_log)
        return 0
''', '''        cli = explicit_cli(argv)
        failed = []
        for c in args.rescore:
            print(f"\\n== rescore {c}", flush=True)
            try:
                rescore_checkpoint(c, dev, cli, out_dir=args.rescore_out, run_log=args.rescore_run_log)
            except SystemExit as e:                       # the next checkpoint is still rescored
                failed.append((c, str(e)))
                print(f"  WARNING: {e}", flush=True)
        if failed:
            print(f"\\n[rescore] {len(failed)} of {len(args.rescore)} checkpoint(s) failed a control or were "
                  f"refused; exit status {RESCORE_CONTROL_EXIT}:", flush=True)
            for c, msg in failed:
                print(f"  WARNING: {c}: {msg}", flush=True)
            return RESCORE_CONTROL_EXIT
        return 0
''')

# ---- 10. help text ----------------------------------------------------------------------
sub('''"rescore_<tag>.json and results_toy.md")
''', '''"rescore_<tag>.json and results_toy.md. Controls (causality, oracle, readout) are "
                         "checked, every file is written, and only then does a failure exit with status 4")
''')

open(DST, "w", encoding="utf-8", newline="\r\n").write(t)
print("ok", DST, len(t))
