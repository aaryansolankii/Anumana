"""paper_numbers.py -- every number in paper_draft_v1.md and README_findings.md.

Reads only committed files of the repository (results/, verification/) and writes
paper_numbers.csv: one row per quantity with its count k, denominator n, Wilson 95%
interval, source file (repo-relative) and the row selector used.

Usage:  python paper_numbers.py <repo_root> [out_csv]
No model is run and nothing in the repository is written.
"""
import csv, json, math, os, subprocess, sys
import pandas as pd

REPO = sys.argv[1] if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]) else os.environ.get("CARMA_REPO", ".")
OUT = sys.argv[2] if len(sys.argv) > 2 else "paper_numbers.csv"
Z = 1.959963984540054
HOPS = ["hop1", "hop2", "hop3plus"]
STRATA = ["nondesc", "self"] + HOPS

F = {  # repo-relative paths of every file read
    "loop_ex": "results/rescore_loop/rescore_v9.2.1/examples_toy_looped_clean_seed0_w-unit.csv",
    "loop_pass": "results/rescore_loop/rescore_v9.2.1/passes_toy_looped_clean_seed0_w-unit.csv",
    "loop_eval": "results/rescore_loop/rescore_v9.2.1/eval_toy_looped_clean_seed0_w-unit.csv",
    "loop_json": "results/rescore_loop/rescore_v9.2.1/rescore_toy_looped_clean_seed0_w-unit.json",
    "dense_ex": "results/rescore_dense/rescore_v9.2/examples_toy_dense_flops_seed0_L24_w-unit.csv",
    "dense_eval": "results/rescore_dense/rescore_v9.2/eval_toy_dense_flops_seed0_L24_w-unit.csv",
    "dense_json": "results/rescore_dense/rescore_v9.2/rescore_toy_dense_flops_seed0_L24_w-unit.json",
    "a1_eval": "results/v9_a1_looped_unit_12k/logs/eval_toy_looped_clean_seed0_w-unit.csv",
    "a1_sum": "results/v9_a1_looped_unit_12k/logs/summary_toy.json",
    "d3_eval": "results/v9_d3_unit_12k/logs/eval_toy_dense_flops_seed0_L24_w-unit.csv",
    "d3_sum": "results/v9_d3_unit_12k/logs/summary_toy.json",
    "s1_eval": "results/v93_loop_seed1/logs/eval_toy_looped_clean_seed1_w-unit.csv",
    "s1_sum": "results/v93_loop_seed1/logs/summary_toy.json",
    "sum_eval": "results/v93_d2_sum/logs/eval_toy_looped_clean_sum_seed0_w-unit.csv",
    "sum_sum": "results/v93_d2_sum/logs/summary_toy.json",
    "mean_eval": "results/v93_d2_mean/logs/eval_toy_looped_clean_mean_seed0_w-unit.csv",
    "mean_sum": "results/v93_d2_mean/logs/summary_toy.json",
    "leak": "results/r3/logs/leak_audit_r3.csv",
    "bayes": "verification/bayes_ceiling_hidden.json",
    "p0a_eval": "results/v9_p0a/logs/eval_toy_dense_flops_seed0_only-hop1_L24.csv",
    "p0b_eval": "results/v9_p0b/logs/eval_toy_dense_flops_seed0_L24.csv",
    "v8_lr1e-4": "results/v8_1c/logs/eval_toy_dense_flops_seed0_lr0.0001_L24.csv",
    "v8_lr3e-4": "results/v8_1c/logs/eval_toy_dense_flops_seed0_lr0.0003_L24.csv",
    "v8_lr1e-3": "results/v8_1c/logs/eval_toy_dense_flops_seed0_lr0.001_L24.csv",
}


def path(key):
    return os.path.join(REPO, *F[key].split("/"))


def wilson(k, n):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / den
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


ROWS = {}


def prop(key, k, n, src, sel, desc):
    """A proportion k/n with its Wilson 95% interval."""
    k, n = int(k), int(n)
    assert key not in ROWS, key
    lo, hi = wilson(k, n)
    ROWS[key] = dict(key=key, kind="proportion", k=k, n=n, value=k / n if n else float("nan"),
                     wilson_lo=lo, wilson_hi=hi, text="", source=F.get(src, src), selector=sel, description=desc)


def val(key, value, src, sel, desc, text=None):
    """A scalar that is not a proportion (count, parameter count, FLOPs, ...)."""
    assert key not in ROWS, key
    ROWS[key] = dict(key=key, kind="value", k="", n="", value=value, wilson_lo="", wilson_hi="",
                     text=str(value) if text is None else text, source=F.get(src, src), selector=sel, description=desc)


def k_from_acc(acc, n):
    """Recover the integer count from a 4-decimal accuracy; refuse if ambiguous."""
    k = round(acc * n)
    assert abs(acc * n - k) < 0.1, (acc, n)
    return int(k)


def final_rows(df, metric, ev=12, loops=4):
    q = df[(df.step == df.step.max()) & (df.metric == metric) & (df.eval_vars == ev)]
    if q.n_loops.notna().any():
        q = q[q.n_loops == loops]
    return q.set_index("stratum")


# --------------------------------------------------------------------------- load
LE, DE = pd.read_csv(path("loop_ex")), pd.read_csv(path("dense_ex"))
EX = {"loop0": ("loop_ex", LE), "dense": ("dense_ex", DE)}
SAME = ["set", "eval_vars", "idx", "hop", "P", "L", "delta", "x", "y", "v", "z_x", "n_edges", "answer",
        "copy_answer", "single_shift_answer"]
assert LE[SAME].equals(DE[SAME]), "the two rescores must be on identical examples"
val("commit", subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True).stdout.strip(), "git", "rev-parse --short HEAD", "repository commit read")
val("results_dirty", subprocess.run(["git", "-C", REPO, "status", "--short", "results", "verification"],
                                    capture_output=True, text=True).stdout.strip() or "clean",
    "git", "status --short results verification", "uncommitted changes under results/ and verification/")

# ------------------------------------------------------------- task and baselines
pred = (LE.copy_answer + LE.P * LE.delta) % 5
assert (((LE.v - LE.z_x) % 5) == LE.delta).all()
prop("red_all", (pred == LE.answer).sum(), len(LE), "loop_ex", "all rows; (copy_answer + P*delta) mod 5 == answer",
     "path-count reduction holds, all evaluation examples")
hopm = LE.hop_stratum.isin(HOPS)
prop("red_hop", (pred[hopm] == LE.answer[hopm]).sum(), hopm.sum(), "loop_ex", "hop strata rows; same test",
     "path-count reduction holds, descendant queries")
for st, ev, tag in [("standard", 8, "std8"), ("standard", 12, "std12"), ("standard", 20, "std20"), ("multipath", 12, "mp")]:
    e = LE[(LE.set == st) & (LE.eval_vars == ev)]
    val(f"n_{tag}", len(e), "loop_ex", f"set={st}, eval_vars={ev}", "examples in the evaluation set", text=f"{len(e):,}")
    for s in (STRATA if st == "standard" else HOPS):
        q = e[e.hop_stratum == s]
        val(f"n_{tag}_{s}", len(q), "loop_ex", f"set={st}, eval_vars={ev}, hop_stratum={s}", "stratum size")
        prop(f"ss_{tag}_{s}", (q.single_shift_answer == q.answer).sum(), len(q), "loop_ex",
             f"set={st}, eval_vars={ev}, hop_stratum={s}; single_shift_answer == answer", "single-shift baseline")
        prop(f"copy_{tag}_{s}", (q.copy_answer == q.answer).sum(), len(q), "loop_ex",
             f"set={st}, eval_vars={ev}, hop_stratum={s}; copy_answer == answer", "copy baseline")
    prop(f"ss_{tag}_all", (e.single_shift_answer == e.answer).sum(), len(e), "loop_ex",
         f"set={st}, eval_vars={ev}; single_shift_answer == answer", "single-shift baseline, whole set")
    prop(f"copy_{tag}_all", (e.copy_answer == e.answer).sum(), len(e), "loop_ex",
         f"set={st}, eval_vars={ev}; copy_answer == answer", "copy baseline, whole set")
e12 = LE[(LE.set == "standard") & (LE.eval_vars == 12)]
for s in HOPS:
    q = e12[e12.hop_stratum == s]
    prop(f"p2share_{s}", (q.P >= 2).sum(), len(q), "loop_ex", f"standard N=12, hop_stratum={s}; P >= 2",
         "share of multi-path queries in a hop stratum")
mp = LE[LE.set == "multipath"]
for lab, m in [("P2", mp.P == 2), ("P3p", mp.P >= 3)]:
    q = mp[m]
    prop(f"ss_mp_{lab}", (q.single_shift_answer == q.answer).sum(), len(q), "loop_ex",
         f"multipath N=12, {lab}; single_shift_answer == answer", "single-shift baseline")
    prop(f"copy_mp_{lab}", (q.copy_answer == q.answer).sum(), len(q), "loop_ex",
         f"multipath N=12, {lab}; copy_answer == answer", "copy baseline")
val("P_max", int(LE.P.max()), "loop_ex", "max P", "largest path count in any evaluation example")
val("L_max", int(LE.L.max()), "loop_ex", "max L", "largest longest-path length in any evaluation example")

# ------------------------------------------------- methods: leak audit, Bayes ceiling
la = pd.read_csv(path("leak"))
for arm in ["dense_workspace", "ablated", "dense_flops", "looped_stripped"]:
    r = la[(la.arm == arm) & (la.eval_vars == 12) & (la.stratum == "all")].iloc[0]
    val(f"leak_{arm}_step", int(r.step), "leak", f"arm={arm}", "training step of the audited checkpoint")
    for col, lab in [("acc_true", "true"), ("acc_corrupt", "corrupt"), ("follow_corrupt", "follow"), ("acc_pad", "pad")]:
        prop(f"leak_{arm}_{lab}", k_from_acc(r[col], r.n), r.n, "leak",
             f"arm={arm}, seed=0, eval_vars=12, stratum=all, column={col}", "three-input leak audit")
    h = la[(la.arm == arm) & (la.eval_vars == 12) & (la.stratum == "hop1")].iloc[0]
    prop(f"leak_{arm}_hop1_true", k_from_acc(h.acc_true, h.n), h.n, "leak",
         f"arm={arm}, eval_vars=12, stratum=hop1, column=acc_true", "three-input leak audit, hop1, true answer token")
bc = json.load(open(path("bayes")))["N12"]["strata"]
for s in HOPS:
    c = bc[s]
    val(f"bayes_{s}", c["ceiling"], "bayes", f"N12.strata.{s}", "Bayes ceiling under hidden weights",
        text=f'{c["ceiling"]:.3f} [{c["lo"]:.3f}, {c["hi"]:.3f}] (n={c["n"]})')
for key in ["v8_lr1e-4", "v8_lr3e-4", "v8_lr1e-3", "p0b_eval", "p0a_eval"]:
    d = pd.read_csv(path(key))
    q = d[(d.step == d.step.max()) & (d.eval_vars == 12)]
    q = (q[q.metric == "answer"] if "metric" in q else q).set_index("stratum")
    val(f"{key}_examples", int(q.examples_seen.iloc[0]), key, "final step", "training examples seen", text=f"{int(q.examples_seen.iloc[0]):,}")
    for s in STRATA:
        prop(f"{key}_{s}", k_from_acc(q.loc[s, "acc"], q.loc[s, "n"]), q.loc[s, "n"], key,
             f"final step {int(d.step.max())}, eval_vars=12, stratum={s}", "dense_flops L24 accuracy")

# ----------------------------------------------------------- runs: budgets, gates
SUM = {k: json.load(open(path(k)))[0] for k in ["a1_sum", "d3_sum", "s1_sum", "sum_sum", "mean_sum"]}
for run, k in [("loop0", "a1_sum"), ("dense", "d3_sum"), ("loop1", "s1_sum"), ("sum", "sum_sum"), ("mean", "mean_sum")]:
    s = SUM[k]
    val(f"params_{run}", s["params"], k, "params", "parameter count", text=f'{s["params"]:,}')
    val(f"gflop_{run}", s["flops_per_example"] / 1e9, k, "flops_per_example", "GFLOP per example",
        text=f'{s["flops_per_example"] / 1e9:.2f}')
    val(f"examples_{run}", s["examples_seen"], k, "examples_seen", "training examples", text=f'{s["examples_seen"]:,}')
    val(f"steps_{run}", s["steps_done"], k, "steps_done", "training steps", text=f'{s["steps_done"]:,}')
    val(f"lr_{run}", s["lr"], k, "lr", "peak learning rate")
    val(f"probe_{run}", s["causal_probe_dlogit"], k, "causal_probe_dlogit", "causality probe max |d logit|")
    val(f"gate_{run}", s["gate_copy"], k, "gate_copy", "copy gate", text=f'{s["gate_copy"]} ({s["gate_copy_detail"]})')
    assert set(s["oracle_ceiling"].values()) == {1.0}
val("oracle_all_runs", 1.0, "a1_sum", "oracle_ceiling of all five summary_toy.json files", "token-only oracle ceiling", text="1.000")
val("flop_ratio_dense_loop", SUM["d3_sum"]["flops_per_example"] / SUM["a1_sum"]["flops_per_example"], "d3_sum",
    "flops_per_example / a1 flops_per_example", "dense FLOPs over loop FLOPs",
    text=f'{SUM["d3_sum"]["flops_per_example"] / SUM["a1_sum"]["flops_per_example"]:.2f}')
val("param_ratio_dense_loop", SUM["d3_sum"]["params"] / SUM["a1_sum"]["params"], "d3_sum", "params / a1 params",
    "dense parameters over loop parameters", text=f'{SUM["d3_sum"]["params"] / SUM["a1_sum"]["params"]:.1f}')
val("flop_ratio_mem_loop", SUM["sum_sum"]["flops_per_example"] / SUM["a1_sum"]["flops_per_example"], "sum_sum",
    "flops_per_example / looped_clean_flops_per_example", "memory-arm FLOPs over loop FLOPs",
    text=f'{SUM["sum_sum"]["flops_per_example"] / SUM["a1_sum"]["flops_per_example"]:.4f}')
val("mem_params", SUM["sum_sum"]["memory_params"], "sum_sum", "memory_params", "parameters of the memory module",
    text=f'{SUM["sum_sum"]["memory_params"]:,}')
val("moe_loop0", SUM["a1_sum"]["moe"], "a1_sum", "moe", "looped_clean built with MoE layers")
val("moe_dense_probe", SUM["d3_sum"]["causal_probe_dlogit_sparse_moe"], "d3_sum", "causal_probe_dlogit_sparse_moe",
    "sparse-MoE probe value (present only for arms with MoE layers)", text=f'{SUM["d3_sum"]["causal_probe_dlogit_sparse_moe"]:.1e}')
val("tokens_loop0", int(SUM["a1_sum"]["tokens_per_example"]), "a1_sum", "tokens_per_example", "model-input tokens per example at N=12")
val("dense_layers", SUM["d3_sum"]["dense_layers"], "d3_sum", "dense_layers", "layers of the dense arm")
val("init_n_res", SUM["a1_sum"]["init_n_res"], "a1_sum", "init_n_res", "block count used for the residual init of both arms (--residual-init match)")
assert SUM["d3_sum"]["init_n_res"] == SUM["a1_sum"]["init_n_res"]
for _st, _ev, _tag in [("standard", 8, "std8"), ("standard", 12, "std12"), ("standard", 20, "std20")]:
    _e = LE[(LE.set == _st) & (LE.eval_vars == _ev)]
    val(f"emax_{_tag}", int(_e.n_edges.max()), "loop_ex", f"set={_st}, eval_vars={_ev}; max n_edges", "largest edge count in the set")
val("loop0_nondesc_to_target", SUM["a1_sum"]["steps_to_target"].get("nondesc", "not reached"), "a1_sum", "steps_to_target.nondesc", "first eval step with nondesc >= 0.99")
sa = json.load(open(path("loop_json")))["saved_args"]
for a in ["batch", "weight_decay", "warmup", "grad_clip", "r", "toy_vars", "toy_max_edges", "toy_values", "eval_seed",
          "eval_per_stratum", "copy_gate", "preset", "bf16"]:
    val(f"arg_{a}", sa[a], "loop_json", f"saved_args.{a}", "run setting saved in the checkpoint")
sd = json.load(open(path("dense_json")))["saved_args"]
diff = sorted(k for k in set(sa) | set(sd) if sa.get(k) != sd.get(k))
val("args_differing", ", ".join(diff), "dense_json", "saved_args compared with the loop's", "run settings that differ between the two arms")

# --------------------------------------------- headline: loop seed 0 against dense
for run, (src, ex) in EX.items():
    for st, ev, tag in [("standard", 8, "std8"), ("standard", 12, "std12"), ("standard", 20, "std20"), ("multipath", 12, "mp")]:
        e = ex[(ex.set == st) & (ex.eval_vars == ev)]
        prop(f"{run}_{tag}_all", e.correct.sum(), len(e), src, f"set={st}, eval_vars={ev}; correct", "accuracy, whole set")
        for s in (STRATA if st == "standard" else HOPS):
            q = e[e.hop_stratum == s]
            prop(f"{run}_{tag}_{s}", q.correct.sum(), len(q), src, f"set={st}, eval_vars={ev}, hop_stratum={s}; correct", "accuracy")
        for lab, m in [("P1", e.P == 1), ("P2", e.P == 2), ("P3p", e.P >= 3)]:
            q = e[m]
            prop(f"{run}_{tag}_{lab}", q.correct.sum(), len(q), src, f"set={st}, eval_vars={ev}, {lab} (P=1 includes self queries); correct", "accuracy by P stratum")
    e = ex[(ex.set == "standard") & (ex.eval_vars == 20)]
    for lab, m in [("ylt12", e.y < 12), ("yge12", e.y >= 12)]:
        for s in ["nondesc", "self"]:
            q = e[m & (e.hop_stratum == s)]
            prop(f"{run}_std20_{s}_{lab}", q.correct.sum(), len(q), src,
                 f"standard N=20, hop_stratum={s}, queried variable index {lab}; correct", "accuracy by whether the queried variable token was seen in training")
e20 = LE[(LE.set == "standard") & (LE.eval_vars == 20) & LE.hop_stratum.isin(HOPS)]
prop("n20_hop_y_unseen", (e20.y >= 12).sum(), len(e20), "loop_ex", "standard N=20, hop strata; y >= 12",
     "share of N=20 descendant queries whose queried variable has an untrained token")

# run-log rows against the rescore (reproduction control)
for run, jk in [("loop0", "loop_json"), ("dense", "dense_json")]:
    c = json.load(open(path(jk)))["run_eval_check"]
    val(f"repro_{run}", f'{c["rows_identical"]}/{c["rows_compared"]}', jk, "run_eval_check.rows_identical / rows_compared",
        "final eval rows of the training run reproduced exactly by the rescore")
    val(f"repro_{run}_diff", "; ".join(f'N={d["eval_vars"]} {d["stratum"]}: {d["run_acc"]} vs {d["rescore_acc"]}' for d in c["differences"]) or "none",
        jk, "run_eval_check.differences", "rows that differ")
jl = json.load(open(path("loop_json")))
val("readout_max_dlogit", max(v["last_pass_dlogit"] for v in jl["readout_checks"].values()), "loop_json",
    "max readout_checks.*.last_pass_dlogit", "largest gap between last-pass readout logits and model logits",
    text=f'{max(v["last_pass_dlogit"] for v in jl["readout_checks"].values()):.1e}')
val("readout_last_eq_model", min(v["last_pass_equals_model_answer"] for v in jl["readout_checks"].values()), "loop_json",
    "min readout_checks.*.last_pass_equals_model_answer", "last-pass readout equals model answer")
val("controls_passed_loop0", jl["controls_passed"], "loop_json", "controls_passed", "all rescore controls passed")
val("probe_rescore_loop0", jl["causal_probe_dlogit"], "loop_json", "causal_probe_dlogit", "causality probe at rescore")
val("probe_rescore_dense", json.load(open(path("dense_json")))["causal_probe_dlogit"], "dense_json", "causal_probe_dlogit", "causality probe at rescore")

# ------------------------------------------- rescore by path count and longest path
INV = {1: 1, 2: 3, 3: 2, 4: 4}
POOL = "N=12, standard + multipath sets pooled, hop strata, delta != 0"
for run, (src, ex) in EX.items():
    q = ex[(ex.eval_vars == 12) & ex.hop_stratum.isin(HOPS) & (ex.delta != 0)].copy()
    q["c"] = [((m - zy) * INV[d]) % 5 for m, zy, d in zip(q.model_answer, q.copy_answer, q.delta)]  # implied path count mod 5
    q["off"] = (q.c - q.P) % 5
    val(f"{run}_pool_n", len(q), src, POOL, "queries in the pooled path-count analysis", text=f"{len(q):,}")
    prop(f"{run}_pool_all", q.correct.sum(), len(q), src, POOL, "accuracy on the pooled set")
    for p in range(1, 8):
        m = (q.P == p) if p < 7 else (q.P >= 7)
        prop(f"{run}_P{p}", q[m].correct.sum(), m.sum(), src, f"{POOL}, P{'=' if p < 7 else '>='}{p}", "accuracy by path count")
    for l in range(1, 7):
        m = (q.L == l) if l < 6 else (q.L >= 6)
        prop(f"{run}_L{l}", q[m].correct.sum(), m.sum(), src, f"{POOL}, L{'=' if l < 6 else '>='}{l}", "accuracy by longest path")
    for st in ["standard", "multipath"]:
        for p, m in [("P1", q.P == 1), ("P2", q.P == 2), ("P3p", q.P >= 3)]:
            qq = q[m & (q.set == st)]
            if len(qq):
                prop(f"{run}_{st}_dnz_{p}", qq.correct.sum(), len(qq), src, f"N=12, set={st}, hop strata, delta != 0, {p}", "accuracy by P, one set")
    w = q[q.correct == 0]
    w2 = w[w.P == 2]
    prop(f"{run}_P2err_c1", (w2.c == 1).sum(), len(w2), src, f"{POOL}, P=2, wrong; implied count == 1 (the single-shift answer)",
         "share of P=2 errors that answer as if there were one path")
    prop(f"{run}_P2err_c0", (w2.c == 0).sum(), len(w2), src, f"{POOL}, P=2, wrong; implied count == 0 (the copy answer)", "share of P=2 errors equal to copy")
    wm = w[w.P >= 2]
    prop(f"{run}_Pge2err_off1", wm.off.isin([1, 4]).sum(), len(wm), src, f"{POOL}, P>=2, wrong; implied count == P+-1 mod 5", "share of multi-path errors off by one")
    prop(f"{run}_Pge2err_under", (wm.off == 4).sum(), len(wm), src, f"{POOL}, P>=2, wrong; implied count == P-1 mod 5", "share of multi-path errors that under-count by one")
    prop(f"{run}_Pge2err_over", (wm.off == 1).sum(), len(wm), src, f"{POOL}, P>=2, wrong; implied count == P+1 mod 5", "share of multi-path errors that over-count by one")
    w1 = w[w.P == 1]
    prop(f"{run}_P1err_c2", (w1.c == 2).sum(), len(w1), src, f"{POOL}, P=1, wrong; implied count == 2", "share of single-path errors that answer two paths")
    prop(f"{run}_P1err_c0", (w1.c == 0).sum(), len(w1), src, f"{POOL}, P=1, wrong; implied count == 0 (copy)", "share of single-path errors equal to copy")
    m2 = q[q.P >= 2]
    prop(f"{run}_Pge2_c1", (m2.c == 1).sum(), len(m2), src, f"{POOL}, P>=2; implied count == 1", "share of multi-path queries answered as one path")
qs = LE[(LE.eval_vars == 12) & (LE.hop_stratum != "nondesc") & (LE.delta != 0) & (LE.P == 1) & (LE.set == "standard")]
prop("loop0_P1_with_self", qs.correct.sum(), len(qs), "loop_ex", "standard N=12, delta != 0, P=1 INCLUDING self queries",
     "the cells-file P=1 stratum, which counts self queries")

# ------------------------------------------------------------------ per-pass readout
PS = pd.read_csv(path("loop_pass"))


def passrow(model, st, stratum, target, p):
    r = PS[(PS.model == model) & (PS.set == st) & (PS.eval_vars == 12) & (PS.stratum == stratum) & (PS.target == target) & (PS["pass"] == p)]
    assert len(r) == 1
    return r.iloc[0]


for p in range(1, 5):
    for model, tag in [("checkpoint", "ro"), ("untrained", "ro_untrained")]:
        for st, stag in [("multipath", "mp"), ("standard", "std12")]:
            r = passrow(model, st, "all", "answer", p)
            prop(f"{tag}_{stag}_all_p{p}", k_from_acc(r.agree, r.n), r.n, "loop_pass",
                 f"model={model}, set={st}, eval_vars=12, stratum=all, target=answer, pass={p}", "per-pass readout agreement with the answer")
    for ls, ltag in [("L=2", "L2"), ("L=3", "L3"), ("L=4", "L4"), ("L>=5", "L5p"), ("P=2", "P2"), ("P>=3", "P3p")]:
        r = passrow("checkpoint", "multipath", ls, "answer", p)
        prop(f"ro_mp_{ltag}_p{p}", k_from_acc(r.agree, r.n), r.n, "loop_pass",
             f"model=checkpoint, set=multipath, stratum={ls}, target=answer, pass={p}", "per-pass readout agreement with the answer")
    r = passrow("checkpoint", "multipath", "all", "model_final", p)
    prop(f"ro_mp_final_p{p}", k_from_acc(r.agree, r.n), r.n, "loop_pass",
         f"model=checkpoint, set=multipath, stratum=all, target=model_final, pass={p}", "per-pass readout agreement with the model's own final answer")
for ls, ltag, ks in [("L=3", "L3", [1, 2]), ("L=4", "L4", [1, 2, 3]), ("L>=5", "L5p", [1, 2, 3, 4])]:
    for k in ks:
        for p in range(1, 5):
            r = passrow("checkpoint", "multipath", ls, f"paths_le_{k}", p)
            prop(f"ro_mp_{ltag}_le{k}_p{p}", k_from_acc(r.agree, r.n), r.n, "loop_pass",
                 f"model=checkpoint, set=multipath, stratum={ls}, target=paths_le_{k}, pass={p}",
                 "per-pass readout agreement with the answer truncated to paths of length <= k")

# -------------------------------------------- loop seed 1 and the D2 memory arms
EV = {"loop1": "s1_eval", "sum": "sum_eval", "mean": "mean_eval"}
for run, k in EV.items():
    d = pd.read_csv(path(k))
    step = int(d.step.max())
    for metric, tag, strata in [("answer", "std12", ["all"] + STRATA + ["P=1", "P=2", "P>=3"]),
                                ("answer_multipath", "mp", ["all"] + HOPS + ["P=2", "P>=3"])]:
        q = final_rows(d, metric)
        for s in strata:
            lab = {"P=1": "P1", "P=2": "P2", "P>=3": "P3p"}.get(s, s)
            prop(f"{run}_{tag}_{lab}", k_from_acc(q.loc[s, "acc"], q.loc[s, "n"]), q.loc[s, "n"], k,
                 f"step={step}, metric={metric}, eval_vars=12, n_loops=4, stratum={s}", "final training-time evaluation row")
    q = final_rows(d, "answer", ev=20)
    for s in STRATA:
        prop(f"{run}_std20_{s}", k_from_acc(q.loc[s, "acc"], q.loc[s, "n"]), q.loc[s, "n"], k,
             f"step={step}, metric=answer, eval_vars=20, n_loops=4, stratum={s}", "final training-time evaluation row")
    t = d[(d.metric == "answer_multipath") & (d.eval_vars == 12) & (d.stratum == "all") & (d.n_loops == 4)].sort_values("step")
    val(f"{run}_mp_n_evals", len(t), k, "metric=answer_multipath, stratum=all, all steps", "number of evaluations during training")
    val(f"{run}_mp_max", float(t.acc.max()), k, "metric=answer_multipath, stratum=all; max over steps", "largest multi-path accuracy at any evaluation",
        text=f"{t.acc.max():.3f}")
    val(f"{run}_mp_max_step", int(t.loc[t.acc.idxmax(), "step"]), k, "step of that maximum", "step of the largest multi-path accuracy")
    a = t[t.step == 10000].acc.iloc[0]
    val(f"{run}_mp_at10k", float(a), k, "metric=answer_multipath, stratum=all, step=10000", "multi-path accuracy at step 10000", text=f"{a:.3f}")
# the same multi-path set in every run
ns = {k: final_rows(pd.read_csv(path(k)), "answer_multipath").n.to_dict() for k in ["loop_eval", "dense_eval", "s1_eval", "sum_eval", "mean_eval"]}
assert all(v == ns["loop_eval"] for v in ns.values()), ns
cb = {k: final_rows(pd.read_csv(path(k)), "answer_multipath").copy_baseline.round(4).to_dict() for k in ["loop_eval", "dense_eval", "s1_eval", "sum_eval", "mean_eval"]}
assert all(v == cb["loop_eval"] for v in cb.values()), cb
# rescore eval rows of loop seed 0 equal the example-level counts
q = final_rows(pd.read_csv(path("loop_eval")), "answer_multipath")
assert k_from_acc(q.loc["all", "acc"], q.loc["all", "n"]) == ROWS["loop0_mp_all"]["k"]

val("seed_gap_mp_points", round(100 * (ROWS["loop0_mp_all"]["value"] - ROWS["loop1_mp_all"]["value"])), "s1_eval",
    "loop seed 0 minus loop seed 1, multi-path set, all (seed 0 from the loop rescore examples file)",
    "difference between the two looped_clean seeds in percentage points")

# ----------------------------------------------------------------------------- write
cols = ["key", "kind", "k", "n", "value", "wilson_lo", "wilson_hi", "text", "source", "selector", "description"]
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in ROWS.values():
        r = dict(r)
        for c in ("value", "wilson_lo", "wilson_hi"):
            if isinstance(r[c], float):
                r[c] = f"{r[c]:.6g}"
        w.writerow(r)
print(f"{len(ROWS)} quantities -> {OUT}")
