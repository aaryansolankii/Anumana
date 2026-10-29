"""Summarise toy-stage runs: one row per arm, mean ± std over seeds.

Reads results/dense_long/logs/toy_*.csv (one file per run), takes each run's final
evaluation row, and compares arms on the held-out metrics only.
"""
import glob
import pandas as pd

METRICS = ["toy_answer_acc", "toy_acc_hop1", "toy_acc_hop2", "toy_acc_hop3plus",
           "eval_lm", "expected_depth", "align_gap"]

runs = []
for path in sorted(glob.glob("results/dense_long/logs/toy_*.csv")):
    df = pd.read_csv(path)
    ev = df.dropna(subset=["toy_answer_acc"])        # rows that carry an evaluation
    last = ev.iloc[-1]                                # final evaluation of the run
    hit = ev[ev["toy_answer_acc"] >= 0.99]            # when did it first reach 99%?
    runs.append({
        "arm": last["arm"], "seed": int(last["seed"]), "final_step": int(last["step"]),
        "step_to_99": int(hit["step"].iloc[0]) if len(hit) else None,
        **{m: last.get(m) for m in METRICS},
    })

if not runs:
    raise SystemExit("no logs matched results/dense_long/logs/toy_*.csv -- download them from the Modal volume first")

per_run = pd.DataFrame(runs).sort_values(["arm", "seed"])
pd.set_option("display.width", 200)
print("Per run:\n", per_run.to_string(index=False), "\n")

summary = per_run.groupby("arm")[METRICS + ["step_to_99"]].agg(["mean", "std"]).round(4)
print("Per arm (mean, std over seeds):\n", summary.to_string())
per_run.to_csv("results/toy_per_run.csv", index=False)
summary.to_csv("results/toy_summary.csv")