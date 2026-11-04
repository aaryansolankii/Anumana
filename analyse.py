"""analyse.py -- per-stratum tables from the harness's long-format eval CSVs.

Reads every results/<run>/logs/eval_toy_*.csv you point it at (one row per
step x eval world x stratum, written by EvalLogger in train.py) and prints:

  A. final accuracy per stratum, in-distribution world  (N = training size)
  B. final accuracy per stratum, OOD world              (N = eval-vars)
  C. the hop strata with Wilson 95% intervals and the copy baseline
  D. learning curve of hop3plus accuracy, step by step
  E. per-arm mean / std over seeds for the hop strata

usage:
    python analyse.py results/r3/logs
    python analyse.py results/r3/logs results/r4/logs      (several rounds)
"""
import glob
import pathlib
import sys

import pandas as pd

STRATA = ["all", "nondesc", "self", "hop1", "hop2", "hop3plus"]
HOPS = ["hop1", "hop2", "hop3plus"]

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda v: f"{v:.3f}")


def load(dirs):
    frames = []
    for d in dirs:
        for f in sorted(glob.glob(str(pathlib.Path(d) / "eval_toy_*.csv"))):
            df = pd.read_csv(f)
            df["run"] = pathlib.Path(d).resolve().parent.name
            frames.append(df)
    if not frames:
        sys.exit(f"no eval_toy_*.csv under {dirs}")
    df = pd.concat(frames, ignore_index=True)
    # looped arms log one row set per n_loops; keep the depth they were trained at.
    # dense arms leave n_loops empty (NaN after read_csv).
    df = df[df["n_loops"].isna() | (df["n_loops"] == df["train_loops"])]
    # a run label that keeps the 5x dense run apart from the equal-steps one
    last = df.groupby(["run", "arm", "seed"])["step"].transform("max")
    df["arm_steps"] = df["run"] + "/" + df["arm"] + " @" + last.astype(int).astype(str)
    df["label"] = df["run"] + "/" + df["arm"] + " s" + df["seed"].astype(str) + " @" + last.astype(int).astype(str)
    df["final"] = df["step"] == last
    return df


def table_final(df, eval_vars):
    d = df[df["final"] & (df["eval_vars"] == eval_vars)]
    piv = d.pivot_table(index="label", columns="stratum", values="acc")
    return piv.reindex(columns=[s for s in STRATA if s in piv.columns])


def table_ci(df, eval_vars):
    d = df[df["final"] & (df["eval_vars"] == eval_vars) & df["stratum"].isin(HOPS)]
    d = d.assign(cell=d.apply(
        lambda r: f"{r.acc:.3f} [{r.wilson_lo:.2f},{r.wilson_hi:.2f}] n={int(r.n)}", axis=1))
    piv = d.pivot_table(index="label", columns="stratum", values="cell", aggfunc="first")
    piv = piv.reindex(columns=[s for s in HOPS if s in piv.columns])
    base = d.groupby("stratum")["copy_baseline"].first().reindex(HOPS)
    piv.loc["copy baseline"] = [f"{base[s]:.3f}" for s in piv.columns]
    chance = d["chance"].iloc[0]
    piv.loc["chance"] = [f"{chance:.3f}"] * len(piv.columns)
    return piv


def table_curve(df, eval_vars, stratum="hop3plus"):
    d = df[(df["eval_vars"] == eval_vars) & (df["stratum"] == stratum)]
    return d.pivot_table(index="step", columns="label", values="acc")


def table_seeds(df, eval_vars):
    d = df[df["final"] & (df["eval_vars"] == eval_vars) & df["stratum"].isin(HOPS + ["all"])]
    g = d.groupby(["arm_steps", "stratum"])["acc"].agg(["mean", "std", "count"])
    return g.unstack("stratum").reindex(columns=["all"] + HOPS, level=1)


def main(dirs):
    df = load(dirs)
    worlds = sorted(df["eval_vars"].unique())
    train_n = int(df["train_vars"].iloc[0])
    for n in worlds:
        kind = "in-distribution" if n == train_n else "OOD"
        print(f"\n=== A/B. final accuracy per stratum -- N={n} ({kind}) ===")
        print(table_final(df, n))
    for n in worlds:
        print(f"\n=== C. hop strata with Wilson 95% intervals -- N={n} ===")
        print(table_ci(df, n).to_string())
    print(f"\n=== D. hop3plus learning curve -- N={train_n} ===")
    print(table_curve(df, train_n))
    for n in worlds:
        print(f"\n=== E. per-arm mean/std over seeds -- N={n} ===")
        print(table_seeds(df, n))


if __name__ == "__main__":
    main(sys.argv[1:] or ["results/r3/logs"])