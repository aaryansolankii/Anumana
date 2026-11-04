"""maze_curve.py -- learning curves for the procedural tasks (maze / sudoku / arith).

Every batch is freshly generated, so the per-batch exact-match in the training
CSV is already a held-out measure. This prints, per run:
  * exact-match accuracy at a grid of steps (smoothed over a window of rows)
  * the first step at which smoothed exact-match reaches 0.99 ("step_to_99")
  * the same for the hardest stratum (longest paths)

usage:  python maze_curve.py results/mz1/logs   [more dirs...]
"""
import pathlib
import sys

import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda v: f"{v:.3f}")

GRID = [0, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000]
WINDOW = 10            # rows (logged every 10 steps -> ~100-step window)


def load(dirs):
    frames = []
    for d in dirs:
        for f in sorted(pathlib.Path(d).rglob("*.csv")):
            if f.name.startswith("eval_") or not f.name.split("_")[0] in ("maze", "sudoku", "arith"):
                continue
            df = pd.read_csv(f)
            if "task_exact_acc" not in df.columns:
                continue
            df["label"] = f"{pathlib.Path(d).resolve().parent.name}/{df['arm'].iloc[0]} s{df['seed'].iloc[0]}"
            frames.append(df)
    if not frames:
        sys.exit(f"no procedural training CSVs under {dirs}")
    return pd.concat(frames, ignore_index=True)


def smoothed(df, col):
    out = {}
    for label, g in df.groupby("label"):
        g = g.sort_values("step")
        s = g[col].astype(float).rolling(WINDOW, min_periods=1).mean()
        out[label] = pd.Series(s.values, index=g["step"].values)
    return out


def at_grid(curves):
    rows = {}
    for label, s in curves.items():
        rows[label] = {st: s[s.index <= st].iloc[-1] if (s.index <= st).any() else float("nan") for st in GRID}
    return pd.DataFrame(rows).T


def step_to(curves, thr=0.99):
    out = {}
    for label, s in curves.items():
        hit = s[s >= thr]
        out[label] = int(hit.index[0]) if len(hit) else None
    return pd.Series(out, name=f"step_to_{int(thr*100)}")


def main(dirs):
    df = load(dirs)
    hardest = [c for c in df.columns if c.startswith("task_exact_len") or c.startswith("task_exact_blanks") or c.startswith("task_exact_dig")]
    hardest = sorted(hardest)[-1] if hardest else None

    print("=== exact-match (all examples), smoothed, at steps ===")
    c = smoothed(df, "task_exact_acc")
    print(at_grid(c))
    print()
    print(step_to(c, 0.99).to_string())
    if hardest:
        print(f"\n=== exact-match on hardest stratum: {hardest} ===")
        ch = smoothed(df.dropna(subset=[hardest]), hardest)
        print(at_grid(ch))
        print()
        print(step_to(ch, 0.99).to_string())


if __name__ == "__main__":
    main(sys.argv[1:] or ["results/mz1/logs"])