"""leak_audit.py -- does any arm read the answer token it is asked to predict?

The toy evaluation is teacher-forced: the full sequence, INCLUDING the answer
token at world.ans_pos, is fed to the model and the logit at world.ans_cue_pos
is scored. That is only valid if every arm is strictly causal. GlobalWorkspace
(carma/workspace.py) writes slots from ALL T positions with no causal mask and
broadcasts them back to every position, so workspace arms are not.

Two modes, both read-only (no training, nothing is written except the CSV):

  python leak_audit.py --init [train.py flags]
      Fresh models for every non-CoT arm. Changes ONLY the answer token and
      reports max |delta logit| at the ANS cue and over all positions before the
      answer. A causal arm gives exactly 0.0.

  python leak_audit.py --ckpt checkpoints/toy_dense_workspace_seed0_latest.pt [--out audit.csv]
      A trained checkpoint, scored on the SAME fixed stratified eval sets as
      train.py (same --eval-seed / --eval-per-stratum / --eval-vars saved in the
      checkpoint), under three inputs:
        true      the sequence as train.py scores it
        corrupt   answer token replaced by a different, uniformly drawn value
        pad       answer token replaced by PAD
      A causal model gives identical predictions in all three. A model that reads
      the answer shows acc_corrupt << acc_true and follow_corrupt ~ acc_true.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import torch

import train as T


def _worlds(args, arm):
    eval_sizes = sorted({args.toy_vars, *args.eval_vars})
    fmt = dict(edge_order=args.edge_order, hide_order=args.hide_order,
               cot=(arm == "dense_cot"), vocab_vars=max(eval_sizes))
    world = T.SCMWorld(args.toy_vars, args.toy_values, args.toy_max_edges, **fmt)
    ew = {n: T.SCMWorld(n, args.toy_values, int(round(args.toy_max_edges * (n / args.toy_vars))), **fmt)
          for n in eval_sizes}
    return world, ew


def _fwd_kwargs(world, ids, cfg, args, is_carma):
    if not is_carma:
        return {}
    return {"n_steps": args.r, "a_given": world.graph_tokens(ids, n_out=cfg.causal.n_vars)}


@torch.no_grad()
def audit_init(args, device, n_examples=16, seed=0):
    rows = []
    for arm in [a for a in T.ARMS if a != "dense_cot"]:
        world, ew = _worlds(args, arm)
        cfg = T.build_config(args, world, max_seq_len=max(w.seq_len for w in ew.values()))
        torch.manual_seed(seed)
        model, _ = T.build_model(arm, cfg, args, device)
        model.eval()
        is_carma = arm in T.LOOPED_ARMS
        ids = world.sample(np.random.default_rng(seed), n_examples)["input_ids"].to(device)
        a, c = world.ans_pos, world.ans_cue_pos
        alt = ids.clone()
        alt[:, a] = world.VAL0 + (ids[:, a] - world.VAL0 + 1) % world.K
        l0 = model(ids, **_fwd_kwargs(world, ids, cfg, args, is_carma))["logits"]
        l1 = model(alt, **_fwd_kwargs(world, alt, cfg, args, is_carma))["logits"]
        d_cue = float((l0[:, c] - l1[:, c]).abs().max())
        d_pre = float((l0[:, :a] - l1[:, :a]).abs().max())
        rows.append({"arm": arm, "max_dlogit_ans_cue": d_cue, "max_dlogit_before_answer": d_pre,
                     "causal": d_pre == 0.0})
        print(f"{arm:16s} ANS cue {d_cue:.3e}   all positions < answer {d_pre:.3e}   "
              f"{'causal' if d_pre == 0.0 else 'READS FUTURE TOKENS'}", flush=True)
        del model
    return rows


@torch.no_grad()
def audit_ckpt(path, device, batch=256, seed=0):
    state = torch.load(path, map_location=device, weights_only=False)
    args = argparse.Namespace(**state["args"])
    arm = state["arm"]
    if arm == "dense_cot":
        print("dense_cot blanks everything from the CHAIN marker before generating; the answer "
              "token is never in its input at evaluation. Nothing to audit.")
        return []
    world, ew = _worlds(args, arm)
    cfg = T.build_config(args, world, max_seq_len=max(w.seq_len for w in ew.values()))
    model, _ = T.build_model(arm, cfg, args, device)
    model.load_state_dict(state["model"])
    model.eval()
    interv = None
    if state.get("interv") is not None:
        interv = T.InterventionEncoder(cfg.causal.n_vars, args.toy_values, cfg.causal.d_var).to(device)
        interv.load_state_dict(state["interv"])
        interv.eval()
    is_carma = arm in T.LOOPED_ARMS
    gen = torch.Generator().manual_seed(seed)
    rows = []
    for n, w in ew.items():
        es = T.StratifiedEvalSet(w, n_per=args.eval_per_stratum, seed=args.eval_seed)
        res = {k: [] for k in ("true", "corrupt", "follow", "pad", "strat")}
        for b, st in es.batches(batch, device):
            ids, ans = b["input_ids"], b["answer"]
            wrong = ((ans.cpu() + 1 + torch.randint(0, w.K - 1, ans.shape, generator=gen)) % w.K).to(device)
            x_c = ids.clone(); x_c[:, w.ans_pos] = w.VAL0 + wrong
            x_p = ids.clone(); x_p[:, w.ans_pos] = w.PAD
            p_t = T._answer_predictions(model, ids, w, is_carma, cfg, args, interv)
            p_c = T._answer_predictions(model, x_c, w, is_carma, cfg, args, interv)
            p_p = T._answer_predictions(model, x_p, w, is_carma, cfg, args, interv)
            res["true"].append((p_t == ans).cpu()); res["corrupt"].append((p_c == ans).cpu())
            res["follow"].append((p_c == wrong).cpu()); res["pad"].append((p_p == ans).cpu())
            res["strat"].append(st.cpu())
        r = {k: torch.cat(v) for k, v in res.items()}
        for i, nm in enumerate(["all"] + es.names):
            m = torch.ones_like(r["strat"], dtype=torch.bool) if nm == "all" else (r["strat"] == i - 1)
            cnt = int(m.sum())
            if cnt == 0:
                continue
            row = {"ckpt": os.path.basename(path), "arm": arm, "seed": state.get("seed"),
                   "step": state.get("step"), "eval_vars": n, "stratum": nm, "n": cnt}
            for key in ("true", "corrupt", "follow", "pad"):
                k = int(r[key][m].sum())
                lo, hi = T.wilson_interval(k, cnt)
                row[f"acc_{key}" if key != "follow" else "follow_corrupt"] = round(k / cnt, 4)
                row[f"{key}_wilson"] = f"[{lo:.3f},{hi:.3f}]"
            rows.append(row)
            print(f"N={n:<3d} {nm:9s} n={cnt:<5d} true {row['acc_true']:.3f}  corrupt {row['acc_corrupt']:.3f}  "
                  f"follows-corrupt {row['follow_corrupt']:.3f}  pad {row['acc_pad']:.3f}", flush=True)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", action="store_true")
    p.add_argument("--ckpt", nargs="*", default=[])
    p.add_argument("--out", default="leak_audit.csv")
    p.add_argument("--device", default="cpu")
    known, rest = p.parse_known_args(argv)
    device = torch.device(known.device)
    rows = []
    if known.init:
        targs = T.build_parser().parse_args(["--task", "toy", "--device", known.device] + rest)
        if targs.r is None:
            targs.r = T.PRESET_DEFAULT_R.get(targs.preset, 4)
        rows += audit_init(targs, device)
    for c in known.ckpt:
        print(f"\n== {c}")
        rows += audit_ckpt(c, device)
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(known.out, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)
        print(f"\nwrote {known.out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
