
"""Parameters and measured forward FLOPs of looped_clean and looped_clean_ws on the real small preset,
with run_plan_v9.md's $COMMON task flags, measured the way run_one measures them."""
import sys, os, json, gc
sys.path.insert(0, os.path.abspath("v91"))
import numpy as np, torch
torch.set_num_threads(3)
import train as T
out = {}
for ew in ("unit", "shown"):
    for ws_mlp in ("slot", "token"):
        a = T.build_parser().parse_args(["--task", "toy", "--preset", "small", "--batch", "512", "--toy-vars", "12",
            "--toy-values", "5", "--toy-max-edges", "24", "--edge-weights", ew, "--eval-vars", "20",
            "--eval-per-stratum", "200", "--residual-init", "match", "--weight-decay", "0.1", "--warmup", "300",
            "--ws-mlp", ws_mlp])
        a.harness_version = T.HARNESS_VERSION
        if a.r is None:
            a.r = 6 if a.preset.endswith("_r6") else 4          # main()'s default
        sizes = sorted({a.toy_vars, *a.eval_vars})
        fmt = dict(edge_order=a.edge_order, hide_order=a.hide_order, cot=False, vocab_vars=max(sizes),
                   cot_layout=a.cot_layout, edge_weights=a.edge_weights)
        world = T.SCMWorld(a.toy_vars, a.toy_values, a.toy_max_edges, **fmt)
        max_seq = max(T.SCMWorld(n, a.toy_values, int(round(a.toy_max_edges * (n / a.toy_vars))), **fmt).seq_len for n in sizes)
        cfg = T.build_config(a, world, max_seq_len=max_seq)
        pb = world.sample(np.random.default_rng(0), 64)
        px = world.model_input(pb["input_ids"][:1], torch.full_like(pb["ans_cue"][:1], world.ans_cue_pos))
        for arm in (("looped_clean", "looped_clean_ws") if ws_mlp == "slot" else ("looped_clean_ws",)):
            T.seed_everything(0)
            model, meta = T.build_model(arm, cfg, a, torch.device("cpu"))
            f = T.measure_flops_per_example(model, px, **T.fwd_kwargs(arm, world, px, cfg, a))
            key = f"{ew}/{arm}" + ("" if ws_mlp == "slot" else "/ws-mlp-token")
            out[key] = {"params": meta["params"], "gflop_per_example": f / 1e9, "model_input_T": int(px.shape[1]),
                        "seq_len": world.seq_len, "r": a.r, "n_slots": meta.get("n_slots"),
                        "workspace_params": meta.get("workspace_params"), "init_n_res": meta["init_n_res"],
                        "d_model": cfg.backbone.d_model, "prelude/core/coda": [cfg.backbone.n_prelude_layers,
                        cfg.backbone.n_core_layers, cfg.backbone.n_coda_layers], "tag": T.run_tag("toy", arm, 0, a)}
            print(key, out[key], flush=True)
            del model; gc.collect()
json.dump(out, open("flops_v91.json", "w"), indent=1)
