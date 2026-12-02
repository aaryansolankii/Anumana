
"""Fingerprint every arm of a train.py tree: sha256 of the fp32 logits on a fixed
toy batch, parameter count, and the torch RNG state after the build."""
import sys, os, json, hashlib, copy
tree, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.abspath(tree))
import numpy as np, torch
torch.set_num_threads(2)
import train as T
res = {}
for ew in ("shown", "unit"):
    for out_init in ("zero", "scaled"):
        a = T.build_parser().parse_args(["--task", "toy", "--preset", "tiny", "--edge-weights", ew,
                                         "--out-init", out_init])
        T.apply_smoke_defaults(a); a.harness_version = T.HARNESS_VERSION
        for arm in T.ARMS:
            world = T.SCMWorld(a.toy_vars, a.toy_values, a.toy_max_edges,
                               vocab_vars=max([a.toy_vars] + list(a.eval_vars)), cot=(arm == "dense_cot"),
                               edge_weights=a.edge_weights)
            cfg = T.build_config(a, world, max_seq_len=world.seq_len)
            T.seed_everything(0)
            model, meta = T.build_model(arm, cfg, a, torch.device("cpu"))
            rng_h = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()[:16]
            iv = (T.InterventionEncoder(cfg.causal.n_vars, a.toy_values, cfg.causal.d_var)
                  if arm == "grounded" else None)
            ids = world.sample(np.random.default_rng(5), 4)["input_ids"]
            model.eval()
            with torch.no_grad():
                lg = model(ids, **T.fwd_kwargs(arm, world, ids, cfg, a, iv))["logits"].float()
            res[f"{ew}/{out_init}/{arm}"] = {"logits_sha": hashlib.sha256(lg.numpy().tobytes()).hexdigest()[:24],
                                  "params": meta["params"], "rng_after_build": rng_h,
                                  "tag": T.run_tag("toy", arm, 0, a)}
json.dump(res, open(out, "w"), indent=1)
print(len(res), "fingerprints ->", out)
