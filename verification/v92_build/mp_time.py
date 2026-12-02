
import sys, os, time, json
sys.path.insert(0, os.path.abspath("v92"))
import numpy as np, torch
import train as T
w = T.SCMWorld(12, 5, 24, vocab_vars=20, edge_weights="unit")
t0 = time.time(); mp = T.MultiPathEvalSet(w); t1 = time.time()
mp2 = T.MultiPathEvalSet(w)
out = {"build_s": round(t1 - t0, 1), "n": mp.n, "draws": mp.draws, "counts": mp.counts, "pcounts": mp.pcounts,
       "single_shift": mp.single_shift, "copy": mp.copy_baseline, "oracle_all": mp.oracle_ceiling_all,
       "deterministic": bool(all(torch.equal(mp.data[k], mp2.data[k]) for k in mp.data)),
       "P_min": int(mp.path["P"].min()), "P_max": int(mp.path["P"].max()), "P_median": float(mp.path["P"].float().median()),
       "L_hist": {int(l): int((mp.path["L"] == l).sum()) for l in sorted(set(mp.path["L"].tolist()))},
       "must_count": {nm: int(((mp.strat == i) & (mp.path["delta"] != 0) & (mp.path["P"] % 5 != 1)).sum()) for i, nm in enumerate(mp.names) if mp.counts[nm]},
       "seed": T.MULTIPATH_SEED}
t0 = time.time(); es = T.StratifiedEvalSet(w, n_per=200, seed=12345); out["standard_build_s"] = round(time.time() - t0, 1)
out["standard_counts"] = es.counts; out["standard_pcounts"] = es.pcounts; out["standard_single_shift"] = es.single_shift
out["standard_draws"] = es.draws
# overlap of the two sets (identical token sequences)
a = {tuple(r) for r in es.data["input_ids"].tolist()}; b = {tuple(r) for r in mp.data["input_ids"].tolist()}
out["overlap_with_standard_set"] = len(a & b)
w8 = T.SCMWorld(8, 5, 16, vocab_vars=20, edge_weights="unit"); t0 = time.time(); e8 = T.StratifiedEvalSet(w8, n_per=200, seed=12345)
out["N8"] = {"build_s": round(time.time() - t0, 1), "counts": e8.counts, "pcounts": e8.pcounts, "single_shift": e8.single_shift, "draws": e8.draws, "seq_len": w8.seq_len, "off_obs": w8.off_obs}
out["N12_layout"] = {"seq_len": w.seq_len, "off_obs": w.off_obs}
json.dump(out, open("mp_time.json", "w"), indent=1, default=str); print(json.dumps(out, default=str))
