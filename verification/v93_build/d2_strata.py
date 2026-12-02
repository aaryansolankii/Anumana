
import sys, json; sys.path.insert(0, "v921")
import torch, train as T
w = T.SCMWorld(12, 5, 24, vocab_vars=20, edge_weights="unit")
out = {}
for name, es in [("standard_N12", T.StratifiedEvalSet(w, n_per=200, seed=12345)),
                 ("multipath_N12", T.MultiPathEvalSet(w, n_per=400, seed=T.MULTIPATH_SEED))]:
    P, Lp, d = es.path["P"], es.path["L"], es.path["delta"]
    nz = d != 0
    hop = es.strat >= 2
    out[name] = {"n": es.n, "delta_nonzero": int(nz.sum()),
                 "L>=5": int((Lp >= 5).sum()), "L>=5,delta!=0": int(((Lp >= 5) & nz).sum()),
                 "P>=3": int((P >= 3).sum()), "P>=3,delta!=0": int(((P >= 3) & nz).sum()),
                 "single_shift_P>=3,delta!=0": float((es.path["single"] == es.data["answer"])[(P >= 3) & nz].float().mean()),
                 "single_shift_L>=5,delta!=0": float((es.path["single"] == es.data["answer"])[(Lp >= 5) & nz].float().mean()) if int(((Lp >= 5) & nz).sum()) else None,
                 "copy_L>=5,delta!=0": float((es.path["copy"] == es.data["answer"])[(Lp >= 5) & nz].float().mean()) if int(((Lp >= 5) & nz).sum()) else None,
                 "L_hist_descendants": {int(k): int(((Lp == k) & hop).sum()) for k in range(1, 10) if int(((Lp == k) & hop).sum())},
                 "P_hist_descendants": {int(k): int(((P == k) & hop).sum()) for k in range(1, 8)} | {"8+": int(((P >= 8) & hop).sum())}}
json.dump(out, open("d2_strata.json", "w"), indent=1)
print(json.dumps(out))
