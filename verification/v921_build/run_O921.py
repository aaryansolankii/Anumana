
import sys, os, torch
sys.path.insert(0, os.path.abspath("v921")); sys.path.insert(0, os.path.abspath("v921/tests"))
torch.set_num_threads(3)
import test_invariants as TI
torch.manual_seed(0)
TI.test_path_scoring_and_rescore()
bad = [r for r in TI.RESULTS if not r["pass"]]
print(len(TI.RESULTS), "checks,", len(bad), "failed")

for r in TI.RESULTS:
    if r["id"][:3] in ("O9_","O12","O13") or not r["pass"]: print(r["pass"], r["id"], str(r["measured"])[:700])
