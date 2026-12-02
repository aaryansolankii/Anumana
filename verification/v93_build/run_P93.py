
import sys, os, torch
sys.path.insert(0, os.path.abspath("v93")); sys.path.insert(0, os.path.abspath("v93/tests"))
torch.set_num_threads(3)
import test_invariants as TI
torch.manual_seed(0)
TI.test_key_memory()
for r in TI.RESULTS:
    print(r["pass"], r["id"], str(r["measured"])[:900])
print(len(TI.RESULTS), "checks,", sum(not r["pass"] for r in TI.RESULTS), "failed")
