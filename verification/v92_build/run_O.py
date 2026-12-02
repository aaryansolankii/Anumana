
import sys, os, torch
sys.path.insert(0, os.path.abspath("v92")); sys.path.insert(0, os.path.abspath("v92/tests"))
torch.set_num_threads(3)
import test_invariants as TI
torch.manual_seed(0)
TI.test_path_scoring_and_rescore()
bad = [r for r in TI.RESULTS if not r["pass"]]
print(len(TI.RESULTS), "checks,", len(bad), "failed")
