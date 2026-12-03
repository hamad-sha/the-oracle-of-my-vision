import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quick_eval as qe
import run_tests as rt

SLICES = [10, 25, 50, 100, 250]
OUT = rt.OUT / "misc_fold_sizes.json"


def main():
    rows, _ = qe.load_comparisons(full=True)
    names, y = qe.bradley_terry(rows)
    y = np.asarray(y)
    X = qe.embeddings(names)
    res = {"run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "photos": len(names), "comparisons": len(rows), "slices": []}
    for s in SLICES:
        rt.FOLDS = len(names) // s
        out = {"hidden_slice": s, "trained_on": len(names) - s, "rounds": rt.FOLDS}
        for lab, lf in (("leak_free", True), ("original", False)):
            pred, tp = rt.run_cv(names, X, rows, y, leak_free=lf)
            out[lab] = rt.score_run(names, pred, y, tp, boots=1000)
        res["slices"].append(out)
        lf = out["leak_free"]
        print(f"slice {s:>3} (train {len(names) - s}, {rt.FOLDS} rounds): rho {lf['rho']:.3f} "
              f"[{lf['rho_ci'][0]:.3f}, {lf['rho_ci'][1]:.3f}]  original {out['original']['rho']:.3f}  "
              f"pairwise {lf['pair_accuracy']:.3f} on {lf['test_pairs']} pairs")
    rt.FOLDS = 5
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
