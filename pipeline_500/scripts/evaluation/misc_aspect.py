"""Misc check (3 Dec 2026): rerun the main evaluation without photos of extreme shape
(long side / short side >= 1.8 and >= 2.0). Centre-cropping cuts the most from these photos."""
import csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import quick_eval as qe
import run_tests as rt

rows, _ = qe.load_comparisons(full=True)
names, y = qe.bradley_terry(rows); y = np.asarray(y); X = qe.embeddings(names)
f = {r["name"]: r for r in csv.DictReader(open(rt.FEATURES_CSV, encoding="utf-8"))}
ratio = {n: max(float(f[n]["width"]), float(f[n]["height"])) / min(float(f[n]["width"]), float(f[n]["height"])) for n in names}
R = {}
for t in (1.8, 2.0):
    keep = [n for n in names if ratio[n] < t]
    sn, sX, sr, sy = rt.subset(names, X, rows, keep)
    res = rt.evaluate(sn, sX, sr, sy, boots=1000)[0]
    R[f"ratio>={t}"] = {"removed": len(names) - len(keep), **res}
    print(t, len(names) - len(keep), json.dumps({k: res[k] for k in res if k in ("rho", "rho_ci", "pair_accuracy", "test_pairs")}))
(rt.OUT / "misc_aspect.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
