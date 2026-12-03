"""Misc check (3 Dec 2026): leave-one-out. For each photo, rebuild my scores from comparisons that do not
involve it (leak-free), train ridge on the other 499 and predict it. Result: rho 0.459, pairwise 66.2% on
all 2,984 comparisons graded with these blind predictions."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import quick_eval as qe
import run_tests as rt
from sklearn.linear_model import RidgeCV

rows, _ = qe.load_comparisons(full=True)
names, y = qe.bradley_terry(rows); y = np.asarray(y)
X = qe.embeddings(names); idx = {n: i for i, n in enumerate(names)}
p = np.zeros(len(names))
for i, n in enumerate(names):
    tr = [r for r in rows if n not in (r[0], r[1])]
    tn, ty = qe.bradley_terry(tr); ti = np.array([idx[m] for m in tn])
    p[i] = RidgeCV(alphas=rt.ALPHAS).fit(X[ti], np.asarray(ty)).predict(X[i:i + 1])[0]
ia = np.array([idx[a] for a, b, w in rows]); ib = np.array([idx[b] for a, b, w in rows])
iw = np.array([idx[w] for a, b, w in rows]); il = np.where(iw == ia, ib, ia)
R = {"rho": rt.spearman(p, y), "pairwise_all_comparisons": float(((p[iw] > p[il]) + 0.5 * (p[iw] == p[il])).mean())}
(rt.OUT / "misc_loo.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
print(R)
