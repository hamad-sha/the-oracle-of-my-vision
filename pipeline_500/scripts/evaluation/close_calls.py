"""Close-call check (added 2 Dec 2026, after the main analysis).
Idea from labelling: when two photos are about equally good, the choice comes down to personal preference.
All 2,984 comparisons are graded with each photo's blind (out-of-fold, leak-free) prediction, and with the
AVA crowd mean, then split by how far apart the crowd rated the two photos.
Ranges: 1,000 photo resamples. Luck test: scores shuffled across photos, model refitted, 1,000 times."""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import quick_eval as qe
import run_tests as rt
from sklearn.linear_model import RidgeCV

OUT = rt.OUT / "close_calls.json"
BOOTS = PERMS = 1000
BINS = 6

def main():
    t0 = time.time()
    rows, _ = qe.load_comparisons(full=True)
    names, y = qe.bradley_terry(rows); y = np.asarray(y)
    X = qe.embeddings(names); idx = {n: i for i, n in enumerate(names)}
    pred, tp = rt.run_cv(names, X, rows, y, leak_free=True)
    ava = rt.load_ava(names, rt.load_sources()); c = np.array([ava[n]["crowd_mean"] for n in names])
    folds = rt.make_folds(names, rt.SEED)
    ia = np.array([idx[a] for a, b, w in rows]); ib = np.array([idx[b] for a, b, w in rows])
    iw = np.array([idx[w] for a, b, w in rows]); il = np.where(iw == ia, ib, ia)
    hit = lambda s: np.where(s[iw] > s[il], 1.0, np.where(s[iw] == s[il], 0.5, 0.0))
    am, ac = hit(pred), hit(c)
    gap = np.abs(c[ia] - c[ib])
    edges = np.quantile(gap, np.linspace(0, 1, BINS + 1))
    b = np.clip(np.searchsorted(edges, gap, side="right") - 1, 0, BINS - 1)
    same = np.zeros(len(rows), bool)
    fold = np.zeros(len(names), int)
    for k, (_, te) in enumerate(folds): fold[te] = k
    same = fold[ia] == fold[ib]
    r = rt.rng(60); M = np.zeros((BOOTS, BINS)); C = np.zeros((BOOTS, BINS))
    cut = gap <= np.quantile(gap, 1 / 3); DC = []
    for k in range(BOOTS):
        wt = np.bincount(r.integers(0, len(names), len(names)), minlength=len(names)); w = wt[ia] * wt[ib]
        for j in range(BINS):
            ww = w * (b == j); M[k, j] = (ww * am).sum() / ww.sum(); C[k, j] = (ww * ac).sum() / ww.sum()
        ww = w * cut; DC.append(((ww * am).sum() - (ww * ac).sum()) / ww.sum())
    ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    bins = [{"bin": j + 1, "crowd_gap": [float(edges[j]), float(edges[j + 1])], "pairs": int((b == j).sum()),
             "crowd": float(ac[b == j].mean()), "crowd_ci": ci(C[:, j]),
             "model": float(am[b == j].mean()), "model_ci": ci(M[:, j])} for j in range(BINS)]
    cutoffs = {}
    for q in (0.2, 0.25, 1 / 3, 0.5):
        m = gap <= np.quantile(gap, q); r2 = rt.rng(61); D = []
        for _ in range(BOOTS):
            wt = np.bincount(r2.integers(0, len(names), len(names)), minlength=len(names)); ww = wt[ia] * wt[ib] * m
            D.append(((ww * am).sum() - (ww * ac).sum()) / ww.sum())
        cutoffs[f"{q:.2f}"] = {"pairs": int(m.sum()), "crowd": float(ac[m].mean()), "model": float(am[m].mean()),
                               "diff_ci": ci(D)}
    # luck test on close calls: scores shuffled across photos, ridge refitted in each round (original scoring)
    r3 = rt.rng(62); null = []
    for _ in range(PERMS):
        ys = r3.permutation(y); p = np.zeros_like(ys)
        for tr, te in folds: p[te] = RidgeCV(alphas=rt.ALPHAS).fit(X[tr], ys[tr]).predict(X[te])
        null.append(hit(p)[cut].mean())
    p = np.zeros_like(y)
    for tr, te in folds: p[te] = RidgeCV(alphas=rt.ALPHAS).fit(X[tr], y[tr]).predict(X[te])
    obs = float(hit(p)[cut].mean())
    R = {"run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "comparisons": len(rows), "bins": bins,
         "close_third": {"pairs": int(cut.sum()), "crowd": float(ac[cut].mean()), "model": float(am[cut].mean()),
                         "diff_ci": ci(DC),
                         "same_round_only": {"pairs": int((cut & same).sum()), "crowd": float(ac[cut & same].mean()),
                                             "model": float(am[cut & same].mean())}},
         "cutoffs": cutoffs,
         "luck_test_close_third": {"observed_original_scoring": obs, "null_mean": float(np.mean(null)),
                                   "null_max": float(np.max(null)), "p": (sum(v >= obs for v in null) + 1) / (PERMS + 1)},
         "all_pairs": {"model": float(am.mean()), "crowd": float(ac.mean())}}
    R["seconds"] = round(time.time() - t0)
    OUT.write_text(json.dumps(R, indent=1), encoding="utf-8")
    print(json.dumps(R, indent=1))

if __name__ == "__main__":
    main()
