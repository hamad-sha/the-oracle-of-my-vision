"""Extra checks added after the final run (25 Nov 2026). Every result is reported, whatever it shows.

1. per_round: rho inside each of the 5 rounds (same split as the main result).
2. photo_bootstrap: confidence ranges that resample photos, not pairs, because one photo
   appears in several test pairs.
3. personal_taste: does the model still predict my scores once the crowd's opinion is taken out?
   a) partial Spearman: model vs me, controlling for the crowd mean.
   b) leftover model: in each round, remove the crowd's part from the training scores
      (straight-line fit on training photos only), train ridge on what is left, predict it for
      the hidden photos. Graded against my scores minus the crowd's part.
4. permutation_in_fold: the luck test with the ridge strength chosen inside each round.
5. overexposure: share of clipped pixels (any channel at 255) vs my score.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quick_eval as qe
import run_tests as rt

OUT_JSON = rt.OUT / "extra_tests.json"
OUT_MD = rt.OUT / "extra_tests.md"
BOOTS, PERMS = 1000, 1000
CLIP_LEVEL = 255
OVEREXPOSED_SHARE = 0.01


def ranks(v):
    from scipy.stats import rankdata
    return rankdata(v)


def partial_spearman(p, y, c):
    rp, ry, rc = ranks(p), ranks(y), ranks(c)
    r = np.corrcoef([rp, ry, rc])
    pyc, pc, yc = r[0, 1], r[0, 2], r[1, 2]
    return float((pyc - pc * yc) / np.sqrt((1 - pc ** 2) * (1 - yc ** 2)))


def photo_weights(rng_, n):
    return np.bincount(rng_.integers(0, n, n), minlength=n)


def ci(vals):
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def main():
    t0 = time.time()
    rows, excluded = qe.load_comparisons(full=True)
    names, y = qe.bradley_terry(rows)
    y = np.asarray(y)
    X = qe.embeddings(names)
    idx = {n: i for i, n in enumerate(names)}
    R = {"run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "photos": len(names), "comparisons": len(rows),
         "excluded": sorted(excluded)}
    print(f"{len(names)} photos, {len(rows)} comparisons")

    # main prediction, identical to run_tests
    pred, tp = rt.run_cv(names, X, rows, y, leak_free=True)
    main = rt.score_run(names, pred, y, tp)
    R["main_check"] = {"rho": main["rho"], "pair_accuracy": main["pair_accuracy"], "test_pairs": main["test_pairs"]}
    print(f"main check: rho {main['rho']:.3f}, pairwise {main['pair_accuracy']:.3f} on {main['test_pairs']} pairs")

    print("1. per round")
    folds = rt.make_folds(names, rt.SEED)
    pr = {}
    for lab, lf in (("leak_free", True), ("original", False)):
        p, _ = rt.run_cv(names, X, rows, y, leak_free=lf)
        per = [rt.spearman(p[te], y[te]) for _, te in folds]
        pr[lab] = {"per_round": per, "mean": float(np.mean(per)), "sd": float(np.std(per)),
                   "pooled": rt.spearman(p, y)}
        print(f"   {lab}: " + ", ".join(f"{v:.3f}" for v in per) + f"  mean {np.mean(per):.3f}")
    R["per_round"] = pr

    print("2. photo bootstrap")
    sources = rt.load_sources()
    ava = rt.load_ava(names, sources)
    c = np.array([ava[n]["crowd_mean"] for n in names]) if ava and all(n in ava for n in names) else None
    pairs = [(idx[a], idx[b], idx[w]) for a, b, w in tp]
    ia = np.array([a for a, _, _ in pairs]); ib = np.array([b for _, b, _ in pairs])
    iw = np.array([w for _, _, w in pairs]); il = np.where(iw == ia, ib, ia)

    def hits(score):
        d = score[iw] - score[il]
        return np.where(d > 0, 1.0, np.where(d == 0, 0.5, 0.0))

    h_model = hits(pred)
    h_crowd = hits(c) if c is not None else None
    r_ = rt.rng(25)
    bm, bc, bd, brho = [], [], [], []
    for _ in range(BOOTS):
        m = photo_weights(r_, len(names))
        wpair = m[ia] * m[ib]
        bm.append(np.sum(wpair * h_model) / max(wpair.sum(), 1))
        sel = np.repeat(np.arange(len(names)), m)
        brho.append(rt.spearman(pred[sel], y[sel]))
        if h_crowd is not None:
            bc.append(np.sum(wpair * h_crowd) / max(wpair.sum(), 1))
            bd.append(bm[-1] - bc[-1])
    R["photo_bootstrap"] = {
        "model_pairwise": float(h_model.mean()), "model_pairwise_ci_photos": ci(bm),
        "model_rho": main["rho"], "model_rho_ci_photos": ci(brho),
    }
    if h_crowd is not None:
        R["photo_bootstrap"].update({"crowd_pairwise": float(h_crowd.mean()), "crowd_pairwise_ci_photos": ci(bc),
                                     "model_minus_crowd_pairwise": float(h_model.mean() - h_crowd.mean()),
                                     "model_minus_crowd_pairwise_ci_photos": ci(bd)})
    print("   " + json.dumps(R["photo_bootstrap"]))

    if c is not None:
        print("3. personal taste beyond the crowd")
        part = partial_spearman(pred, y, c)
        r_ = rt.rng(26)
        bp = []
        for _ in range(BOOTS):
            sel = r_.integers(0, len(names), len(names))
            bp.append(partial_spearman(pred[sel], y[sel], c[sel]))
        # leftover (residual) model, leak-free
        A = np.polyfit(c, y, 1)
        resid_full = y - np.polyval(A, c)
        rpred = np.full(len(names), np.nan)
        for tr, te in folds:
            trs = {names[i] for i in tr}
            tr_rows = [(a, b, w) for a, b, w in rows if a in trs and b in trs]
            tn, ty = qe.bradley_terry(tr_rows)
            ti = np.array([idx[n] for n in tn])
            fit = np.polyfit(c[ti], ty, 1)
            m = rt.ridge()(False).fit(X[ti], ty - np.polyval(fit, c[ti]))
            rpred[te] = m.predict(X[te])
        rrho = rt.spearman(rpred, resid_full)
        r_ = rt.rng(27)
        brr = []
        for _ in range(BOOTS):
            sel = r_.integers(0, len(names), len(names))
            brr.append(rt.spearman(rpred[sel], resid_full[sel]))
        # luck test for the leftover model (original scoring, ridge strength chosen inside each round)
        from sklearn.linear_model import RidgeCV
        r_ = rt.rng(28)
        null = []
        for _ in range(PERMS):
            ys = r_.permutation(resid_full)
            p = np.zeros_like(ys)
            for tr, te in folds:
                p[te] = RidgeCV(alphas=rt.ALPHAS).fit(X[tr], ys[tr]).predict(X[te])
            null.append(rt.spearman(p, ys))
        p = np.zeros_like(resid_full)
        for tr, te in folds:
            p[te] = RidgeCV(alphas=rt.ALPHAS).fit(X[tr], resid_full[tr]).predict(X[te])
        obs = rt.spearman(p, resid_full)
        R["personal_taste"] = {
            "crowd_rho_with_me": rt.spearman(c, y),
            "partial_spearman_model_me_given_crowd": part, "partial_ci": ci(bp),
            "leftover_model_rho": rrho, "leftover_model_rho_ci": ci(brr),
            "leftover_permutation": {"observed_original_scoring": obs, "null_mean": float(np.mean(null)),
                                     "null_max": float(np.max(null)),
                                     "p": (sum(v >= obs for v in null) + 1) / (PERMS + 1)},
        }
        print("   " + json.dumps(R["personal_taste"]))

    print("4. permutation, ridge strength chosen inside each round")
    from sklearn.linear_model import RidgeCV
    r_ = rt.rng(7)
    null = []
    for _ in range(PERMS):
        ys = r_.permutation(y)
        p = np.zeros_like(ys)
        for tr, te in folds:
            p[te] = RidgeCV(alphas=rt.ALPHAS).fit(X[tr], ys[tr]).predict(X[te])
        null.append(rt.spearman(p, ys))
    p = np.zeros_like(y)
    for tr, te in folds:
        p[te] = RidgeCV(alphas=rt.ALPHAS).fit(X[tr], y[tr]).predict(X[te])
    obs = rt.spearman(p, y)
    R["permutation_in_fold"] = {"observed": obs, "null_mean": float(np.mean(null)), "null_max": float(np.max(null)),
                                "p": (sum(v >= obs for v in null) + 1) / (PERMS + 1), "shuffles": PERMS}
    print("   " + json.dumps(R["permutation_in_fold"]))

    print("5. overexposure")
    from PIL import Image, ImageOps
    old = {}
    with open(rt.FEATURES_CSV, encoding="utf-8") as f:
        old = {r["name"]: r for r in csv.DictReader(f)}
    clip, mism = [], 0
    for n in names:
        with Image.open(qe.image_file(n)) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            a = np.asarray(rgb)
            g = np.asarray(rgb.convert("L"), dtype=np.float32)
        clip.append(float((a.max(axis=2) >= CLIP_LEVEL).mean()))
        if n in old and abs(float(old[n]["near_white"]) - float((g >= rt.NEAR_WHITE_LEVEL).mean())) > 1e-6:
            mism += 1
    clip = np.array(clip)
    r_ = rt.rng(29)
    bcl = [rt.spearman(clip[s], y[s]) for s in (r_.integers(0, len(y), len(y)) for _ in range(BOOTS))]
    z = (y - y.mean()) / y.std()
    hi = clip >= OVEREXPOSED_SHARE
    r_ = rt.rng(30)
    bdiff = []
    for _ in range(BOOTS):
        s = r_.integers(0, len(y), len(y))
        if hi[s].any() and (~hi[s]).any():
            bdiff.append(z[s][hi[s]].mean() - z[s][~hi[s]].mean())
    R["overexposure"] = {"definition": f"share of pixels with any channel at {CLIP_LEVEL}",
                         "rho_with_my_score": rt.spearman(clip, y), "ci": ci(bcl),
                         "median_share": float(np.median(clip)),
                         "photos_at_or_above_1pct": int(hi.sum()),
                         "their_avg_score_minus_rest_z": float(z[hi].mean() - z[~hi].mean()), "diff_ci": ci(bdiff),
                         "image_check_mismatches_vs_final_run": mism}
    print("   " + json.dumps(R["overexposure"]))
    with open(rt.OUT / "overexposure.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "clipped_share", "my_score"])
        for n, v, s in zip(names, clip, y):
            w.writerow([n, f"{v:.6f}", f"{s:.6f}"])

    R["seconds"] = round(time.time() - t0)
    OUT_JSON.write_text(json.dumps(R, indent=1), encoding="utf-8")
    print(f"saved {OUT_JSON} in {R['seconds']}s")


if __name__ == "__main__":
    main()
