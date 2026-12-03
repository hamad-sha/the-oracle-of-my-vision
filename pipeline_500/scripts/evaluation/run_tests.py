import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quick_eval as qe

ROOT, P500 = qe.ROOT, qe.P500
PILOT = ROOT / "pipeline"
OUT = P500 / "results" / "tests"
AVA_TXT = Path(os.environ.get("AVA_TXT", ROOT / "AVA.txt"))
CROWD_CSV = Path(os.environ.get("CROWD_CSV", ROOT / "ground_truth_dataset.csv"))
CONSISTENCY = P500 / "results" / "core data" / "consistency_pairs.jsonl"
FEATURES_CSV = OUT / "image_features.csv"
VIT_CACHE = P500 / "results" / "embeddings_vit_imagenet.npz"
VIT_NAME = "google/vit-base-patch16-224"

SEED = 42
FOLDS = 5
ALPHAS = np.logspace(-3, 3, 13)
PILOT_ERA_END = 1263

LOWRES_SHORT_SIDE = 300
BW_MAX_SATURATION = 0.06
EXTREME_COLOUR_TOP_SHARE = 0.05
NEAR_WHITE_LEVEL = 250
NEAR_DUPLICATE_COSINE = 0.95
SUBGROUP_PROMPTS = {
    "pattern / architecture": ["a photo of a repeating pattern", "a photo of a building", "architecture"],
    "reflection": ["a reflection in water", "a reflection in a river"],
    "nature / landscape": ["a nature landscape", "a photo of a forest, mountains or the sea"],
    "animal": ["a photo of an animal", "a photo of a bird or an insect"],
    "person / portrait": ["a portrait of a person", "a photo of people"],
    "object / still life": ["a close-up photo of an object", "a still life photo"],
    "night sky / space": ["a photo of the night sky", "a photo of stars or the moon"],
}


def rng(seed=SEED):
    return np.random.default_rng(seed)


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).correlation)


def pair_accuracy(pairs, score):
    hits = []
    for a, b, w in pairs:
        if a not in score or b not in score:
            continue
        lo = b if w == a else a
        d = score[w] - score[lo]
        hits.append(1.0 if d > 0 else 0.5 if d == 0 else 0.0)
    return (float(np.mean(hits)) if hits else float("nan")), len(hits)


def boot_ci(values_fn, n, reps, seed=SEED):
    r = rng(seed)
    out = [values_fn(r.integers(0, n, n)) for _ in range(reps)]
    lo, hi = np.nanpercentile(out, [2.5, 97.5])
    return float(lo), float(hi)


def ridge():
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return lambda standardize: (make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))
                                if standardize else RidgeCV(alphas=ALPHAS))


def make_folds(names, seed, groups=None):
    from sklearn.model_selection import GroupKFold, KFold
    n = len(names)
    if groups is None:
        return list(KFold(n_splits=FOLDS, shuffle=True, random_state=seed).split(np.zeros(n)))
    perm = rng(seed).permutation(n)
    g = np.asarray(groups)[perm]
    folds = []
    for tr, te in GroupKFold(n_splits=FOLDS).split(np.zeros(n), groups=g):
        folds.append((perm[tr], perm[te]))
    return folds


def run_cv(names, X, rows, y_full, seed=SEED, leak_free=True, groups=None, standardize=False, alpha=None,
           ranking=False):
    """Out-of-fold prediction for every photo.
    leak_free: each fold's training scores come only from comparisons between two training photos.
    Graded against y_full (scores from all comparisons), and by pairwise accuracy on comparisons
    whose two photos were both held out in the same fold."""
    from sklearn.linear_model import LogisticRegression, Ridge
    idx = {n: i for i, n in enumerate(names)}
    pred = np.full(len(names), np.nan)
    test_pairs = []
    for tr, te in make_folds(names, seed, groups):
        trs, tes = {names[i] for i in tr}, {names[i] for i in te}
        if ranking:
            pr = [(a, b, w) for a, b, w in rows if a in trs and b in trs]
            D = np.stack([X[idx[w]] - X[idx[b if w == a else a]] for a, b, w in pr])
            Dx = np.vstack([D, -D])
            lab = np.r_[np.ones(len(D)), np.zeros(len(D))]
            m = LogisticRegression(C=1.0 if alpha is None else 1.0 / alpha, fit_intercept=False, max_iter=2000)
            m.fit(Dx, lab)
            pred[te] = X[te] @ m.coef_[0]
        else:
            if leak_free:
                tr_rows = [(a, b, w) for a, b, w in rows if a in trs and b in trs]
                tn, ty = qe.bradley_terry(tr_rows)
                ti = np.array([idx[n] for n in tn])
            else:
                ti, ty = np.array(tr), y_full[tr]
            m = Ridge(alpha=alpha) if alpha is not None else ridge()(standardize)
            m.fit(X[ti], ty)
            pred[te] = m.predict(X[te])
        test_pairs += [(a, b, w) for a, b, w in rows if a in tes and b in tes]
    return pred, test_pairs


def score_run(names, pred, y_full, test_pairs, boots=0):
    ok = ~np.isnan(pred)
    s = dict(zip(names, pred))
    rho = spearman(pred[ok], y_full[ok])
    acc, n_pairs = pair_accuracy(test_pairs, s)
    res = {"rho": rho, "pair_accuracy": acc, "test_pairs": n_pairs, "photos": int(ok.sum())}
    if boots:
        p, yy = pred[ok], y_full[ok]
        res["rho_ci"] = boot_ci(lambda i: spearman(p[i], yy[i]), len(p), boots)
        hits = np.array([pair_accuracy([t], s)[0] for t in test_pairs])
        res["pair_accuracy_ci"] = boot_ci(lambda i: float(np.mean(hits[i])), len(hits), boots)
    return res


def evaluate(names, X, rows, y_full, boots=0, **kw):
    pred, tp = run_cv(names, X, rows, y_full, **kw)
    return score_run(names, pred, y_full, tp, boots), pred


def subset(names, X, rows, keep):
    keep = set(keep)
    k = [i for i, n in enumerate(names) if n in keep]
    sub_rows = [r for r in rows if r[0] in keep and r[1] in keep]
    sn, sy = qe.bradley_terry(sub_rows)
    pos = {n: i for i, n in enumerate(names)}
    return sn, X[[pos[n] for n in sn]], sub_rows, sy


def load_sources():
    src = {}
    for path in (PILOT / "rename_map.csv", P500 / "rename_map.csv"):
        with open(path, encoding="utf-8-sig") as f:
            for r in list(csv.reader(f))[1:]:
                if len(r) >= 2:
                    src[r[0]] = r[1]
    with open(P500 / "removed_images.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("status") == "active":
                slot = r["ref_slot"] if r["ref_slot"].endswith(".jpg") else r["ref_slot"] + ".jpg"
                src[slot.replace(".jpg", "r.jpg")] = r["replacement_source"]
    return src


def load_ava(names, sources):
    """Crowd ratings per photo: the Kaggle ground_truth_dataset.csv (vote shares), or the original AVA.txt (vote counts)."""
    path = CROWD_CSV if CROWD_CSV.exists() else AVA_TXT
    if not path.exists() or path.stat().st_size == 0:
        return None
    want = {}
    for n in names:
        s = sources.get(n)
        if s:
            want[Path(s).stem] = n
    out = {}
    with open(path, encoding="utf-8") as f:
        if path.suffix == ".csv":
            for r in csv.DictReader(f):
                if r["image_num"] in want:
                    v = np.array([float(r[f"vote_{k}"]) for k in range(1, 11)])
                    out[want[r["image_num"]]] = {"crowd_mean": float((v * np.arange(1, 11)).sum() / max(v.sum(), 1e-9))}
        else:
            for line in f:
                p = line.split()
                if len(p) < 15 or p[1] not in want:
                    continue
                counts = np.array([int(c) for c in p[2:12]], dtype=float)
                out[want[p[1]]] = {"crowd_mean": float((counts * np.arange(1, 11)).sum() / max(counts.sum(), 1)),
                                   "challenge": p[14]}
    return out or None


def image_features(names):
    from PIL import Image, ImageOps
    old = {}
    if FEATURES_CSV.exists():
        with open(FEATURES_CSV, encoding="utf-8") as f:
            old = {r["name"]: r for r in csv.DictReader(f)}
    rows = []
    for n in names:
        if n in old:
            rows.append(old[n])
            continue
        with Image.open(qe.image_file(n)) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            w, h = rgb.size
            g = np.asarray(rgb.convert("L"), dtype=np.float32)
            hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32) / 255.0
        lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
        rows.append({"name": n, "brightness": g.mean() / 255, "contrast": g.std() / 255,
                     "saturation": hsv[..., 1].mean(), "near_white": float((g >= NEAR_WHITE_LEVEL).mean()),
                     "sharpness": float(np.log1p(lap.var())), "short_side": min(w, h), "width": w, "height": h})
    OUT.mkdir(parents=True, exist_ok=True)
    with open(FEATURES_CSV, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    return {r["name"]: {k: float(v) for k, v in r.items() if k != "name"} for r in rows}


def vit_embeddings(names):
    cached = {}
    if VIT_CACHE.exists():
        z = np.load(VIT_CACHE, allow_pickle=True)
        cached = dict(zip(z["names"].tolist(), z["emb"]))
    todo = [n for n in names if n not in cached]
    if todo:
        import torch
        from PIL import Image, ImageOps
        from transformers import AutoImageProcessor, ViTModel
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        model = ViTModel.from_pretrained(VIT_NAME).to(dev).eval()
        proc = AutoImageProcessor.from_pretrained(VIT_NAME)
        print(f"ImageNet ViT: embedding {len(todo)} images on {dev} ...")
        with torch.no_grad():
            for i in range(0, len(todo), 32):
                batch = todo[i:i + 32]
                ims = [ImageOps.exif_transpose(Image.open(qe.image_file(n))).convert("RGB") for n in batch]
                f = model(**proc(images=ims, return_tensors="pt").to(dev)).last_hidden_state[:, 0]
                f = f / f.norm(dim=-1, keepdim=True)
                for n, v in zip(batch, f.cpu().numpy()):
                    cached[n] = v
        np.savez(VIT_CACHE, names=np.array(list(cached.keys()), dtype=object), emb=np.stack(list(cached.values())))
    return np.stack([cached[n] for n in names]).astype(np.float32)


def clip_categories(names, X):
    import torch
    from transformers import CLIPModel, CLIPTokenizer
    model = CLIPModel.from_pretrained(qe.CLIP_NAME).eval()
    tok = CLIPTokenizer.from_pretrained(qe.CLIP_NAME)
    labels, vecs = [], []
    with torch.no_grad():
        for lab, prompts in SUBGROUP_PROMPTS.items():
            t = model.text_projection(model.text_model(**tok(prompts, padding=True, return_tensors="pt")).pooler_output)
            t = t / t.norm(dim=-1, keepdim=True)
            v = t.mean(0)
            vecs.append((v / v.norm()).numpy())
            labels.append(lab)
    sims = X @ np.stack(vecs).T
    return {n: labels[int(np.argmax(s))] for n, s in zip(names, sims)}


def flags(names, feats):
    def rows_of(p):
        if not p.exists():
            return []
        with open(p, encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    cropped = {r["ref_name"] for r in rows_of(P500 / "crop_log.csv")}
    cropped |= {r["ref_name"] for r in rows_of(PILOT / "crop_log.csv") if r.get("kind") == "crop"}
    comp = {r["ref_name"] for p in (P500 / "composite_flags.csv", PILOT / "composite_flags.csv")
            for r in rows_of(p) if r["flag"] == "Composite"}
    out = {"cropped": cropped, "composites": comp}
    if feats:
        sat = np.array([feats[n]["saturation"] for n in names])
        cut = np.quantile(sat, 1 - EXTREME_COLOUR_TOP_SHARE)
        out["black and white"] = {n for n in names if feats[n]["saturation"] <= BW_MAX_SATURATION}
        out["extreme colours"] = {n for n, s in zip(names, sat) if s >= cut}
        out["low resolution"] = {n for n in names if feats[n]["short_side"] < LOWRES_SHORT_SIDE}
    return out


def near_duplicates(names, X):
    sims = X @ X.T
    np.fill_diagonal(sims, 0)
    pairs = [(names[i], names[j], float(sims[i, j])) for i, j in zip(*np.where(np.triu(sims) >= NEAR_DUPLICATE_COSINE))]
    parent = list(range(len(names)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    pos = {n: i for i, n in enumerate(names)}
    for a, b, _ in pairs:
        parent[find(pos[a])] = find(pos[b])
    return pairs, [find(i) for i in range(len(names))]


def raw_log_order():
    excluded = set()
    if qe.EXCLUDE.exists():
        excluded = {l.strip() for l in qe.EXCLUDE.read_text(encoding="utf-8").splitlines() if l.strip()}
    out = []
    with open(qe.LOG, encoding="utf-8") as f:
        for i, line in enumerate(l for l in f if l.strip()):
            e = json.loads(line)
            if e["image_a"] in excluded or e["image_b"] in excluded:
                continue
            out.append((i, e["image_a"], e["image_b"], e["winner"]))
    return out


def plot_all(R, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, GREY, INK, INK2, SURF = "#2a78d6", "#eb6834", "#a7a59d", "#0b0b0b", "#52514e", "#fcfcfb"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c9c7bf", "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": SURF, "axes.facecolor": SURF})
    fig, axs = plt.subplots(4, 2, figsize=(12, 17))

    def title(ax, t, s):
        ax.set_title(t, loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=26)
        ax.text(0, 1.02, s, transform=ax.transAxes, fontsize=9.5, color=INK2, va="bottom")

    def ci_rows(ax, items, ref=None):
        for i, (lab, v, ci, col) in enumerate(items):
            if ci:
                ax.plot(ci, [i, i], color=GREY, lw=2)
            ax.plot(v, i, "o", ms=8, color=col)
            ax.text((ci[1] if ci else v) + 0.01, i, f"{v:.2f}", va="center", color=INK)
        ax.set_yticks(range(len(items)), [x[0] for x in items])
        ax.set_ylim(len(items) - 0.4, -0.6)
        if ref is not None:
            ax.axvline(ref, color=INK2, lw=.8, ls="--")

    ax = axs[0, 0]
    m = R["main"]["leak_free"]
    y, p = np.array(R["_y"]), np.array(R["_pred"])
    ax.scatter(y, p, s=9, color=BLUE, alpha=.55, linewidths=0)
    ax.set_xlabel("your score (Bradley-Terry)")
    ax.set_ylabel("model's prediction (photo unseen)")
    ax.text(.03, .92, f"ρ = {m['rho']:.2f}", transform=ax.transAxes, fontsize=13, fontweight="bold", color=INK)
    title(ax, "1. Main result (leak-free)", f"{m['photos']} photos | pairwise agreement {m['pair_accuracy']:.0%}")

    ax = axs[0, 1]
    o = R["main"]["original"]
    ci_rows(ax, [("original\n(scores from all matches)", o["rho"], o["rho_ci"], GREY),
                 ("leak-free\n(training matches only)", m["rho"], m["rho_ci"], BLUE)])
    ax.set_xlabel("ρ (line = 95% interval)")
    title(ax, "2. Leak check", "Close together = the shared scores did not inflate the result.")

    ax = axs[1, 0]
    perm = R["permutation"]
    ax.hist(perm["null"], bins=35, color=GREY, edgecolor=SURF)
    ax.axvline(perm["observed"], color=BLUE, lw=2)
    ax.set_xlabel(f"ρ with your scores shuffled ({len(perm['null'])} times)")
    ax.set_ylabel("how often")
    title(ax, "3. Is it luck?", f"p = {perm['p']:.4f}: share of shuffles reaching your result")

    ax = axs[1, 1]
    b = R["baselines"]
    items = [("model (CLIP)", m["rho"], m["rho_ci"], BLUE),
             ("brightness/contrast only", b["technical"]["rho"], b["technical"].get("rho_ci"), GREY)]
    if b.get("crowd"):
        items.append(("AVA crowd rating", b["crowd"]["rho"], b["crowd"].get("rho_ci"), ORANGE))
    if R.get("ceiling", {}).get("agreement") is not None:
        items.append(("your own consistency*", R["ceiling"]["agreement"], R["ceiling"].get("ci"), INK2))
    items.append(("average guess", 0.0, None, GREY))
    ci_rows(ax, items)
    ax.set_xlabel("ρ  (*ceiling is pairwise agreement)")
    title(ax, "4. Baselines", "Model above the crowd = it learned something personal.")

    ax = axs[2, 0]
    sg = R.get("subgroups", {}).get("groups", {})
    if sg:
        labs = list(sg)
        v = [sg[k]["mean_score"] for k in labs]
        e = np.array([[sg[k]["mean_score"] - sg[k]["ci"][0], sg[k]["ci"][1] - sg[k]["mean_score"]] for k in labs]).T
        ax.barh(range(len(labs)), v, color=BLUE, height=.55)
        ax.errorbar(v, range(len(labs)), xerr=e, fmt="none", ecolor=INK2, capsize=3)
        ax.set_yticks(range(len(labs)), [f"{k} ({sg[k]['n']})" for k in labs])
        ax.invert_yaxis()
        ax.axvline(0, color=INK2, lw=.8)
        ax.set_xlabel("your average score (0 = average photo)")
    else:
        ax.axis("off")
        ax.text(0, .5, "not run (needs the CLIP text model)", color=INK2, transform=ax.transAxes)
    title(ax, "5. What you like, by type", "Photo types found with CLIP text search.")

    ax = axs[2, 1]
    rb = R["robustness"]
    items = [("all photos", m["rho"], m["rho_ci"], BLUE)] + [
        (f"without {k} ({v['removed']})", v["rho"], v.get("rho_ci"), BLUE) for k, v in rb.items() if "rho" in v]
    ci_rows(ax, items, ref=m["rho"])
    ax.set_xlabel("ρ")
    title(ax, "6. Remove one group and rerun", "Near the dashed line = that group changed nothing.")

    ax = axs[3, 0]
    lc = R["learning_curve"]
    n = [x["photos"] for x in lc]
    mu = np.array([x["rho_mean"] for x in lc])
    sd = np.array([x["rho_sd"] for x in lc])
    ax.plot(n, mu, color=BLUE, lw=2, marker="o", ms=6)
    ax.fill_between(n, mu - sd, mu + sd, color=BLUE, alpha=.12, linewidth=0)
    ax.set_xlabel("number of photos used")
    ax.set_ylabel("ρ (band = ±1 sd over repeats)")
    title(ax, "7. Does more data help?", "Still rising at the end = more choices would help.")

    ax = axs[3, 1]
    lim = R["limits"]
    items = [(k, v["rho"], v.get("rho_ci"), BLUE if k == "CLIP + ridge (main)" else GREY)
             for k, v in lim.items() if isinstance(v, dict) and "rho" in v]
    ci_rows(ax, items, ref=m["rho"])
    ax.set_xlabel("ρ")
    title(ax, "8. Other models", "Same leak-free test, different describer or learner.")

    fig.tight_layout(h_pad=3.2, w_pad=3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def misses_sheet(names, y, pred, path, k=8):
    from PIL import Image, ImageDraw, ImageOps
    from scipy.stats import rankdata
    ry, rp = rankdata(y) / len(y), rankdata(pred) / len(pred)
    gap = rp - ry
    picks = [("model rated much LOWER than you", np.argsort(gap)[:k]),
             ("model rated much HIGHER than you", np.argsort(-gap)[:k])]
    W, H, pad = 220, 165, 8
    sheet = Image.new("RGB", (k * (W + pad) + pad, 2 * (H + 60) + 20), (250, 250, 248))
    d = ImageDraw.Draw(sheet)
    rows = []
    for r, (lab, ids) in enumerate(picks):
        y0 = 10 + r * (H + 60)
        d.text((pad, y0), lab, fill=(20, 20, 20))
        for c, i in enumerate(ids):
            with Image.open(qe.image_file(names[i])) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((W, H))
            x = pad + c * (W + pad)
            sheet.paste(im, (x, y0 + 16))
            d.text((x, y0 + 20 + H), f"{names[i]}  you {ry[i]:.0%} | model {rp[i]:.0%}", fill=(70, 70, 70))
            rows.append({"name": names[i], "your_percentile": float(ry[i]), "model_percentile": float(rp[i]),
                         "direction": lab})
    sheet.save(path, quality=88)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer repeats, for a fast trial run")
    ap.add_argument("--no-images", action="store_true", help="skip tests that open the photos")
    ap.add_argument("--no-models", action="store_true", help="skip tests that download extra models")
    a = ap.parse_args()
    reps, perms, boots = (3, 50, 100) if a.quick else (20, 1000, 1000)
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    rows, excluded = qe.load_comparisons(full=True)
    names, y = qe.bradley_terry(rows)
    X = qe.embeddings(names)
    R = {"run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "comparisons_used": len(rows), "photos": len(names),
         "excluded": sorted(excluded), "quick_run": a.quick}
    print(f"{len(names)} photos, {len(rows)} comparisons (excluded: {sorted(excluded)})")

    print("1. main result")
    lf, pred = evaluate(names, X, rows, y, boots=boots)
    orig, _ = evaluate(names, X, rows, y, boots=boots, leak_free=False)
    R["main"] = {"leak_free": lf, "original": orig}
    R["_y"], R["_pred"] = y.tolist(), pred.tolist()
    mae = float(np.nanmean(np.abs(pred - y)))
    R["main"]["mae"] = {"model": mae, "average_guess": float(np.mean(np.abs(y - y.mean())))}

    print("2. repeated splits")
    rep = {"leak_free": [], "original": []}
    for s in range(reps):
        rep["leak_free"].append(evaluate(names, X, rows, y, seed=1000 + s)[0])
        rep["original"].append(evaluate(names, X, rows, y, seed=1000 + s, leak_free=False)[0])
    R["repeated_splits"] = {k: {"repeats": reps,
                                "rho_mean": float(np.mean([r["rho"] for r in v])),
                                "rho_sd": float(np.std([r["rho"] for r in v])),
                                "rho_range": [float(min(r["rho"] for r in v)), float(max(r["rho"] for r in v))],
                                "pair_accuracy_mean": float(np.mean([r["pair_accuracy"] for r in v]))}
                            for k, v in rep.items()}

    print("3. permutation test")
    from sklearn.linear_model import Ridge, RidgeCV
    alpha = float(RidgeCV(alphas=ALPHAS).fit(X, y).alpha_)
    null, r_ = [], rng(7)
    folds = make_folds(names, SEED)
    for _ in range(perms):
        ys = r_.permutation(y)
        p = np.zeros_like(ys)
        for tr, te in folds:
            p[te] = Ridge(alpha=alpha).fit(X[tr], ys[tr]).predict(X[te])
        null.append(spearman(p, ys))
    p = np.zeros_like(y)
    for tr, te in folds:
        p[te] = Ridge(alpha=alpha).fit(X[tr], y[tr]).predict(X[te])
    obs = spearman(p, y)
    R["permutation"] = {"observed": obs, "null": null, "p": (sum(v >= obs for v in null) + 1) / (perms + 1),
                        "null_mean": float(np.mean(null)), "null_max": float(np.max(null)), "alpha": alpha}

    sources = load_sources()
    ava = load_ava(names, sources)
    feats = None if a.no_images else image_features(names)

    print("4. baselines")
    B = {"average_guess": {"rho": 0.0, "pair_accuracy": 0.5}}
    if feats:
        keys = ["brightness", "contrast", "saturation", "near_white", "sharpness"]
        T = np.array([[feats[n][k] for k in keys] for n in names], dtype=np.float32)
        B["technical"], tpred = evaluate(names, T, rows, y, boots=boots, standardize=True)
        B["technical"]["features"] = keys
    else:
        B["technical"], tpred = {"rho": float("nan"), "note": "skipped (--no-images)"}, None
    if ava:
        have = [i for i, n in enumerate(names) if n in ava]
        c = np.array([ava[names[i]]["crowd_mean"] for i in have])
        yy, pp = y[have], pred[have]
        B["crowd"] = {"rho": spearman(c, yy), "photos": len(have),
                      "rho_ci": boot_ci(lambda i: spearman(c[i], yy[i]), len(have), boots),
                      "pair_accuracy": pair_accuracy(rows, {names[i]: ava[names[i]]["crowd_mean"] for i in have})[0],
                      "model_rho_same_photos": spearman(pp, yy)}
        r11 = rng(11)
        d = np.array([spearman(pp[i], yy[i]) - spearman(c[i], yy[i])
                      for i in (r11.integers(0, len(have), len(have)) for _ in range(boots))])
        B["crowd"]["model_minus_crowd"] = float(spearman(pp, yy) - spearman(c, yy))
        B["crowd"]["model_minus_crowd_ci"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    else:
        B["crowd"] = None
        print(f"   (AVA crowd test skipped: put ground_truth_dataset.csv at {CROWD_CSV})")
    R["baselines"] = B

    print("5. pilot 200 vs full 500")
    prow, _ = qe.load_comparisons(full=False)
    pn, py = qe.bradley_terry(prow)
    pos = {n: i for i, n in enumerate(names)}
    R["pilot_vs_full"] = {"pilot_200": evaluate(pn, X[[pos[n] for n in pn]], prow, py, boots=boots)[0],
                          "full_500": lf}

    print("6. what it learns")
    S = {}
    if not a.no_models:
        try:
            cats = clip_categories(names, X)
            z = (y - y.mean()) / y.std()
            zp = (pred - np.nanmean(pred)) / np.nanstd(pred)
            groups = {}
            for lab in SUBGROUP_PROMPTS:
                ids = np.array([i for i, n in enumerate(names) if cats[n] == lab])
                if len(ids) < 5:
                    continue
                groups[lab] = {"n": int(len(ids)), "mean_score": float(z[ids].mean()),
                               "ci": boot_ci(lambda i, ids=ids: float(z[ids][i].mean()), len(ids), boots),
                               "model_minus_you": float((zp[ids] - z[ids]).mean())}
            S["groups"] = dict(sorted(groups.items(), key=lambda kv: -kv[1]["mean_score"]))
            with open(OUT / "photo_types.csv", "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows([["name", "type"]] + [[n, cats[n]] for n in names])
        except Exception as e:
            S["note"] = f"skipped: {e}"
    if feats:
        for k in ("near_white", "short_side", "sharpness", "saturation", "brightness", "contrast"):
            v = np.array([feats[n][k] for n in names])
            S[f"{k}_vs_score"] = {"rho": spearman(v, y), "ci": boot_ci(lambda i, v=v: spearman(v[i], y[i]), len(y), boots)}
        R["misses"] = misses_sheet(names, y, pred, OUT / "biggest_misses.jpg")
        if tpred is not None:
            ts = dict(zip(names, tpred))
            gap = np.nanstd(tpred)
            weaker = [(a_, b_, w) for a_, b_, w in rows
                      if ts[w] < ts[b_ if w == a_ else a_] - gap]
            s_ = dict(zip(names, pred))
            S["technically_weaker_picks"] = {"pairs": len(weaker), "model_agreement": pair_accuracy(weaker, s_)[0],
                                             "model_agreement_all_pairs": pair_accuracy(rows, s_)[0]}
    R["subgroups"] = S

    print("7. limits")
    L = {"CLIP + ridge (main)": lf}
    L["CLIP + ranking loss"] = evaluate(names, X, rows, y, boots=boots, ranking=True)[0]
    for al in (0.01, 1.0, 100.0):
        L[f"CLIP + ridge, fixed strength {al:g}"] = evaluate(names, X, rows, y, alpha=al)[0]
    if not a.no_models and not a.no_images:
        try:
            L["ImageNet ViT + ridge"] = evaluate(names, vit_embeddings(names), rows, y, boots=boots)[0]
        except Exception as e:
            L["ImageNet ViT + ridge"] = {"note": f"skipped: {e}"}
    if CONSISTENCY.exists():
        cons = [json.loads(l) for l in open(CONSISTENCY, encoding="utf-8") if l.strip()]
        agree = np.array([1.0 if c["winner"] == c["original_winner"] else 0.0 for c in cons])
        R["ceiling"] = {"pairs": len(agree), "agreement": float(agree.mean()),
                        "ci": boot_ci(lambda i: float(agree[i].mean()), len(agree), boots)}
    else:
        R["ceiling"] = {"agreement": None, "note": f"no blind re-judge pairs yet ({CONSISTENCY.name})"}
    R["limits"] = L

    print("8. learning curve")
    lc = []
    for n_ in (100, 200, 300, 400, len(names)):
        rs = []
        for s in range(reps if n_ < len(names) else 1):
            keep = rng(200 + s).choice(names, n_, replace=False) if n_ < len(names) else names
            sn, sX, sr, sy = subset(names, X, rows, keep)
            rs.append(evaluate(sn, sX, sr, sy, seed=300 + s)[0]["rho"])
        lc.append({"photos": n_, "rho_mean": float(np.mean(rs)), "rho_sd": float(np.std(rs)), "runs": len(rs)})
    R["learning_curve"] = lc

    print("9. robustness: remove and rerun")
    RB = {}
    for lab, drop in flags(names, feats).items():
        keep = [n for n in names if n not in drop]
        removed = len(names) - len(keep)
        if removed == 0:
            RB[lab] = {"removed": 0, "note": "none found"}
            continue
        sn, sX, sr, sy = subset(names, X, rows, keep)
        RB[lab] = {"removed": removed, **evaluate(sn, sX, sr, sy, boots=boots)[0]}
    RB["tired session (1 Nov)"] = {"note": "not testable: the log has no timestamps"}
    RB["close pairs"] = {"note": "not testable: no pair was marked 'close' in the log"}
    dup_pairs, dup_groups = near_duplicates(names, X)
    R["near_duplicates"] = {"threshold": NEAR_DUPLICATE_COSINE, "pairs": [list(p) for p in dup_pairs],
                            "grouped_cv": evaluate(names, X, rows, y, groups=dup_groups)[0] if dup_pairs else "no near-duplicates"}
    if ava and all("challenge" in v for v in ava.values()):
        ch = [ava.get(n, {}).get("challenge", n) for n in names]
        R["contest_grouped_cv"] = evaluate(names, X, rows, y, groups=ch, boots=boots)[0]
    R["robustness"] = RB

    print("10. reliability")
    ordered = raw_log_order()
    half = len(ordered) // 2
    h1 = [(a_, b_, w) for _, a_, b_, w in ordered[:half]]
    h2 = [(a_, b_, w) for _, a_, b_, w in ordered[half:]]
    n1, s1 = qe.bradley_terry(h1)
    n2, s2 = qe.bradley_terry(h2)
    c1 = {n: sum(n in r[:2] for r in h1) for n in n1}
    c2 = {n: sum(n in r[:2] for r in h2) for n in n2}
    both = [n for n in n1 if n in set(n2) and c1[n] >= 4 and c2[n] >= 4]
    d1, d2 = dict(zip(n1, s1)), dict(zip(n2, s2))
    sc = dict(zip(names, pred))
    R["drift"] = {"photos_in_both_halves": len(both),
                  "score_agreement_rho": spearman([d1[n] for n in both], [d2[n] for n in both]) if len(both) > 5 else None,
                  "model_agreement_first_half": pair_accuracy(h1, sc)[0],
                  "model_agreement_second_half": pair_accuracy(h2, sc)[0]}
    early = [(a_, b_, w) for i, a_, b_, w in ordered if i < PILOT_ERA_END]
    late = [(a_, b_, w) for i, a_, b_, w in ordered if i >= PILOT_ERA_END]
    ne, se = qe.bradley_terry(early)
    nl, sl = qe.bradley_terry(late)
    cl = {n: sum(n in r[:2] for r in late) for n in nl}
    de, dl = dict(zip(ne, se)), dict(zip(nl, sl))
    br = [n for n in ne if n in dl and cl[n] >= 3]
    R["bridge"] = {"pilot_photos_compared_again": len(br),
                   "pilot_era_vs_later_rho": spearman([de[n] for n in br], [dl[n] for n in br]) if len(br) > 5 else None}
    from scipy.stats import binomtest
    a_wins = sum(w == a_ for a_, b_, w in rows)
    R["left_right"] = {"image_a_won": a_wins, "comparisons": len(rows), "share": a_wins / len(rows),
                       "p_value": float(binomtest(a_wins, len(rows), 0.5).pvalue)}

    print("11. writing results")
    pub = {k: v for k, v in R.items() if not k.startswith("_")}
    pub["permutation"] = {k: v for k, v in R["permutation"].items() if k != "null"}
    (OUT / "results.json").write_text(json.dumps(pub, indent=1), encoding="utf-8")
    write_summary(pub, OUT / "summary.md")
    try:
        plot_all(R, OUT / "results.png")
    except Exception as e:
        print(f"charts not drawn ({e}); the numbers are saved in summary.md and results.json")
    print(f"done in {time.time() - t0:.0f}s -> {OUT}")


def fmt(v, d=3):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.{d}f}" if isinstance(v, float) else str(v))


def ci(c):
    return f" ({c[0]:.3f} to {c[1]:.3f})" if c else ""


def write_summary(R, path):
    m, o = R["main"]["leak_free"], R["main"]["original"]
    L = [f"# Test results ({R['run_at']}{', QUICK TRIAL RUN' if R['quick_run'] else ''})", "",
         f"{R['photos']} photos, {R['comparisons_used']} comparisons used, excluded: {', '.join(R['excluded'])}.", "",
         "## Main result", "| version | ρ (95% CI) | pairwise agreement (95% CI) | test pairs |", "|---|---|---|---|",
         f"| leak-free (headline) | {fmt(m['rho'])}{ci(m.get('rho_ci'))} | {fmt(m['pair_accuracy'])}{ci(m.get('pair_accuracy_ci'))} | {m['test_pairs']} |",
         f"| original | {fmt(o['rho'])}{ci(o.get('rho_ci'))} | {fmt(o['pair_accuracy'])}{ci(o.get('pair_accuracy_ci'))} | {o['test_pairs']} |",
         "", f"MAE {fmt(R['main']['mae']['model'])} vs average guess {fmt(R['main']['mae']['average_guess'])}.", "",
         "## Repeated splits"]
    for k, v in R["repeated_splits"].items():
        L.append(f"- {k}: ρ {fmt(v['rho_mean'])} ± {fmt(v['rho_sd'])} over {v['repeats']} splits (range {fmt(v['rho_range'][0])} to {fmt(v['rho_range'][1])}), pairwise {fmt(v['pair_accuracy_mean'])}")
    p = R["permutation"]
    L += ["", "## Permutation test", f"Observed ρ {fmt(p['observed'])}; shuffled scores: mean {fmt(p['null_mean'])}, max {fmt(p['null_max'])}; p = {fmt(p['p'], 4)}", "",
          "## Baselines"]
    b = R["baselines"]
    L.append(f"- brightness/contrast only: ρ {fmt(b['technical'].get('rho'))}{ci(b['technical'].get('rho_ci'))}")
    if b.get("crowd"):
        c = b["crowd"]
        L.append(f"- AVA crowd rating: ρ {fmt(c['rho'])}{ci(c['rho_ci'])} on {c['photos']} photos; pairwise {fmt(c['pair_accuracy'])}")
        L.append(f"- model minus crowd: {fmt(c['model_minus_crowd'])}{ci(c['model_minus_crowd_ci'])}")
    else:
        L.append("- AVA crowd rating: not run (crowd ratings file missing)")
    pv = R["pilot_vs_full"]
    L += ["", "## Pilot 200 vs full 500", f"- pilot: ρ {fmt(pv['pilot_200']['rho'])}{ci(pv['pilot_200'].get('rho_ci'))}",
          f"- full: ρ {fmt(pv['full_500']['rho'])}{ci(pv['full_500'].get('rho_ci'))}", "", "## What it learns"]
    for k, v in R["subgroups"].get("groups", {}).items():
        L.append(f"- {k} ({v['n']}): your avg {fmt(v['mean_score'])}{ci(v['ci'])}; model minus you {fmt(v['model_minus_you'])}")
    for k, v in R["subgroups"].items():
        if k.endswith("_vs_score"):
            L.append(f"- {k.replace('_vs_score', '')} vs your score: ρ {fmt(v['rho'])}{ci(v['ci'])}")
    tw = R["subgroups"].get("technically_weaker_picks")
    if tw:
        L.append(f"- pairs where you picked the technically weaker photo: {tw['pairs']}; model agrees {fmt(tw['model_agreement'])} (all pairs {fmt(tw['model_agreement_all_pairs'])})")
    L += ["", "## Limits"]
    for k, v in R["limits"].items():
        L.append(f"- {k}: " + (f"ρ {fmt(v['rho'])}{ci(v.get('rho_ci'))}, pairwise {fmt(v.get('pair_accuracy'))}" if "rho" in v else v.get("note", "")))
    ce = R["ceiling"]
    L.append(f"- your own consistency: {fmt(ce['agreement'])}{ci(ce.get('ci'))} on {ce['pairs']} pairs" if ce.get("agreement") is not None else f"- your own consistency: {ce['note']}")
    L += ["", "## Learning curve"] + [f"- {x['photos']} photos: ρ {fmt(x['rho_mean'])} ± {fmt(x['rho_sd'])} ({x['runs']} runs)" for x in R["learning_curve"]]
    L += ["", "## Robustness (remove and rerun)"]
    for k, v in R["robustness"].items():
        L.append(f"- without {k}: " + (f"{v['removed']} removed, ρ {fmt(v['rho'])}{ci(v.get('rho_ci'))}" if "rho" in v else v.get("note", "")))
    nd = R["near_duplicates"]
    L.append(f"- near-duplicates (cosine ≥ {nd['threshold']}): {len(nd['pairs'])} pairs" + (f"; kept together: ρ {fmt(nd['grouped_cv']['rho'])}" if isinstance(nd["grouped_cv"], dict) else ""))
    if R.get("contest_grouped_cv"):
        L.append(f"- whole AVA contests kept together: ρ {fmt(R['contest_grouped_cv']['rho'])}{ci(R['contest_grouped_cv'].get('rho_ci'))}")
    d, br, lr = R["drift"], R["bridge"], R["left_right"]
    L += ["", "## Reliability",
          f"- drift: first-half vs second-half scores ρ {fmt(d['score_agreement_rho'])} ({d['photos_in_both_halves']} photos); model agreement {fmt(d['model_agreement_first_half'])} early vs {fmt(d['model_agreement_second_half'])} late",
          f"- bridge: pilot-era vs later scores for {br['pilot_photos_compared_again']} pilot photos: ρ {fmt(br['pilot_era_vs_later_rho'])}",
          f"- position bias: image A won {lr['image_a_won']} of {lr['comparisons']} ({lr['share']:.1%}), p = {fmt(lr['p_value'], 4)}"]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
