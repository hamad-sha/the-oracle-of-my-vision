import argparse
import json
import os
from pathlib import Path

import numpy as np

def _find_root():
    if os.environ.get("ORACLE_ROOT"):
        return Path(os.environ["ORACLE_ROOT"])
    for d in Path(__file__).resolve().parents:
        if (d / "pipeline_500").is_dir():
            return d
    return Path("C:/the-oracle-of-my-vision")


ROOT = _find_root()
P500 = ROOT / "pipeline_500"
LOG = P500 / "results" / "core data" / "comparisons.jsonl"
FROZEN = P500 / "results" / "core data" / "FROZEN_v1"
IMAGES = P500 / "sampled_renamed"
PEEK_LOG = P500 / "results" / "core data" / "peek_log.txt"
EXCLUDE = P500 / "results" / "core data" / "excluded_images.txt"
CACHE = P500 / "results" / "embeddings_clip_b32.npz"
OLD_COUNT = 200
CLIP_NAME = "openai/clip-vit-base-patch32"


def image_file(name):
    return IMAGES / (name[:-5] + ".jpg" if name.endswith("r.jpg") else name)


def ref_num(name):
    return int("".join(ch for ch in name.split("_")[1].split(".")[0] if ch.isdigit()))


def frozen_lines():
    if not FROZEN.exists():
        return None
    try:
        return int(json.loads(FROZEN.read_text(encoding="utf-8"))["lines"])
    except Exception:
        return None


def freeze():
    import hashlib
    if FROZEN.exists():
        raise SystemExit(f"v1 is already frozen: {FROZEN.read_text(encoding='utf-8')}")
    data = LOG.read_bytes()
    lines = [l for l in data.decode("utf-8").splitlines() if l.strip()]
    for i, l in enumerate(lines, 1):
        json.loads(l)
    info = {"lines": len(lines), "sha256": hashlib.sha256(data).hexdigest(),
            "frozen_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
            "last_line": lines[-1]}
    snap = LOG.with_name("comparisons_v1.jsonl")
    snap.write_bytes(data)
    FROZEN.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"v1 frozen at {len(lines)} comparisons.")
    print(f"Wrote {FROZEN.name} and a read-only snapshot {snap.name} (back that up too).")
    try:
        os.chmod(snap, 0o444)
    except OSError:
        pass


def load_comparisons(full, v1_only=False):
    excluded = set()
    if EXCLUDE.exists():
        excluded = {l.strip() for l in EXCLUDE.read_text(encoding="utf-8").splitlines() if l.strip()}
    limit = frozen_lines() if v1_only else None
    rows = []
    n = 0
    with open(LOG, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                n += 1
                if limit is not None and n > limit:
                    break
            if not line:
                continue
            e = json.loads(line)
            a, b, w = e["image_a"], e["image_b"], e["winner"]
            if a in excluded or b in excluded:
                continue
            if not full and (ref_num(a) >= OLD_COUNT or ref_num(b) >= OLD_COUNT):
                continue
            rows.append((a, b, w))
    return rows, excluded


def bradley_terry(rows):
    import choix
    names = sorted({n for a, b, _ in rows for n in (a, b)})
    idx = {n: i for i, n in enumerate(names)}
    pairs = [(idx[w], idx[b if w == a else a]) for a, b, w in rows]
    scores = choix.ilsr_pairwise(len(names), pairs, alpha=0.01)
    return names, np.asarray(scores)


def embeddings(names, fake=False):
    if fake:
        rng = np.random.default_rng(0)
        return rng.normal(size=(len(names), 512)).astype(np.float32)
    cached = {}
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        cached = dict(zip(z["names"].tolist(), z["emb"]))
    todo = [n for n in names if n not in cached]
    if todo:
        import torch
        from PIL import Image, ImageOps
        from transformers import CLIPModel, CLIPProcessor
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        model = CLIPModel.from_pretrained(CLIP_NAME).to(dev).eval()
        proc = CLIPProcessor.from_pretrained(CLIP_NAME)
        print(f"Embedding {len(todo)} images on {dev} ...")
        with torch.no_grad():
            for i in range(0, len(todo), 32):
                batch = todo[i:i + 32]
                ims = [ImageOps.exif_transpose(Image.open(image_file(n))).convert("RGB") for n in batch]
                inp = proc(images=ims, return_tensors="pt").to(dev)
                pooled = model.vision_model(pixel_values=inp["pixel_values"]).pooler_output
                f = model.visual_projection(pooled)
                f = f / f.norm(dim=-1, keepdim=True)
                for n, v in zip(batch, f.cpu().numpy()):
                    cached[n] = v
        np.savez(CACHE, names=np.array(list(cached.keys()), dtype=object), emb=np.stack(list(cached.values())))
    return np.stack([cached[n] for n in names]).astype(np.float32)


def evaluate(X, y, folds, seed):
    from scipy.stats import spearmanr
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold
    preds = np.zeros_like(y)
    fold_rhos = []
    for tr, te in KFold(n_splits=folds, shuffle=True, random_state=seed).split(X):
        m = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(X[tr], y[tr])
        preds[te] = m.predict(X[te])
        fold_rhos.append(spearmanr(preds[te], y[te]).correlation)
    rho = spearmanr(preds, y).correlation
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        boots.append(spearmanr(preds[i], y[i]).correlation)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    mae = float(np.mean(np.abs(preds - y)))
    mae_base = float(np.mean(np.abs(y - y.mean())))
    return rho, (lo, hi), fold_rhos, mae, mae_base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use all 500 images (requires FROZEN_v1)")
    ap.add_argument("--peek", action="store_true", help="all data so far, before freezing (logged)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--freeze", action="store_true", help="mark the current log as v1 (once, when labeling is done)")
    ap.add_argument("--fake-embeddings", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.freeze:
        return freeze()
    if a.full and not FROZEN.exists():
        raise SystemExit(
            "Refusing to evaluate the 500 images: labeling isn't frozen yet.\n"
            "When v1 is finished, run:  python quick_eval.py --freeze\nthen run again with --full.")

    full = a.full or a.peek
    rows, excluded = load_comparisons(full, v1_only=a.full)
    names, y = bradley_terry(rows)
    X = embeddings(names, fake=a.fake_embeddings)
    rho, (lo, hi), fold_rhos, mae, mae_base = evaluate(X, y, a.folds, a.seed)

    print("\n--- Draft evaluation ---")
    label = "FULL 500 (v1 frozen)" if a.full else ("MID-LABELING PEEK (all data so far)" if a.peek else "PILOT only")
    print(f"dataset: {label} | images {len(names)} | comparisons {len(rows)}"
          + (f" | excluded {sorted(excluded)}" if excluded else ""))
    print(f"{a.folds}-fold CV Spearman rho = {rho:.3f}  (95% bootstrap CI {lo:.3f} to {hi:.3f})")
    print("per-fold rho: " + ", ".join(f"{r:.2f}" for r in fold_rhos))
    print(f"MAE {mae:.3f} vs predict-the-average baseline {mae_base:.3f}")
    if a.peek:
        print("Note: mid-labeling, newer images have few comparisons, so their scores are noisy and rho")
        print("is likely to be lower than the final number. Treat it as a rough reference only.")
        from datetime import datetime
        PEEK_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(PEEK_LOG, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')}\tcomparisons={len(rows)}\timages={len(names)}\trho={rho:.3f}\tCI=[{lo:.3f},{hi:.3f}]\n")
        print(f"Logged this peek to {PEEK_LOG.name} (mention peeks in the write-up).")
    print("Draft only: the official numbers come from the pre-registered analysis with the fixed test split.")


if __name__ == "__main__":
    main()
