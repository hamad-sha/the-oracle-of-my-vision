import argparse
from datetime import datetime

import numpy as np

import quick_eval as qe

BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8984"
INK, INK_2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"


def cv_predictions(X, y, folds, seed):
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold
    preds = np.zeros_like(y)
    for tr, te in KFold(n_splits=folds, shuffle=True, random_state=seed).split(X):
        preds[te] = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(X[tr], y[tr]).predict(X[te])
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--peek", action="store_true")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="where to save the PNG")
    ap.add_argument("--fake-embeddings", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.full and not qe.FROZEN.exists():
        raise SystemExit("Labeling isn't frozen yet. Run  python quick_eval.py --freeze  first, or use --peek.")

    rows, _ = qe.load_comparisons(a.full or a.peek, v1_only=a.full)
    names, y = qe.bradley_terry(rows)
    X = qe.embeddings(names, fake=a.fake_embeddings)
    p = cv_predictions(X, y, a.folds, a.seed)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lo, hi = min(y.min(), p.min()), max(y.max(), p.max())
    bins = np.linspace(lo, hi, 31)
    width = bins[1] - bins[0]

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    ax.hist(y, bins=bins, color=BLUE, edgecolor=SURFACE, linewidth=2, label="your real scores")
    ax.hist(p, bins=bins, histtype="step", color=ORANGE, linewidth=2, label="model's predictions")
    xs = np.linspace(lo, hi, 300)
    mu, sd = y.mean(), y.std()
    bell = len(y) * width * np.exp(-0.5 * ((xs - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
    ax.plot(xs, bell, color=GRAY, linewidth=1.5, linestyle=(0, (4, 3)),
            label="perfect bell curve (reference only)")

    ax.axvline(0, color=INK_2, linewidth=0.8, alpha=0.4)
    ax.set_xlabel("Bradley-Terry score   (left = liked less, right = liked more)", color=INK_2)
    ax.set_ylabel("number of images", color=INK_2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9c8c3")
    ax.tick_params(colors=INK_2)
    ax.grid(axis="y", color="#e6e5e1", linewidth=0.8)
    ax.set_axisbelow(True)

    label = "all 500 (v1 frozen)" if a.full else ("all labeled so far (peek)" if a.peek else "pilot only")
    ax.set_title(f"How your scores are spread: {len(names)} images, {label}",
                 loc="left", color=INK, fontsize=13, pad=26)
    ax.text(0, 1.02, f"real scores range {y.min():.2f} to {y.max():.2f} (spread {y.std():.2f});  "
            f"predictions range {p.min():.2f} to {p.max():.2f} (spread {p.std():.2f})",
            transform=ax.transAxes, color=INK_2, fontsize=9)
    leg = ax.legend(frameon=False, loc="upper left", fontsize=9)
    for t in leg.get_texts():
        t.set_color(INK)

    out = a.out or (qe.P500 / "results" / "score_distribution.png")
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    print(f"Saved {out}")
    print(f"Real scores: spread {y.std():.2f}. Predictions: spread {p.std():.2f} "
          f"({p.std() / y.std():.0%} of the real spread, so they bunch toward the middle).")

    if a.peek:
        with open(qe.PEEK_LOG, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')}\tplot_scores\t"
                    f"comparisons={len(rows)}\timages={len(names)}\n")
        print(f"Logged this peek to {qe.PEEK_LOG.name}.")


if __name__ == "__main__":
    main()
