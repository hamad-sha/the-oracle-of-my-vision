"""Exploratory simulation (added 26 Nov 2026): what if the pairing rule had been different?

My fitted Bradley-Terry scores are treated as my "true" taste. The computer replays labelling,
choosing each winner with the Bradley-Terry win probability, under two pairing rules:
  weighted = the 500-phase rule (fewer comparisons -> more likely drawn, 1/(n+1)^4, 4-step plan)
  random   = plain random pairs, no repeats (the pilot's rule)
Same number of comparisons in each. Scores are refitted from the simulated log and compared.
It shows what a pairing rule does in principle; it is not what I would actually have clicked.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quick_eval as qe
import run_tests as rt

REPS = 200
WEIGHT_POWER, BRIDGES, TARGET = 4, 200, 8
OUT = rt.OUT / "misc_pairing_sim.json"


def num(n):
    return int("".join(ch for ch in n.split("_")[1].split(".")[0] if ch.isdigit()))


def simulate_pairs(pool_old, pool_new, n_comp, rule, start_pairs, rng):
    every = pool_old + pool_new
    counts = {n: 0 for n in every}
    shown = set()
    for a, b in start_pairs:
        counts[a] += 1; counts[b] += 1; shown.add(frozenset((a, b)))
    cross = 0
    out = []
    w = lambda n: 1.0 / (counts[n] + 1) ** WEIGHT_POWER

    def draw(pool):
        p = np.array([w(n) for n in pool]); return pool[rng.choice(len(pool), p=p / p.sum())]

    while len(out) < n_comp:
        if rule == "random":
            a, b = every[rng.integers(len(every))], every[rng.integers(len(every))]
        else:
            if pool_new and cross < BRIDGES:
                a, b = draw(pool_new), draw(pool_old)
            elif pool_new and min(counts[n] for n in pool_new) < TARGET:
                low = [n for n in pool_new if counts[n] < TARGET]
                a, b = draw(low), draw(pool_new)
            elif pool_new and cross < 2 * BRIDGES:
                a, b = draw(pool_new), draw(pool_old)
            else:
                low = [n for n in every if counts[n] < TARGET]
                a, b = draw(low or every), draw(every)
        if a == b or frozenset((a, b)) in shown:
            continue
        shown.add(frozenset((a, b))); counts[a] += 1; counts[b] += 1
        if pool_new and ((a in pool_new) != (b in pool_new)):
            cross += 1
        out.append((a, b))
    return out, counts


def outcomes(pairs, s, rng):
    rows = []
    for a, b in pairs:
        p = 1 / (1 + np.exp(-(s[a] - s[b])))
        rows.append((a, b, a if rng.random() < p else b))
    return rows


def model_rho(names, X, y_fit, y_true):
    from sklearn.linear_model import RidgeCV
    p = np.zeros(len(names))
    for tr, te in rt.make_folds(names, rt.SEED):
        p[te] = RidgeCV(alphas=rt.ALPHAS).fit(X[tr], y_fit[tr]).predict(X[te])
    return rt.spearman(p, y_true)


def summarise(res):
    return {k: {"mean": float(np.mean(v)), "sd": float(np.std(v)), "range": [float(np.min(v)), float(np.max(v))]}
            for k, v in res.items()}


def main():
    t0 = time.time()
    rows, _ = qe.load_comparisons(full=True)
    names, y = qe.bradley_terry(rows)
    y = np.asarray(y); s = dict(zip(names, y)); X = qe.embeddings(names)
    old = [n for n in names if num(n) < 200]; new = [n for n in names if num(n) >= 200]
    # real pilot pairs = used comparisons between two old photos made before the 500 phase (first 1,263 log lines)
    raw = [json.loads(l) for l in open(qe.LOG, encoding="utf-8") if l.strip()][:1263]
    keep = set(names)
    pilot_pairs = [(r["image_a"], r["image_b"]) for r in raw if r["image_a"] in keep and r["image_b"] in keep]
    n_new = len(rows) - len(pilot_pairs)
    R = {"run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "reps": REPS, "pilot_pairs": len(pilot_pairs),
         "phase500_comparisons": n_new, "real_model_rho_original_scoring": None}
    R["real_model_rho_original_scoring"] = model_rho(names, X, y, y)
    rng = np.random.default_rng(2611)

    print(f"A. 500 phase: weighted vs random ({n_new} comparisons after the {len(pilot_pairs)} pilot pairs)")
    res = {}
    for rule in ("weighted", "random"):
        m = {"min_count": [], "photos_below_8": [], "score_recovery_rho": [], "model_rho_vs_true": []}
        for _ in range(REPS):
            pairs, counts = simulate_pairs(old, new, n_new, rule, pilot_pairs, rng)
            sim = outcomes(pilot_pairs + pairs, s, rng)
            sn, sy = qe.bradley_terry(sim)
            pos = {n: i for i, n in enumerate(sn)}
            fit = np.array([sy[pos[n]] if n in pos else 0.0 for n in names])  # never compared -> average
            c = np.array([counts[n] for n in names])
            m["min_count"].append(c.min()); m["photos_below_8"].append(int((c < TARGET).sum()))
            m["score_recovery_rho"].append(rt.spearman(fit, y))
            m["model_rho_vs_true"].append(model_rho(names, X, fit, y))
        res[rule] = summarise(m)
        print(f"   {rule}: " + json.dumps(res[rule]))
    R["phase500"] = res

    print("B. pilot: random (actual) vs weighted, 200 photos, 1,263 comparisons")
    pn = old; py = {n: s[n] for n in pn}; Xp = X[[names.index(n) for n in pn]]; yp = np.array([py[n] for n in pn])
    res = {}
    for rule in ("random", "weighted"):
        m = {"min_count": [], "photos_below_8": [], "score_recovery_rho": [], "model_rho_vs_true": []}
        for _ in range(REPS):
            pairs, counts = simulate_pairs(pn, [], len(pilot_pairs), rule, [], rng)
            sim = outcomes(pairs, py, rng)
            sn, sy = qe.bradley_terry(sim)
            pos = {n: i for i, n in enumerate(sn)}
            fit = np.array([sy[pos[n]] if n in pos else 0.0 for n in pn])
            c = np.array([counts[n] for n in pn])
            m["min_count"].append(c.min()); m["photos_below_8"].append(int((c < TARGET).sum()))
            m["score_recovery_rho"].append(rt.spearman(fit, yp))
            m["model_rho_vs_true"].append(model_rho(pn, Xp, fit, yp))
        res[rule] = summarise(m)
        print(f"   {rule}: " + json.dumps(res[rule]))
    R["pilot"] = res
    R["seconds"] = round(time.time() - t0)
    OUT.write_text(json.dumps(R, indent=1), encoding="utf-8")
    print(f"saved {OUT} in {R['seconds']}s")


if __name__ == "__main__":
    main()
