import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import gradio as gr

_args = sys.argv[1:]
MODE = next((a for a in _args if a in ("auto", "bridge", "newnew")), "auto")
TEST = "--test" in _args

ROOT = Path(os.environ.get("ORACLE_ROOT", "C:/the-oracle-of-my-vision"))
P500 = ROOT / "pipeline_500"
DATASET_DIR = P500 / "sampled_renamed"
LOG_PATH = P500 / "results" / "core data" / "comparisons.jsonl"
WRITE_PATH = P500 / "results" / "comparisons_TEST.jsonl" if TEST else LOG_PATH

OLD_COUNT = 200
BLOCK1_BRIDGES = 200
BLOCK3_BRIDGES = 200
NEW_TARGET = 8
MIN_TARGET = 8
WEIGHT_POWER = 4
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def image_number(name):
    return int(name.split("_")[1].split(".")[0])


def load_images():
    return sorted(
        p.name for p in DATASET_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    )


def load_log(path=LOG_PATH):
    entries = []
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))
    return entries


LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

ALL = load_images()
OLD = [n for n in ALL if image_number(n) < OLD_COUNT]
NEW = [n for n in ALL if image_number(n) >= OLD_COUNT]
OLD_SET = set(OLD)
NEW_COUNT_TOTAL = len(NEW)

if not OLD or not NEW:
    raise RuntimeError(
        f"Need both old (ref_000-199) and new (ref_200+) images in {DATASET_DIR}; "
        f"found {len(OLD)} old and {len(NEW)} new. Did you run rename_continue.py?"
    )

entries = load_log()
if not entries:
    raise RuntimeError(
        f"{LOG_PATH} is missing or empty. Copy your pilot comparisons.jsonl into "
        "pipeline_500/results/ first; otherwise the app would start a fresh log and ignore the pilot's history."
    )

if TEST:
    entries = entries + load_log(WRITE_PATH)

counts = Counter({n: 0 for n in ALL})
shown = set()
cross_total = 0
missing = 0
for e in entries:
    a, b = e["image_a"], e["image_b"]
    if a not in counts or b not in counts:
        missing += 1
    counts[a] += 1
    counts[b] += 1
    shown.add(frozenset((a, b)))
    if (a in OLD_SET) != (b in OLD_SET):
        cross_total += 1
if missing:
    print(f"WARNING: {missing} logged comparisons reference images that are not in {DATASET_DIR}.")

total = len(entries)
session = 0

new_done = 0
pick_a = 0
composites_flagged = 0
for e in entries:
    if image_number(e["image_a"]) >= OLD_COUNT or image_number(e["image_b"]) >= OLD_COUNT:
        new_done += 1
        pick_a += e["winner"] == e["image_a"]
    composites_flagged += bool(e.get("composite_a")) + bool(e.get("composite_b"))
active_secs = 0.0
last_click = None
best_pct = 0.0
IDLE_CAP = 120
ESTIMATE_FUDGE = 1.4


def current_phase():
    if MODE == "bridge":
        return 1
    if MODE == "newnew":
        return 2
    return auto_phase()


def auto_phase():
    if cross_total < BLOCK1_BRIDGES:
        return 1
    if min(counts[n] for n in NEW) < NEW_TARGET:
        return 2
    if cross_total < BLOCK1_BRIDGES + BLOCK3_BRIDGES:
        return 3
    return 4


def weight(name):
    return 1.0 / (counts[name] + 1) ** WEIGHT_POWER


def draw(pool):
    return random.choices(pool, weights=[weight(n) for n in pool])[0]


def pick_pair(phase, max_attempts=300):
    low_new = [n for n in NEW if counts[n] < NEW_TARGET]
    low_all = [n for n in ALL if counts[n] < MIN_TARGET]
    for _ in range(max_attempts):
        if phase in (1, 3):
            a, b = draw(NEW), draw(OLD)
        elif phase == 2:
            a, b = draw(low_new or NEW), draw(NEW)
        else:
            a, b = draw(low_all or ALL), draw(ALL)

        if a == b or frozenset((a, b)) in shown:
            continue
        if random.random() < 0.5:
            a, b = b, a
        return a, b
    return None


def phase_label(phase):
    if MODE == "bridge":
        return f"OLD vs NEW only - old-vs-new comparisons so far: {cross_total}"
    if MODE == "newnew":
        below = sum(counts[n] < NEW_TARGET for n in NEW)
        tail = "all new images have reached the target" if below == 0 else f"{below} new images still below {NEW_TARGET} appearances"
        return f"NEW vs NEW only - {tail}"
    if phase == 1:
        return f"Phase 1 of 4 - old vs new (bridge): {min(cross_total, BLOCK1_BRIDGES)}/{BLOCK1_BRIDGES}"
    if phase == 2:
        below = sum(counts[n] < NEW_TARGET for n in NEW)
        return f"Phase 2 of 4 - new vs new: {below} new images still below {NEW_TARGET} appearances"
    if phase == 3:
        goal = BLOCK1_BRIDGES + BLOCK3_BRIDGES
        return f"Phase 3 of 4 - old vs new (bridge): {min(cross_total, goal)}/{goal} bridges in total"
    below = sum(counts[n] < MIN_TARGET for n in ALL)
    if below == 0:
        return f"Phase 4 of 4 - MILESTONE REACHED: every image has at least {MIN_TARGET} appearances (stop, or keep going)"
    return f"Phase 4 of 4 - top-up: {below} images still below {MIN_TARGET} appearances"


def link_stats():
    parent = {n: n for n in ALL}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for pair in shown:
        a, b = tuple(pair)
        if a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    groups = len({find(n) for n in ALL})
    old_root = find(OLD[0])
    return groups, sum(find(n) == old_root for n in NEW)


def estimate_remaining():
    p1 = max(0, BLOCK1_BRIDGES - cross_total)
    new_deficit = sum(max(0, NEW_TARGET - counts[n]) for n in NEW)
    p2 = math.ceil(max(0, new_deficit - p1) / 2 * ESTIMATE_FUDGE)
    p3 = max(0, BLOCK1_BRIDGES + BLOCK3_BRIDGES - max(cross_total, BLOCK1_BRIDGES))
    old_deficit = sum(max(0, MIN_TARGET - counts[n]) for n in OLD)
    p4 = math.ceil(max(0, old_deficit - p3) / 2 * ESTIMATE_FUDGE)
    return p1 + p2 + p3 + p4


def phase_states():
    new_min = min(counts[n] for n in NEW)
    done1 = cross_total >= BLOCK1_BRIDGES
    done2 = done1 and new_min >= NEW_TARGET
    done3 = done2 and cross_total >= BLOCK1_BRIDGES + BLOCK3_BRIDGES
    done4 = done3 and min(counts[n] for n in ALL) >= MIN_TARGET
    flags = [done1, done2, done3, done4]
    cur = auto_phase()
    return ["done" if flags[i] else ("current" if i + 1 == cur else "todo") for i in range(4)]


def fmt_minutes(m):
    if m < 90:
        return f"{m:.0f} min"
    h = m / 60
    return f"{h:.1f} h"


def status_text():
    global best_pct
    values = [counts[n] for n in ALL]
    old_v = [counts[n] for n in OLD]
    new_v = [counts[n] for n in NEW]
    remaining = estimate_remaining()
    planned = new_done + remaining
    pct = 100 * new_done / planned if planned else 100
    best_pct = max(best_pct, pct)
    pct = best_pct
    groups, linked_new = link_stats()
    below_old = sum(v < MIN_TARGET for v in old_v)
    below_new = sum(v < NEW_TARGET for v in new_v)

    if active_secs > 0 and session >= 5:
        sec_per = active_secs / max(1, session - 1)
        eta = f"{fmt_minutes(remaining * sec_per / 60)} of labeling at your pace ({sec_per:.0f}s per comparison)"
    else:
        eta = "pace shown after 5 comparisons this session"

    names = ["1 Old vs new", "2 New vs new", "3 Old vs new", "4 Top-up"]
    colors = {"done": "#2e9e5b", "current": "#3b82f6", "todo": "rgba(128,128,128,.35)"}
    chips = "".join(
        f'<span style="padding:3px 10px;margin-right:6px;border-radius:12px;color:#fff;font-size:13px;'
        f'background:{colors[st]};{"font-weight:700;outline:2px solid #3b82f6;" if st == "current" else ""}">'
        f'{"[done] " if st == "done" else ""}{nm}</span>'
        for nm, st in zip(names, phase_states())
    )

    warn = []
    if groups > 1:
        warn.append(f"{groups} separate comparison groups - {NEW_COUNT_TOTAL - linked_new} new images not yet tied to the pilot scale")
    n_pick = new_done
    if n_pick >= 50 and abs(100 * pick_a / n_pick - 50) > 10:
        warn.append(f"position bias: you pick the LEFT image {100 * pick_a / n_pick:.0f}% of the time (expect ~50%)")
    if TEST:
        warn.insert(0, "TEST MODE - clicks go to comparisons_TEST.jsonl, not your real log")
    warn_html = "".join(f'<div style="color:#d97706;font-weight:600;margin-top:4px">&#9888; {w}</div>' for w in warn)

    mode_note = {"auto": "", "bridge": " (old-vs-new only mode)", "newnew": " (new-vs-new only mode)"}[MODE]
    milestone = ""
    if all(st == "done" for st in phase_states()):
        milestone = '<div style="color:#2e9e5b;font-weight:700;margin-top:6px">MILESTONE REACHED - every image has at least ' \
                    f'{MIN_TARGET} appearances. You can stop, or keep going.</div>'
    brk = ""
    if session and session % 100 == 0:
        brk = '<div style="margin-top:6px"><i>100 comparisons this session - a good moment for a break.</i></div>'

    td = 'style="padding:2px 14px 2px 0"'
    html = f"""
<div style="font-size:14px;line-height:1.45">
  <div style="margin-bottom:6px">{chips}<span style="opacity:.7">{mode_note}</span></div>
  <div style="font-weight:600">{phase_label(current_phase())}</div>
  <div style="margin:6px 0 2px">Overall progress: <b>{pct:.0f}%</b> &nbsp;({new_done} of about {planned} comparisons, ~{remaining} to go)</div>
  <div style="height:16px;border-radius:8px;background:rgba(128,128,128,.25);overflow:hidden">
    <div style="height:100%;width:{pct:.1f}%;background:#3b82f6"></div></div>
  <div style="opacity:.75;margin-top:2px;font-size:13px">Estimated time left: {eta}</div>
  <table style="margin-top:8px;border-collapse:collapse">
    <tr><td {td}><b>Appearances per image</b></td>
        <td {td}>mean all <b>{sum(values) / len(values):.1f}</b></td><td {td}>old {sum(old_v) / len(old_v):.1f}</td>
        <td {td}>new {sum(new_v) / len(new_v):.1f}</td><td {td}>min {min(values)}</td></tr>
    <tr><td {td}><b>Below target ({MIN_TARGET})</b></td><td {td}>old: {below_old}</td><td {td}>new: {below_new}</td><td></td><td></td></tr>
    <tr><td {td}><b>Link to pilot scale</b></td><td {td}>old-vs-new: {cross_total}/{BLOCK1_BRIDGES + BLOCK3_BRIDGES}</td>
        <td {td}>new images linked: {linked_new}/{len(NEW)}</td><td {td}>groups: {groups} (goal 1)</td><td></td></tr>
    <tr><td {td}><b>Totals</b></td><td {td}>logged: {total}</td><td {td}>this session: {session}</td>
        <td {td}>composites flagged: {composites_flagged}</td><td {td}>left-pick: {(100 * pick_a / n_pick) if n_pick else 50:.0f}%</td></tr>
  </table>{warn_html}{milestone}{brk}
</div>"""
    return html


def new_round():
    pair = pick_pair(current_phase())
    if pair is None:
        return None, None, status_text() + "<div style='color:#d97706;font-weight:600'>No unseen pairs left for this phase.</div>", None, None
    a, b = pair
    return str(DATASET_DIR / a), str(DATASET_DIR / b), status_text(), a, b


def choose(side, a, b, review, composite_a, composite_b):
    global total, session, cross_total, new_done, pick_a, composites_flagged, active_secs, last_click

    if a is None or b is None or frozenset((a, b)) in shown:
        return (*new_round(), "", False, False)

    winner = a if side == "A" else b
    entry = {"image_a": a, "image_b": b, "winner": winner, "review": review or ""}
    if composite_a:
        entry["composite_a"] = True
    if composite_b:
        entry["composite_b"] = True

    with open(WRITE_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

    counts[a] += 1
    counts[b] += 1
    shown.add(frozenset((a, b)))
    total += 1
    session += 1
    if (a in OLD_SET) != (b in OLD_SET):
        cross_total += 1
    if image_number(a) >= OLD_COUNT or image_number(b) >= OLD_COUNT:
        new_done += 1
        pick_a += winner == a
    composites_flagged += bool(composite_a) + bool(composite_b)
    now = time.time()
    if last_click is not None:
        active_secs += min(now - last_click, IDLE_CAP)
    last_click = now

    return (*new_round(), "", False, False)


with gr.Blocks(title="The Oracle of My Vision - 500-image labeling") as demo:
    gr.Markdown("## The Oracle of My Vision\n### Which photo do you prefer?")
    status = gr.HTML()

    a_state = gr.State(None)
    b_state = gr.State(None)

    with gr.Row():
        with gr.Column():
            img_a = gr.Image(label="A", type="filepath", height=450, interactive=False)
            composite_a = gr.Checkbox(label="A is a composite / heavily manipulated", value=False)
        with gr.Column():
            img_b = gr.Image(label="B", type="filepath", height=450, interactive=False)
            composite_b = gr.Checkbox(label="B is a composite / heavily manipulated", value=False)

    review = gr.Textbox(label="Optional note (saved, not required)")

    with gr.Row():
        btn_a = gr.Button("Prefer A", variant="primary")
        btn_b = gr.Button("Prefer B", variant="primary")

    inputs = [a_state, b_state, review, composite_a, composite_b]
    outputs = [img_a, img_b, status, a_state, b_state, review, composite_a, composite_b]

    btn_a.click(lambda a, b, r, ca, cb: choose("A", a, b, r, ca, cb), inputs, outputs)
    btn_b.click(lambda a, b, r, ca, cb: choose("B", a, b, r, ca, cb), inputs, outputs)

    demo.load(new_round, None, [img_a, img_b, status, a_state, b_state])

if __name__ == "__main__":
    print(f"Mode: {MODE}{' (TEST)' if TEST else ''} | writing to: {WRITE_PATH}")
    demo.launch(allowed_paths=[str(DATASET_DIR)])
