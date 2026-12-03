import json
import os
import random
import time
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(os.environ.get("ORACLE_ROOT", "C:/the-oracle-of-my-vision"))
P500 = ROOT / "pipeline_500"
IMAGES = P500 / "sampled_renamed"
CORE = P500 / "results" / "core data"
LOG = CORE / "comparisons.jsonl"
EXCLUDED = CORE / "excluded_images.txt"
OUT = CORE / "consistency_pairs.jsonl"
REDO = CORE / "consistency_redo_log.jsonl"
N_PAIRS = 100
SEED = 2026


def image_file(name):
    return IMAGES / (name[:-5] + ".jpg" if name.endswith("r.jpg") else name)


def plan():
    excluded = set(EXCLUDED.read_text(encoding="utf-8").split()) if EXCLUDED.exists() else set()
    rows = []
    with open(LOG, encoding="utf-8") as f:
        for i, line in enumerate(l for l in f if l.strip()):
            e = json.loads(line)
            if e["image_a"] not in excluded and e["image_b"] not in excluded:
                rows.append((i, e["image_a"], e["image_b"], e["winner"]))
    r = random.Random(SEED)
    picks = r.sample(rows, N_PAIRS)
    return [{"line": i, "a": a, "b": b, "original_winner": w, "swap": r.random() < 0.5} for i, a, b, w in picks]


def done():
    if not OUT.exists():
        return {}
    return {d["line"]: d for d in (json.loads(l) for l in open(OUT, encoding="utf-8") if l.strip())}


def main():
    import gradio as gr
    pairs = plan()

    def current():
        d = done()
        return next((p for p in pairs if p["line"] not in d), None), len(d)

    def images(p):
        left, right = (p["b"], p["a"]) if p["swap"] else (p["a"], p["b"])
        with Image.open(image_file(left)) as x, Image.open(image_file(right)) as y:
            return ImageOps.exif_transpose(x).convert("RGB"), ImageOps.exif_transpose(y).convert("RGB")

    def show(view):
        """view = -1 means the next unanswered pair; otherwise the index of a pair being looked at again."""
        d = done()
        if view >= 0 and pairs[view]["line"] in d:
            x, y = images(pairs[view])
            return view, x, y, (f"**Looking back at pair {view + 1} of {len(pairs)}** (already answered). "
                                f"Left/Right do nothing here. Press **Redo this pair** to answer it again, "
                                f"or go Forward / Back to current.")
        if view >= 0:
            p = pairs[view]
            x, y = images(p)
            return view, x, y, f"**Redoing pair {view + 1} of {len(pairs)}**: which do you prefer?"
        p, n = current()
        if p is None:
            return -1, None, None, f"All {len(pairs)} done. You can close this (or go Back to look at earlier pairs)."
        x, y = images(p)
        return -1, x, y, f"Pair {pairs.index(p) + 1} of {len(pairs)} (answered so far: {n}): which do you prefer?"

    def answered_indexes():
        d = done()
        return [k for k, p in enumerate(pairs) if p["line"] in d]

    def back(view):
        idx = answered_indexes()
        earlier = [k for k in idx if view < 0 or k < view]
        return show(earlier[-1] if earlier else view)

    def forward(view):
        later = [k for k in answered_indexes() if view >= 0 and k > view]
        return show(later[0] if later else -1)

    def go_to(k):
        k = int(k or 0) - 1
        return show(k if 0 <= k < len(pairs) and k in answered_indexes() else -1)

    def redo(view):
        d = done()
        if view < 0 or pairs[view]["line"] not in d:
            return show(view)
        line = pairs[view]["line"]
        with open(REDO, "a", encoding="utf-8") as f:
            f.write(json.dumps({"removed_row": d[line], "reason": "redone in the tool",
                                "at": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
        tmp = OUT.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for l, r in d.items() if l != line)
        os.replace(tmp, OUT)
        return show(view)

    def pick(view, side):
        d = done()
        if view >= 0 and pairs[view]["line"] in d:
            return show(view)
        p = pairs[view] if view >= 0 else current()[0]
        if p is not None:
            left, right = (p["b"], p["a"]) if p["swap"] else (p["a"], p["b"])
            rec = {"line": p["line"], "image_a": p["a"], "image_b": p["b"],
                   "winner": left if side == "left" else right, "original_winner": p["original_winner"]}
            with open(OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        return show(-1)

    with gr.Blocks(title="Consistency check") as demo:
        gr.Markdown("## Consistency check: pick the photo you prefer")
        view = gr.State(-1)
        with gr.Row():
            a = gr.Image(type="pil", interactive=False, height=520, show_label=False)
            b = gr.Image(type="pil", interactive=False, height=520, show_label=False)
        with gr.Row():
            bl = gr.Button("Left", variant="primary")
            br = gr.Button("Right", variant="primary")
        msg = gr.Markdown()
        with gr.Row():
            b_back = gr.Button("< Back")
            b_fwd = gr.Button("Forward >")
            b_now = gr.Button("Back to current")
            b_redo = gr.Button("Redo this pair", variant="stop")
        with gr.Row():
            num = gr.Number(label="Look at pair number", precision=0)
            b_go = gr.Button("Go")
        outs = [view, a, b, msg]
        demo.load(lambda: show(-1), None, outs)
        bl.click(lambda v: pick(v, "left"), view, outs)
        br.click(lambda v: pick(v, "right"), view, outs)
        b_back.click(back, view, outs)
        b_fwd.click(forward, view, outs)
        b_now.click(lambda: show(-1), None, outs)
        b_redo.click(redo, view, outs)
        b_go.click(go_to, num, outs)
    demo.launch()


if __name__ == "__main__":
    main()
