import json
import os
import random
import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(os.environ.get("ORACLE_ROOT", "C:/the-oracle-of-my-vision"))
P500 = ROOT / "pipeline_500"
IMAGES = P500 / "sampled_renamed"
CORE = P500 / "results" / "core data"
LOG = CORE / "comparisons.jsonl"
EXCLUDED = CORE / "excluded_images.txt"
PROGRESS = CORE / "rejudge_467_progress.json"
OLD, NEW = "ref_467.jpg", "ref_467r.jpg"


def old_comparisons():
    out = []
    with open(LOG, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if line.strip():
                e = json.loads(line)
                if OLD in (e["image_a"], e["image_b"]):
                    out.append((i, e["image_b"] if e["image_a"] == OLD else e["image_a"]))
    return out


def load_progress(pairs):
    if PROGRESS.exists():
        return json.loads(PROGRESS.read_text(encoding="utf-8"))
    rng = random.Random()
    return {"pairs": [{"line": i, "opponent": o, "new_on_left": rng.random() < 0.5, "winner": None} for i, o in pairs]}


def save_progress(p):
    PROGRESS.write_text(json.dumps(p, indent=1), encoding="utf-8")


def finish(p):
    if not (IMAGES / NEW).exists():
        shutil.copy2(IMAGES / OLD, IMAGES / NEW)
    with open(LOG, "a", encoding="utf-8") as f:
        for q in p["pairs"]:
            a, b = (NEW, q["opponent"]) if q["new_on_left"] else (q["opponent"], NEW)
            entry = {"image_a": a, "image_b": b, "winner": q["winner"],
                     "review": f"rejudge of {OLD} (log line {q['line'] + 1}): photo replaced mid-labeling"}
            f.write(json.dumps(entry) + "\n")
    text = EXCLUDED.read_bytes().decode("utf-8") if EXCLUDED.exists() else ""
    if OLD not in text.split():
        nl = "\r\n" if "\r\n" in text else "\n"
        with open(EXCLUDED, "a", encoding="utf-8", newline="") as f:
            f.write(("" if text.endswith(("\n", "\r")) or not text else nl) + OLD + nl)
    p["finished"] = True
    save_progress(p)


def main():
    import gradio as gr

    if any(NEW in l for l in open(LOG, encoding="utf-8")):
        raise SystemExit(f"{NEW} is already in the log: the re-judging has been done. Nothing to do.")
    pairs = old_comparisons()
    if not pairs:
        raise SystemExit(f"No comparisons of {OLD} found in {LOG}.")
    p = load_progress(pairs)
    save_progress(p)

    def current():
        return next((k for k, q in enumerate(p["pairs"]) if q["winner"] is None), None)

    def show():
        k = current()
        if k is None:
            return None, None, f"All {len(p['pairs'])} done and saved into the dataset. You can close this."
        q = p["pairs"][k]
        left, right = (OLD, q["opponent"]) if q["new_on_left"] else (q["opponent"], OLD)
        with Image.open(IMAGES / left) as a, Image.open(IMAGES / right) as b:
            return a.convert("RGB"), b.convert("RGB"), f"Pair {k + 1} of {len(p['pairs'])}: which do you prefer?"

    def pick(side):
        k = current()
        if k is not None:
            q = p["pairs"][k]
            left_is_new = q["new_on_left"]
            chose_new = (side == "left") == left_is_new
            q["winner"] = NEW if chose_new else q["opponent"]
            save_progress(p)
            if current() is None and not p.get("finished"):
                finish(p)
        return show()

    with gr.Blocks(title="Re-judge ref_467") as demo:
        gr.Markdown("## Re-judging ref_467: pick the photo you prefer")
        with gr.Row():
            a = gr.Image(type="pil", interactive=False, height=520, show_label=False)
            b = gr.Image(type="pil", interactive=False, height=520, show_label=False)
        with gr.Row():
            bl = gr.Button("Left", variant="primary")
            br = gr.Button("Right", variant="primary")
        msg = gr.Markdown()
        demo.load(show, None, [a, b, msg])
        bl.click(lambda: pick("left"), None, [a, b, msg])
        br.click(lambda: pick("right"), None, [a, b, msg])
    demo.launch()


if __name__ == "__main__":
    main()
