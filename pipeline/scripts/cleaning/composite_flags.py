import csv
import os
import time
from pathlib import Path

from PIL import Image

ROOT = Path(os.environ.get("ORACLE_ROOT", "C:/the-oracle-of-my-vision"))
IMAGES = ROOT / "pipeline_500" / "sampled_renamed"
OUT_CSV = ROOT / "pipeline" / "composite_flags.csv"
HEADER = ["ref_name", "flag", "note", "flagged_at"]
CHOICES = ["Composite", "Not a composite", "Unsure"]


def pilot_images():
    names = []
    for i in range(200):
        n = f"ref_{i:03d}.jpg"
        if not (IMAGES / n).exists() and (IMAGES / f"ref_{i:03d}r.jpg").exists():
            n = f"ref_{i:03d}r.jpg"
        names.append(n)
    return names


def read_flags():
    if not OUT_CSV.exists():
        return {}
    with open(OUT_CSV, newline="", encoding="utf-8-sig") as f:
        return {r["ref_name"]: r for r in csv.DictReader(f)}


def write_flags(flags, names):
    tmp = OUT_CSV.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        w.writerows(flags[n] for n in names if n in flags)
    os.replace(tmp, OUT_CSV)


def refresh_status():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import pilot_records
        pilot_records.build_review_status()
    except Exception as e:
        print(f"(review_status.csv not refreshed: {e}; run  python pilot_records.py --status-only)")


def main():
    import gradio as gr

    names = pilot_images()
    missing = [n for n in names if not (IMAGES / n).exists()]
    if missing:
        raise SystemExit(f"Missing from {IMAGES}: {missing[:10]}")

    def show(i):
        flags = read_flags()
        n = names[i]
        with Image.open(IMAGES / n) as im:
            img = im.convert("RGB")
        done = sum(1 for x in names if x in flags)
        f = flags.get(n, {})
        head = f"**{n}** ({i + 1} of {len(names)}) | flagged so far: {done} of {len(names)}"
        if f:
            head += f" | this one: **{f['flag']}**"
        return img, head, f.get("note", "")

    def mark(i, choice, note):
        flags = read_flags()
        flags[names[i]] = {"ref_name": names[i], "flag": choice, "note": note or "",
                           "flagged_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        write_flags(flags, names)
        refresh_status()
        return min(i + 1, len(names) - 1)

    flags = read_flags()
    start = next((k for k, n in enumerate(names) if n not in flags), len(names) - 1)
    with gr.Blocks(title="Pilot composites") as demo:
        gr.Markdown("## Pilot 200: is this photo a composite?\n"
                    "Judge the image only. A composite = clearly merged or heavily manipulated, not just edited.")
        img = gr.Image(type="pil", interactive=False, height=600, show_label=False)
        head = gr.Markdown()
        note = gr.Textbox(label="Comment (optional, type it before clicking)")
        with gr.Row():
            buttons = [gr.Button(c, variant="primary" if c == "Composite" else "secondary") for c in CHOICES]
        with gr.Row():
            b_prev = gr.Button("< Previous")
            jump = gr.Number(label=f"Go to image number (1 to {len(names)})", value=start + 1, precision=0)
            b_go = gr.Button("Go")
        state = gr.State(start)
        outs = [img, head, note]
        demo.load(show, state, outs)
        for b, c in zip(buttons, CHOICES):
            b.click(lambda i, t, c=c: mark(i, c, t), [state, note], state).then(show, state, outs)
        b_prev.click(lambda i: max(0, i - 1), state, state).then(show, state, outs)
        b_go.click(lambda k: max(0, min(len(names) - 1, int(k or 1) - 1)), jump, state).then(show, state, outs)
    demo.launch()


if __name__ == "__main__":
    main()
