"""
Crop / replace tool for the 300 new images (ref_200 ... ref_499).

Run (venv active):   python crop_tool_300.py
Then open the address it prints (usually http://127.0.0.1:7860).

HOW IT WORKS (images go in order, ref_200 -> ref_499; it opens on the first one you haven't reviewed)
  * Drag the LEFT / RIGHT / TOP / BOTTOM sliders to trim by a percentage (live preview).
  * Press NEXT. That is the only button you need:
      - you moved a slider  -> the crop is saved, then it moves on
      - you left the sliders alone -> the image is marked "fine", then it moves on
      - you set the sliders back to 0 on an image you cropped earlier -> it goes back to the original
    The crop is always cut from the ORIGINAL file, so re-cropping never stacks.
  * Replace image... -> (asks you to confirm) swaps the image for a random unused picture from
                        source_images, for when a watermark covers the photo or something else
                        can't be fixed by cropping. The new image can be cropped or replaced again.
                        A box next to the confirmation takes the reason: tick Watermark / Border / Other
                        and/or type a note. It is saved in false_samples.csv.
  * When you crop, tick Watermark and/or Border for what the crop removes (saved in crop_log.csv).
  * Undo replacement -> puts the previous image back (one click, repeatable).
  * Previous / Go    -> move around; a changed crop is saved when you leave, but the image is not marked fine.

NOTHING IS EVER DELETED. Where things go (all under pipeline_500/):
  originals_pre_crop/            the uncropped original of every image you crop
  replaced_out/<ref>/<time>/     the image that was swapped out (and its original)
  crop_log.csv                   every crop: ref, source, left/right/top/bottom %, pixel sizes
  false_samples.csv              removed original -> what replaced it, with the reason (active / undone)
  review_status.csv              which images you have looked at (lets you stop and resume)
  extracted_200-500.csv          replacement names are added here automatically
  rename_map.csv                 kept in sync (a backup is made the first time: rename_map.pre_tool.csv)
  sampled_300/                   the replacement's original is copied here too

SAFETY
  * Only touches ref_200 and above; the pilot images are never touched.
  * Refuses to start if comparisons on new images are already logged (changing an
    image after it was judged would change what the comparison meant). --force overrides.
  * The labeling app must not be running while you use this tool.

Options:  --first 200  --last 499  --force
"""

import csv
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
import re
import gradio as gr
from PIL import Image

ROOT = Path(os.environ.get("ORACLE_ROOT", "C:/the-oracle-of-my-vision"))
P500 = ROOT / "pipeline_500"
SAMPLED = P500 / "sampled_renamed"
SAMPLED_300 = P500 / "sampled_300"
MAP_CSV = P500 / "rename_map.csv"
MAP_BACKUP = P500 / "rename_map.pre_tool.csv"
SOURCE_DIR = ROOT / "pipeline" / "source_images"
ORIG_DIR = P500 / "originals_pre_crop"
OUT_DIR = P500 / "replaced_out"
CROP_LOG = P500 / "crop_log.csv"
REPL_CSV = P500 / "false_samples.csv"
OLD_REPL_CSV = P500 / "wrong_watermark_replacements.csv"   # earlier name; renamed automatically if still present
REVIEW_CSV = P500 / "review_status.csv"
EXTRACTED_NEW = P500 / "extracted_200-500.csv"
EXTRACTED_PILOT = ROOT / "pipeline" / "extracted_log.csv"
EXTRACTED_500 = P500 / "extracted_log.csv"
COMPARISONS = P500 / "results" / "comparisons.jsonl"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_TRIM = 40        # each slider goes 0-40 %
MIN_SIDE_PX = 64     # a crop may not leave an image smaller than this
REVIEWED = {"ok", "cropped", "reset"}

CROP_HEADER = ["timestamp", "ref_name", "source_filename", "left_pct", "right_pct", "top_pct", "bottom_pct",
               "original_size", "cropped_size", "tags"]
REPL_HEADER = ["timestamp", "ref_slot", "removed_source", "replacement_source", "old_file", "new_file", "status",
               "reason_tags", "reason_note"]
REVIEW_HEADER = ["timestamp", "ref_name", "source_filename", "status", "tags", "note"]


def arg(name, default):
    if name in sys.argv:
        return type(default)(sys.argv[sys.argv.index(name) + 1])
    return default


FIRST = arg("--first", 200)
LAST = arg("--last", 499)
FORCE = "--force" in sys.argv


# ---------------------------------------------------------------- small helpers

def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def stamp():
    t = time.time()
    return time.strftime("%Y%m%d_%H%M%S", time.localtime(t)) + f"_{int((t % 1) * 1000):03d}"


def unique_dir(parent, name):
    """parent/name, or parent/name_2, name_3 ... if that already exists, so nothing is ever overwritten."""
    d, k = parent / name, 2
    while d.exists():
        d = parent / f"{name}_{k}"
        k += 1
    return d


def ref_number(name):
    # "ref_034r.jpg" -> 34: the number after "ref_", ignoring a suffix like the "r" on a replacement
    m = re.match(r"ref_(\d+)", Path(name).name)
    if not m:
        raise ValueError(f"Not a ref image name: {name}")
    return int(m.group(1))


def read_rows(path):
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def append_row(path, header, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


def write_rows_atomic(path, rows):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    os.replace(tmp, path)


def safe_move(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        raise RuntimeError(f"{dst} already exists; stopping so nothing is overwritten.")
    shutil.move(str(src), str(dst))


# ---------------------------------------------------------------- state

if not MAP_CSV.exists():
    raise RuntimeError(f"{MAP_CSV} not found. Did rename_continue.py run?")

if COMPARISONS.exists() and not FORCE:
    n_judged = 0
    with open(COMPARISONS, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                e = json.loads(line)
                if ref_number(e["image_a"]) >= FIRST or ref_number(e["image_b"]) >= FIRST:
                    n_judged += 1
    if n_judged:
        raise RuntimeError(f"{n_judged} logged comparisons already involve images ref_{FIRST}+. Changing images now would "
                           "change what those comparisons meant. Nothing was changed. (--force overrides.)")

if not MAP_BACKUP.exists():
    shutil.copy2(MAP_CSV, MAP_BACKUP)

SLOT = {}     # number -> current file name in sampled_renamed (e.g. ref_212.jpg)
SRC = {}      # number -> original source filename in source_images
for row in read_rows(MAP_CSV):
    if row and row[0] != "new_name":
        num = ref_number(row[0])
        if FIRST <= num <= LAST:
            SLOT[num], SRC[num] = row[0], row[1]
NUMBERS = sorted(SLOT)
if not NUMBERS:
    raise RuntimeError(f"No images between ref_{FIRST} and ref_{LAST} in {MAP_CSV}.")

def migrate_csv(path, header):
    """Older versions of the tool wrote fewer columns. Add the new ones (empty), keeping a copy of the old file."""
    rows = read_rows(path)
    if rows and len(rows[0]) < len(header):
        backup = path.with_name(path.stem + ".pre_reasons.csv")
        if not backup.exists():
            shutil.copy2(path, backup)
        write_rows_atomic(path, [header] + [r + [""] * (len(header) - len(r)) for r in rows[1:]])


if OLD_REPL_CSV.exists() and not REPL_CSV.exists():
    os.replace(OLD_REPL_CSV, REPL_CSV)
    print(f"Renamed {OLD_REPL_CSV.name} -> {REPL_CSV.name}")
migrate_csv(CROP_LOG, CROP_HEADER)
migrate_csv(REPL_CSV, REPL_HEADER)
migrate_csv(REVIEW_CSV, REVIEW_HEADER)

STATUS = {}       # number -> latest review status
LAST_CROP = {}    # number -> (left, right, top, bottom) %, for the current source
LAST_TAGS = {}    # number -> ["Watermark", "Border"] ticked for that crop
for row in read_rows(REVIEW_CSV):
    if row and row[0] != "timestamp":
        num = ref_number(row[1])
        STATUS[num] = row[3]
for row in read_rows(CROP_LOG):
    if row and row[0] != "timestamp":
        num = ref_number(row[1])
        if num in SRC and SRC[num] == row[2]:
            LAST_CROP[num] = tuple(float(x) for x in row[3:7])
            LAST_TAGS[num] = [x for x in (row[9].split(";") if len(row) > 9 else []) if x]

_pool = None
_used = None
_orig_cache = {}


def save_map():
    rows = [["new_name", "source_filename"]]
    existing = read_rows(MAP_CSV)
    outside = [r for r in existing if r and r[0] != "new_name" and not (FIRST <= ref_number(r[0]) <= LAST)]
    rows += outside + [[SLOT[n], SRC[n]] for n in NUMBERS]
    rows[1:] = sorted(rows[1:], key=lambda r: ref_number(r[0]))
    write_rows_atomic(MAP_CSV, rows)


# ---------------------------------------------------------------- images

def load_original(n):
    key = (n, SRC[n])
    if key not in _orig_cache:
        _orig_cache.clear()
        path = SOURCE_DIR / SRC[n]
        if not path.exists():
            raise RuntimeError(f"Original {SRC[n]} is missing from source_images.")
        with Image.open(path) as im:
            im.load()
            _orig_cache[key] = im.copy()
    return _orig_cache[key]


def crop_box(w, h, l, r, t, b):
    return round(w * l / 100), round(h * t / 100), w - round(w * r / 100), h - round(h * b / 100)


def crop_preview(n, l, r, t, b):
    img = load_original(n)
    w, h = img.size
    left, top, right, bottom = crop_box(w, h, l, r, t, b)
    if right - left < MIN_SIDE_PX or bottom - top < MIN_SIDE_PX:
        return img, False
    return img.crop((left, top, right, bottom)), True


def save_image(img, path):
    ext = path.suffix.lower()
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    if ext in (".jpg", ".jpeg"):
        img.convert("RGB").save(tmp, format="JPEG", quality=95, subsampling=0)
    elif ext == ".png":
        img.save(tmp, format="PNG")
    else:
        img.save(tmp, format="WEBP", quality=95)
    os.replace(tmp, path)


def atomic_copy(src, dst):
    tmp = dst.with_name(dst.stem + ".tmp" + dst.suffix)
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


# ---------------------------------------------------------------- actions

def do_mark_ok(n):
    if STATUS.get(n) != "cropped":
        STATUS[n] = "ok"
        append_row(REVIEW_CSV, REVIEW_HEADER, [now(), SLOT[n], SRC[n], "ok", "", ""])
    return f"{SLOT[n]}: marked fine."


def do_apply_crop(n, l, r, t, b, tags=()):
    """returns (saved: bool, message)"""
    if not (l or r or t or b):
        return True, do_reset(n)
    img = load_original(n)
    w, h = img.size
    cropped, ok = crop_preview(n, l, r, t, b)
    if not ok:
        return False, f"Crop too aggressive: the image would be under {MIN_SIDE_PX}px on a side. Nothing saved."
    ORIG_DIR.mkdir(parents=True, exist_ok=True)
    backup = ORIG_DIR / SLOT[n]
    if not backup.exists():
        shutil.copy2(SOURCE_DIR / SRC[n], backup)
    save_image(cropped, SAMPLED / SLOT[n])
    LAST_CROP[n] = (l, r, t, b)
    LAST_TAGS[n] = list(tags)
    STATUS[n] = "cropped"
    append_row(CROP_LOG, CROP_HEADER, [now(), SLOT[n], SRC[n], l, r, t, b, f"{w}x{h}", f"{cropped.size[0]}x{cropped.size[1]}", ";".join(tags)])
    append_row(REVIEW_CSV, REVIEW_HEADER, [now(), SLOT[n], SRC[n], "cropped", ";".join(tags), ""])
    return True, f"{SLOT[n]}: cropped {w}x{h} -> {cropped.size[0]}x{cropped.size[1]}. Original kept in originals_pre_crop/."


def do_reset(n):
    atomic_copy(SOURCE_DIR / SRC[n], SAMPLED / SLOT[n])
    LAST_CROP.pop(n, None)
    LAST_TAGS.pop(n, None)
    STATUS[n] = "reset"
    w, h = load_original(n).size
    append_row(CROP_LOG, CROP_HEADER, [now(), SLOT[n], SRC[n], 0, 0, 0, 0, f"{w}x{h}", f"{w}x{h}", ""])
    append_row(REVIEW_CSV, REVIEW_HEADER, [now(), SLOT[n], SRC[n], "reset", "", ""])
    return f"{SLOT[n]}: back to the original."


def do_retag(n, tags):
    """Change only the Watermark/Border ticks of an already-cropped image (no re-saving of the image)."""
    l, r, t, b = LAST_CROP[n]
    w, h = load_original(n).size
    left, top, right, bottom = crop_box(w, h, l, r, t, b)
    LAST_TAGS[n] = list(tags)
    append_row(CROP_LOG, CROP_HEADER, [now(), SLOT[n], SRC[n], l, r, t, b, f"{w}x{h}", f"{right - left}x{bottom - top}", ";".join(tags)])
    append_row(REVIEW_CSV, REVIEW_HEADER, [now(), SLOT[n], SRC[n], "cropped", ";".join(tags), ""])
    return f"{SLOT[n]}: tags saved ({', '.join(tags) or 'none'})."


def excluded_names():
    names = set()
    for path in (EXTRACTED_PILOT, EXTRACTED_500, EXTRACTED_NEW):
        for row in read_rows(path):
            if row and row[0] != "source_filename":
                names.add(row[0])
    for row in read_rows(REPL_CSV):
        if row and row[0] != "timestamp":
            names.update((row[2], row[3]))
    names.update(SRC.values())
    return names


def draw_candidate():
    global _pool, _used
    if _pool is None:
        _pool = [p.name for p in os.scandir(SOURCE_DIR) if p.is_file() and Path(p.name).suffix.lower() in VALID_EXTENSIONS]
        _used = excluded_names()
    rng = random.SystemRandom()
    for _ in range(2000):
        name = rng.choice(_pool)
        if name in _used:
            continue
        try:
            with Image.open(SOURCE_DIR / name) as im:
                im.verify()
        except Exception:
            _used.add(name)
            continue
        return name
    raise RuntimeError("Could not find an unused, readable image in source_images.")


def do_replace(n, tags=(), note=""):
    old_file, old_src = SLOT[n], SRC[n]
    cand = draw_candidate()
    stem = Path(old_file).stem
    new_file = stem + Path(cand).suffix.lower()
    run_dir = unique_dir(OUT_DIR / stem, stamp())

    # 1) stage the new image next to the slot, 2) set the old files aside, 3) swap in the new one
    staged = SAMPLED / (stem + ".staged" + Path(new_file).suffix)
    shutil.copy2(SOURCE_DIR / cand, staged)
    safe_move(SAMPLED / old_file, run_dir / old_file)
    if (ORIG_DIR / old_file).exists():
        safe_move(ORIG_DIR / old_file, run_dir / ("original__" + old_file))
    os.replace(staged, SAMPLED / new_file)

    if not (SAMPLED_300 / cand).exists():
        SAMPLED_300.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SOURCE_DIR / cand, SAMPLED_300 / cand)
    SLOT[n], SRC[n] = new_file, cand
    save_map()
    new_log = not EXTRACTED_NEW.exists() or EXTRACTED_NEW.stat().st_size == 0
    with open(EXTRACTED_NEW, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_log:
            w.writerow(["source_filename"])
        w.writerow([cand])
    append_row(REPL_CSV, REPL_HEADER, [run_dir.name, stem, old_src, cand, old_file, new_file, "active",
                                         ";".join(tags), (note or "").strip()])
    append_row(REVIEW_CSV, REVIEW_HEADER, [now(), new_file, cand, "replaced", ";".join(tags), (note or "").strip()])
    _used.add(cand)
    LAST_CROP.pop(n, None)
    LAST_TAGS.pop(n, None)
    STATUS[n] = "replaced"
    return f"{stem}: replaced. Removed {old_src} (set aside in replaced_out/). New image: {cand}."


def do_undo(n):
    rows = read_rows(REPL_CSV)
    stem = Path(SLOT[n]).stem
    idx = None
    for i in range(len(rows) - 1, 0, -1):
        if rows[i][1] == stem and rows[i][6] == "active":
            idx = i
            break
    if idx is None:
        return f"{SLOT[n]}: no active replacement to undo."
    run_name, _, removed_src, repl_src, old_file, new_file = rows[idx][:6]
    run_dir = OUT_DIR / stem / run_name
    if not (run_dir / old_file).exists():
        return f"Cannot undo: {run_dir / old_file} is missing."

    undone_dir = unique_dir(run_dir, "undone_replacement")
    safe_move(SAMPLED / SLOT[n], undone_dir / SLOT[n])
    if (ORIG_DIR / SLOT[n]).exists():
        safe_move(ORIG_DIR / SLOT[n], undone_dir / ("original__" + SLOT[n]))
    shutil.move(str(run_dir / old_file), str(SAMPLED / old_file))
    if (run_dir / ("original__" + old_file)).exists():
        ORIG_DIR.mkdir(parents=True, exist_ok=True)
        shutil.move(str(run_dir / ("original__" + old_file)), str(ORIG_DIR / old_file))

    SLOT[n], SRC[n] = old_file, removed_src
    save_map()
    rows[idx][6] = "undone"
    write_rows_atomic(REPL_CSV, rows)
    LAST_CROP.pop(n, None)
    LAST_TAGS.pop(n, None)
    for row in read_rows(CROP_LOG):   # restore this image's last crop values, if it had one
        if row and row[0] != "timestamp" and row[1] == old_file and row[2] == removed_src:
            LAST_CROP[n] = tuple(float(x) for x in row[3:7])
            LAST_TAGS[n] = [x for x in (row[9].split(";") if len(row) > 9 else []) if x]
    STATUS[n] = "cropped" if any(LAST_CROP.get(n, (0, 0, 0, 0))) else "ok"
    append_row(REVIEW_CSV, REVIEW_HEADER, [now(), old_file, removed_src, STATUS[n], ";".join(LAST_TAGS.get(n, [])), ""])
    return f"{old_file}: previous image put back ({removed_src})."


# ---------------------------------------------------------------- display

def progress_md():
    reviewed = sum(STATUS.get(n) in REVIEWED for n in NUMBERS)
    cropped = sum(STATUS.get(n) == "cropped" for n in NUMBERS)
    active = sum(1 for r in read_rows(REPL_CSV)[1:] if r and r[6] == "active")
    pct = 100 * reviewed / len(NUMBERS)
    return (f'<div style="font-size:14px"><b>Reviewed {reviewed}/{len(NUMBERS)}</b> ({pct:.0f}%) &nbsp;|&nbsp; '
            f'cropped: {cropped} &nbsp;|&nbsp; replaced: {active}</div>'
            f'<div style="height:12px;border-radius:6px;background:rgba(128,128,128,.25);overflow:hidden;margin-top:4px">'
            f'<div style="height:100%;width:{pct:.1f}%;background:#3b82f6"></div></div>')


def info_md(n):
    w, h = load_original(n).size
    status = STATUS.get(n) or "not reviewed yet"
    return (f"### {SLOT[n]}  \nsource: `{SRC[n]}` &nbsp;|&nbsp; original size {w}x{h} &nbsp;|&nbsp; status: **{status}**")


def preview(n, l, r, t, b):
    img, ok = crop_preview(n, l, r, t, b)
    w, h = load_original(n).size
    note = "" if ok else f"  \n:warning: that crop would leave under {MIN_SIDE_PX}px, so it can't be applied."
    return img, f"Result: {img.size[0]}x{img.size[1]} (from {w}x{h}){note}"


def clamp(n):
    return min(max(n, NUMBERS[0]), NUMBERS[-1])


def next_unreviewed(n):
    ordered = [x for x in NUMBERS if x > n] + [x for x in NUMBERS if x <= n]
    for x in ordered:
        if STATUS.get(x) not in REVIEWED:
            return x
    return n


def render(n, msg=""):
    n = clamp(n)
    l, r, t, b = LAST_CROP.get(n, (0, 0, 0, 0))
    img, result = preview(n, l, r, t, b)
    return (img, info_md(n), l, r, t, b, result, n, n, progress_md(), msg, gr.update(visible=False),
            LAST_TAGS.get(n, []), [], "")


def commit(n, l, r, t, b, tags, mark_fine):
    """Save whatever the sliders/ticks say (if it differs from what is saved). Returns (ok, message)."""
    vals = (float(l), float(r), float(t), float(b))
    saved = tuple(float(x) for x in LAST_CROP.get(n, (0, 0, 0, 0)))
    tags = list(tags or [])
    if vals != saved:
        return do_apply_crop(n, *vals, tags)   # all zero = back to the original
    if STATUS.get(n) == "cropped" and sorted(tags) != sorted(LAST_TAGS.get(n, [])):
        return True, do_retag(n, tags)
    if mark_fine and STATUS.get(n) not in REVIEWED:
        return True, do_mark_ok(n)
    return True, ""


def go_next(n, l, r, t, b, tags):
    """The one 'Next' button: crop if you moved a slider, otherwise mark fine; then move on."""
    ok, msg = commit(n, l, r, t, b, tags, mark_fine=True)
    if not ok:
        return render(n, msg)
    if n >= NUMBERS[-1]:
        return render(n, (msg + " That was the last image.").strip())
    return render(n + 1, msg)


def go_elsewhere(target, n, l, r, t, b, tags):
    """Previous / Go: also saves a changed crop (so nothing is lost), but does not mark the image fine."""
    ok, msg = commit(n, l, r, t, b, tags, mark_fine=False)
    if not ok:
        return render(n, msg)
    return render(target(n), msg)


def build_ui():
    with gr.Blocks(title="Crop / replace tool - the 300 new images") as demo:
        gr.Markdown("## Crop / replace tool")
        progress = gr.HTML()
        info = gr.Markdown()
        img = gr.Image(label="Preview (what will be saved)", type="pil", interactive=False, height=520)
        result = gr.Markdown()
        with gr.Row():
            s_left = gr.Slider(0, MAX_TRIM, value=0, step=0.5, label="Trim LEFT %")
            s_right = gr.Slider(0, MAX_TRIM, value=0, step=0.5, label="Trim RIGHT %")
        with gr.Row():
            s_top = gr.Slider(0, MAX_TRIM, value=0, step=0.5, label="Trim TOP %")
            s_bottom = gr.Slider(0, MAX_TRIM, value=0, step=0.5, label="Trim BOTTOM %")
        crop_tags = gr.CheckboxGroup(["Watermark", "Border"], label="What is this crop removing? (tick if you crop)", value=[])
        with gr.Row():
            b_prev = gr.Button("< Previous")
            b_next = gr.Button("Next >  (saves your crop, or marks it fine)", variant="primary")
        with gr.Row():
            b_replace = gr.Button("Replace image...", variant="stop")
            b_undo = gr.Button("Undo replacement")
        with gr.Group(visible=False) as confirm:
            gr.Markdown("**Replace this image with a new random one?** The current image is set aside, not deleted.")
            r_tags = gr.CheckboxGroup(["Watermark", "Border", "Other"], label="Why are you replacing it?", value=[])
            r_note = gr.Textbox(label="Reason (optional note)", placeholder="e.g. large 'Copyright' text across the subject")
            with gr.Row():
                b_yes = gr.Button("Yes, replace", variant="stop")
                b_no = gr.Button("Cancel")
        with gr.Row():
            jump = gr.Number(label="Go to ref number", value=NUMBERS[0], precision=0)
            b_go = gr.Button("Go")
        msg = gr.Markdown()
        state = gr.State(NUMBERS[0])

        outs = [img, info, s_left, s_right, s_top, s_bottom, result, state, jump, progress, msg, confirm,
                crop_tags, r_tags, r_note]
        sliders = [state, s_left, s_right, s_top, s_bottom, crop_tags]
        slider_only = [state, s_left, s_right, s_top, s_bottom]

        def on_slider(n, l, r, t, b):
            return preview(n, l, r, t, b)

        for s in (s_left, s_right, s_top, s_bottom):
            event = getattr(s, "input", None) or s.change
            event(on_slider, slider_only, [img, result], show_progress="hidden")

        def guarded(fn):
            def run(*a):
                try:
                    return fn(*a)
                except Exception as e:  # show the problem in the page instead of crashing
                    return render(a[0], f":warning: {e}")
            return run

        b_next.click(guarded(go_next), sliders, outs)
        b_prev.click(guarded(lambda n, l, r, t, b, tg: go_elsewhere(lambda x: x - 1, n, l, r, t, b, tg)), sliders, outs)
        b_go.click(guarded(lambda n, l, r, t, b, tg, j: go_elsewhere(lambda x: int(j or x), n, l, r, t, b, tg)), sliders + [jump], outs)
        b_replace.click(lambda: (gr.update(visible=True), "Confirm below."), None, [confirm, msg])
        b_no.click(lambda: (gr.update(visible=False), "Cancelled."), None, [confirm, msg])
        b_yes.click(guarded(lambda n, l, r, t, b, tg, rt, rn: render(n, do_replace(n, rt, rn))), sliders + [r_tags, r_note], outs)
        b_undo.click(guarded(lambda n, *_: render(n, do_undo(n))), sliders, outs)
        demo.load(lambda: render(next_unreviewed(NUMBERS[0] - 1) if any(STATUS.get(x) in REVIEWED for x in NUMBERS) else NUMBERS[0]), None, outs)
    return demo


if __name__ == "__main__":
    print(f"Images {FIRST}-{LAST}: {len(NUMBERS)} | source: {SOURCE_DIR}")
    build_ui().launch()
