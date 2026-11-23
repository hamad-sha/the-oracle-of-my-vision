"""
Replace pilot image ref_034 (over-cropped) with a RANDOM unused image from source_images, saved
as ref_034r, then compare it against every image ref_034 was ever compared with.
Same method as the Replace button in crop_tool_300.py.

Run it with the labeling app CLOSED:
    python replace_ref034.py              # step by step, asks before changing anything
    python replace_ref034.py --dry-run    # draws and shows a candidate, changes nothing

Steps:
  1. Draws a random image from pipeline/source_images that has never been used anywhere
     (pilot, the 300, or any earlier replacement) and shows it next to the current ref_034.
  2. Asks: use it? If no, you must give a data-quality reason (watermark, border, composite,
     too small, duplicate, other). Not liking the photo is NOT a reason: that would make the
     replacement hand-picked instead of random. Every draw and decision is logged.
  3. Optional crop (percent off each side, for borders/watermarks), with a preview.
  4. Final "Go ahead?". Then: saves ref_034r.jpg, moves ref_034.jpg to
     pipeline_500/replaced_out/ref_034/<time>/ (nothing deleted), excludes ref_034's old
     comparisons, logs the swap in false_samples.csv (+ crop_log.csv), marks the new source as
     used, and queues ref_034's previous opponents. comparisons.jsonl is never edited.
  5. Offers to open the labeling app in queue mode (random sides).
"""

import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def _find_root():
    # ORACLE_ROOT wins if set; otherwise walk up from this script until a folder holding
    # pipeline_500 is found, so the same script works on Windows and on the Mac.
    if os.environ.get("ORACLE_ROOT"):
        return Path(os.environ["ORACLE_ROOT"])
    for d in Path(__file__).resolve().parents:
        if (d / "pipeline_500").is_dir():
            return d
    return Path("C:/the-oracle-of-my-vision")


ROOT = _find_root()
P500 = ROOT / "pipeline_500"
CORE = P500 / "results" / "core data"
LOG = CORE / "comparisons.jsonl"
EXCLUDE = CORE / "excluded_images.txt"
QUEUE = CORE / "queue_ref_034r.json"
IMAGES = P500 / "sampled_renamed"
SOURCE_DIR = ROOT / "pipeline" / "source_images"
OUT = P500 / "replaced_out" / "ref_034"
PREVIEWS = OUT / "previews"
DRAWS_LOG = OUT / "draws_log.csv"          # every candidate shown and what you decided
REPL_CSV = P500 / "false_samples.csv"
CROP_LOG = P500 / "crop_log.csv"
EXTRACTED_NEW = P500 / "extracted_200-500.csv"
USED_LISTS = [ROOT / "pipeline" / "extracted_log.csv", P500 / "extracted_log.csv", EXTRACTED_NEW]
MAPS = [P500 / "rename_map.csv", ROOT / "pipeline" / "results" / "pilot_rename_map.csv"]
OLD, NEW = "ref_034.jpg", "ref_034r.jpg"
VALID = {".jpg", ".jpeg", ".png", ".webp"}
APP = Path(__file__).resolve().parent / "labeling_app_500.py"
REASONS = {"1": "watermark", "2": "border", "3": "composite/manipulated", "4": "too small",
           "5": "duplicate of another image", "6": "other"}

REPL_HEADER = ["timestamp", "ref_slot", "removed_source", "replacement_source", "old_file", "new_file", "status",
               "reason_tags", "reason_note"]
CROP_HEADER = ["timestamp", "ref_name", "source_filename", "left_pct", "right_pct", "top_pct", "bottom_pct",
               "original_size", "cropped_size", "tags"]
DRAWS_HEADER = ["timestamp", "candidate", "decision", "reason"]


# ---------- helpers ----------

def now():
    return datetime.now().isoformat(timespec="seconds")


def ask(prompt):
    try:
        return input(prompt).strip()
    except EOFError:
        return ""


def yes(prompt):
    while True:
        a = ask(prompt + " (y/n): ").lower()
        if a in ("y", "yes"):
            return True
        if a in ("n", "no"):
            return False


def read_rows(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.reader(f))


def append_row(path, header, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


def ensure_writable(*paths):
    # stop cleanly before changing anything if a CSV is open in Excel
    for p in paths:
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a", encoding="utf-8"):
                pass
        except OSError as e:
            raise SystemExit(f"Can't write to {p.name} ({e.strerror or e}). Close it in Excel and run again. Nothing changed.")


def open_file(path):
    try:
        if sys.platform == "darwin":
            subprocess.run(["open", str(path)], check=False)
        elif os.name == "nt":
            os.startfile(str(path))  # noqa
        else:
            subprocess.run(["xdg-open", str(path)], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass
    print(f"  (preview: {path})")


def side_by_side(left, right, labels, name):
    from PIL import Image, ImageDraw
    h = 700
    ims = [im.resize((max(1, round(im.width * h / im.height)), h)) for im in (left, right)]
    pad, top = 30, 50
    sheet = Image.new("RGB", (sum(im.width for im in ims) + pad * 3, h + top + pad), (20, 20, 20))
    d = ImageDraw.Draw(sheet)
    x = pad
    for im, lab in zip(ims, labels):
        sheet.paste(im, (x, top))
        d.text((x, 18), lab, fill=(230, 230, 230))
        x += im.width + pad
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    out = PREVIEWS / f"{name}_{datetime.now().strftime('%H%M%S_%f')}.jpg"
    sheet.save(out, quality=90)
    open_file(out)


# ---------- the steps ----------

def used_sources():
    used = set()
    for p in USED_LISTS:
        used.update(r[0] for r in read_rows(p) if r and r[0] != "source_filename")
    for r in read_rows(REPL_CSV):
        if r and r[0] != "timestamp" and len(r) > 3:
            used.update((r[2], r[3]))
    for p in MAPS:
        rows = read_rows(p)
        if rows:
            hdr = rows[0]
            col = hdr.index("source_filename") if "source_filename" in hdr else 1
            used.update(r[col] for r in rows[1:] if len(r) > col)
    used.update(r[1] for r in read_rows(DRAWS_LOG)[1:] if len(r) > 1)   # rejected draws stay used
    used.discard("")
    return used


def draw(pool, used):
    from PIL import Image
    rng = random.SystemRandom()
    for _ in range(5000):
        name = rng.choice(pool)
        if name in used:
            continue
        try:
            with Image.open(SOURCE_DIR / name) as im:
                im.verify()
            return name
        except Exception:
            used.add(name)
    raise SystemExit("Couldn't find an unused, readable image in source_images.")


def opponents():
    opp = []
    with open(LOG, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                e = json.loads(line)
                if OLD in (e["image_a"], e["image_b"]):
                    o = e["image_b"] if e["image_a"] == OLD else e["image_a"]
                    if o not in opp:
                        opp.append(o)
    return opp


def old_source():
    for p in MAPS:
        rows = read_rows(p)
        if rows:
            hdr = rows[0]
            n = hdr.index("new_name") if "new_name" in hdr else 0
            s = hdr.index("source_filename") if "source_filename" in hdr else 1
            for r in rows[1:]:
                if len(r) > max(n, s) and r[n].strip() == OLD:
                    return r[s].strip()
    return ""


def choose_crop(orig, current):
    while True:
        print("\nCrop it? Four numbers = percent off LEFT RIGHT TOP BOTTOM (e.g. 0 0 5 5).")
        print("Only to remove borders or watermarks. Press Enter for no crop.")
        s = ask("crop: ")
        if not s:
            return None, orig, []
        try:
            l, r, t, b = [float(x) for x in s.replace(",", " ").split()]
            assert all(0 <= v <= 40 for v in (l, r, t, b))
        except Exception:
            print("Need four numbers between 0 and 40, like: 0 0 5 5")
            continue
        w, h = orig.size
        im = orig.crop((round(w * l / 100), round(h * t / 100), round(w * (1 - r / 100)), round(h * (1 - b / 100))))
        side_by_side(orig, im, ["drawn image (uncropped)", f"cropped {im.width}x{im.height}  [{l} {r} {t} {b}]"], "crop")
        if yes("Use this crop?"):
            tags = []
            if yes("  Does the crop remove a watermark?"):
                tags.append("watermark")
            if yes("  Does the crop remove a border?"):
                tags.append("border")
            return [l, r, t, b], im, tags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    print(f"Project folder: {ROOT}")
    if (IMAGES / NEW).exists():
        raise SystemExit(f"{NEW} already exists, so the replacement is done. Next: python labeling_app_500.py queue")
    if not (IMAGES / OLD).exists():
        raise SystemExit(f"{OLD} is not in {IMAGES}.")
    if not SOURCE_DIR.is_dir():
        raise SystemExit(f"Image pool not found: {SOURCE_DIR}")
    if not a.dry_run:
        ensure_writable(DRAWS_LOG, REPL_CSV, CROP_LOG, EXTRACTED_NEW, EXCLUDE, QUEUE)

    from PIL import Image
    current = Image.open(IMAGES / OLD).convert("RGB")
    pool = [p.name for p in os.scandir(SOURCE_DIR) if p.is_file() and Path(p.name).suffix.lower() in VALID]
    used = used_sources()
    opp = [o for o in opponents() if (IMAGES / o).exists()]
    print(f"Pool: {len(pool)} images, {len(used & set(pool))} already used. ref_034 had {len(opp)} opponents.")

    while True:
        cand = draw(pool, used)
        orig = Image.open(SOURCE_DIR / cand).convert("RGB")
        print(f"\nDrawn at random: {cand}  ({orig.width}x{orig.height})")
        side_by_side(current, orig, ["current ref_034 (being replaced)", f"random draw: {cand}"], "draw")
        if a.dry_run:
            print("Dry run: nothing changed, nothing logged.")
            return
        if yes("Use this image?"):
            append_row(DRAWS_LOG, DRAWS_HEADER, [now(), cand, "accepted", ""])
            break
        print("Reject only for a data-quality reason (not taste):")
        for k, v in REASONS.items():
            print(f"  {k} = {v}")
        r = ""
        while r not in REASONS:
            r = ask("reason number (or Enter to keep this image after all): ")
            if r == "":
                break
        if r == "":
            append_row(DRAWS_LOG, DRAWS_HEADER, [now(), cand, "accepted", ""])
            break
        reason = REASONS[r] + ((": " + ask("short note: ")) if r == "6" else "")
        append_row(DRAWS_LOG, DRAWS_HEADER, [now(), cand, "rejected", reason])
        used.add(cand)
        print("Logged. Drawing another...")

    crop, im, tags = choose_crop(orig, current)

    print(f"\nAbout to: save {cand} as {NEW}" + (f" (cropped {crop})" if crop else "") +
          f", move {OLD} into replaced_out, exclude {OLD}'s old comparisons,\nand queue {len(opp)} comparisons for {NEW}.")
    if not yes("Go ahead?"):
        print("Stopped. Nothing changed (the draw is logged in draws_log.csv).")
        return

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUT / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SOURCE_DIR / cand, run_dir / ("new_original__" + cand))
    im.save(IMAGES / NEW, quality=95, subsampling=0)
    shutil.move(str(IMAGES / OLD), str(run_dir / OLD))

    if OLD not in {l.strip() for l in (EXCLUDE.read_text(encoding="utf-8").splitlines() if EXCLUDE.exists() else [])}:
        with open(EXCLUDE, "a", encoding="utf-8") as f:
            f.write(OLD + "\n")
    src_old = old_source()
    append_row(REPL_CSV, REPL_HEADER, [stamp, "ref_034", src_old, cand, OLD, NEW, "active",
                                       "", "pilot image over-cropped; replaced with random unused image"])
    append_row(EXTRACTED_NEW, ["source_filename"], [cand])
    if crop:
        append_row(CROP_LOG, CROP_HEADER, [now(), NEW, cand, *crop, f"{orig.width}x{orig.height}",
                                           f"{im.width}x{im.height}", ";".join(tags)])
    QUEUE.write_text(json.dumps({"image": NEW, "replaces": OLD, "method": "random unused image from source_images",
                                 "source": cand, "removed_source": src_old, "crop_percent_LRTB": crop,
                                 "created": stamp, "opponents": opp}, indent=2), encoding="utf-8")

    print(f"\nDone. {NEW} = {cand}. Old {OLD} is in {run_dir}.")
    print(f"Logged in false_samples.csv{' and crop_log.csv' if crop else ''}; queue of {len(opp)} written.")
    if APP.exists() and yes("Open the labeling app for its comparisons now?"):
        print("Close the app when the status line says the queue is finished.")
        subprocess.run([sys.executable, str(APP), "queue"])
    else:
        print("Later, run:  python labeling_app_500.py queue")


if __name__ == "__main__":
    main()
