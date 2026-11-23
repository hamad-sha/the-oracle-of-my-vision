"""
Restore the ORIGINAL (uncropped) versions of the 300 new images, ref_200 ... ref_499.

Why: you cropped some of the 300 by hand and don't remember which. rename_map.csv
records which original file each ref_XXX came from, so the originals can be put
back under the same ref_XXX names, in the same sequence.

Doing this ALSO gives you the ground truth you wanted: every ref_XXX whose current
file differs from its original is one you modified. That list is saved, and
validate_crop_detection.py then checks whether the cropped-image detector (the one
reconcile_pilot.py uses for the pilot) finds the same images blind.

Safety:
  * DRY RUN by default: prints what it would do and changes nothing.
    Add --apply to actually do it.
  * Your cropped versions are copied to pipeline_500/cropped_backup_300/ BEFORE
    anything is overwritten (an existing backup is never overwritten).
  * Only touches ref_200 and above. The pilot images are never touched.
  * Refuses to run if comparisons.jsonl already has comparisons involving a new
    image (restoring after labeling started would change images that were already
    judged). --force overrides this; you almost certainly don't want it.
  * The originals come from pipeline/source_images (the authoritative copy).

Usage (from the folder this file is in, venv active):
    python restore_originals_300.py            # dry run
    python restore_originals_300.py --apply    # do it
"""

import csv
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(os.environ.get("ORACLE_ROOT", "C:/the-oracle-of-my-vision"))
P500 = ROOT / "pipeline_500"
RENAMED_DIR = P500 / "sampled_renamed"
MAP_CSV = P500 / "rename_map.csv"
SOURCE_DIR = ROOT / "pipeline" / "source_images"
SAMPLED_300 = P500 / "sampled_300"
BACKUP_DIR = P500 / "cropped_backup_300"
REPORT = P500 / "results" / "restore_300_report.csv"
LOG_PATH = P500 / "results" / "comparisons.jsonl"

FIRST_NEW = 200


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pixel_size(path):
    with Image.open(path) as im:
        return im.size  # (width, height), read from the header only


def ref_number(name):
    return int(name.split("_")[1].split(".")[0])


def new_image_comparisons():
    if not LOG_PATH.exists():
        return 0
    n = 0
    with open(LOG_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            if ref_number(e["image_a"]) >= FIRST_NEW or ref_number(e["image_b"]) >= FIRST_NEW:
                n += 1
    return n


def read_map():
    rows = []
    with open(MAP_CSV, "r", newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if row and row[0] != "new_name":
                rows.append((row[0], row[1]))
    return rows


def main():
    apply = "--apply" in sys.argv
    force = "--force" in sys.argv

    if not MAP_CSV.exists():
        sys.exit(f"STOP: {MAP_CSV} not found. Did rename_continue.py run?")
    rows = read_map()
    if not rows:
        sys.exit("STOP: rename_map.csv is empty.")
    bad = [n for n, _ in rows if ref_number(n) < FIRST_NEW]
    if bad:
        sys.exit(f"STOP: rename_map.csv lists pilot images ({bad[:5]}...). This script only handles ref_{FIRST_NEW}+.")

    report = []
    info_sampled_mismatch = 0
    for new_name, src_name in rows:
        cur = RENAMED_DIR / new_name
        src = SOURCE_DIR / src_name
        if not src.exists():
            report.append([new_name, src_name, "missing_source", "", "", "", ""])
            continue
        h_src = sha256(src)
        size_src = pixel_size(src)
        sm = SAMPLED_300 / src_name
        if sm.exists() and sha256(sm) != h_src:
            info_sampled_mismatch += 1
        if not cur.exists():
            report.append([new_name, src_name, "missing_current", "", f"{size_src[0]}x{size_src[1]}", "", ""])
            continue
        size_cur = pixel_size(cur)
        modified = sha256(cur) != h_src
        status = "modified" if modified else "unchanged"
        report.append([
            new_name, src_name, status,
            f"{size_cur[0]}x{size_cur[1]}", f"{size_src[0]}x{size_src[1]}",
            "yes" if size_cur != size_src else "no",
            "yes" if modified else "no",
        ])

    count = lambda s: sum(r[2] == s for r in report)
    resized = sum(r[2] == "modified" and r[5] == "yes" for r in report)
    print(f"Images in rename_map.csv: {len(rows)}")
    print(f"  unchanged (identical to the original): {count('unchanged')}")
    print(f"  modified (differs from the original):  {count('modified')}")
    print(f"      pixel size changed (certainly cropped): {resized}")
    print(f"      same size, different bytes (re-saved / edited, not cropped): {count('modified') - resized}")
    print(f"  missing current file: {count('missing_current')}   missing original: {count('missing_source')}")
    if info_sampled_mismatch:
        print(f"NOTE: {info_sampled_mismatch} files in sampled_300 differ from source_images (source_images is used as the truth).")

    if count("missing_source"):
        sys.exit("STOP: some originals are missing from source_images; nothing was changed.")

    if not apply:
        print("\nDRY RUN: nothing was changed. Run again with --apply to restore the originals.")
        return

    n_labeled = new_image_comparisons()
    if n_labeled and not force:
        sys.exit(f"STOP: {n_labeled} logged comparisons already involve new images. Restoring now would change images "
                 "that were already judged. Nothing was changed.")

    needs_work = any(r[2] in ("modified", "missing_current") for r in report)
    if not needs_work:
        print("\nNothing to restore: every image is already identical to its original.")
        print(f"The existing ground-truth report ({REPORT.name}) was left untouched.")
        return

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    if REPORT.exists():
        shutil.move(REPORT, REPORT.with_name(f"restore_300_report.{int(time.time())}.bak.csv"))

    backed = restored = 0
    for new_name, src_name, status, *_ in report:
        if status not in ("modified", "missing_current"):
            continue
        cur = RENAMED_DIR / new_name
        if status == "modified":
            backup = BACKUP_DIR / new_name
            if backup.exists():
                print(f"  (backup of {new_name} already exists, kept the earlier one)")
            else:
                shutil.copy2(cur, backup)
                backed += 1
        tmp = cur.with_name(cur.name + ".tmp")
        shutil.copy2(SOURCE_DIR / src_name, tmp)
        os.replace(tmp, cur)
        restored += 1

    with open(REPORT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["new_name", "source_filename", "status", "size_before", "size_original", "size_changed", "bytes_changed"])
        w.writerows(report)

    wrong = [n for n, s in rows if sha256(RENAMED_DIR / n) != sha256(SOURCE_DIR / s)]
    print(f"\nBacked up {backed} cropped images to {BACKUP_DIR}")
    print(f"Restored {restored} images. Verification: {len(rows) - len(wrong)}/{len(rows)} now identical to their originals.")
    if wrong:
        print(f"PROBLEM: {wrong[:10]} do not match their originals.")
    print(f"Ground-truth report written to {REPORT}")
    print("Next: python validate_crop_detection.py")


if __name__ == "__main__":
    main()
