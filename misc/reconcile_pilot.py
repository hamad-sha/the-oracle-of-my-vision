"""
Rebuild the pilot's record of what happened to every sampled image.

Problem: extracted_log.csv lists every source image drawn for the pilot
(206 lines), but nothing recorded which ref_XXX each one became, or which
ones were removed (tough watermarks / borders).

How this works:
  1. EXACT match: files that were copied byte-for-byte have the same SHA-256
     hash as their original in source_images -> certain match.
  2. NEAR match: images you cropped in place have different bytes, so they are
     matched by visual similarity (a 64-bit "difference hash"). Each match
     shows its distance; anything above NEAR_THRESHOLD is marked CHECK so you
     can verify it by eye.
  3. Whatever is left over in the CSV with no ref_XXX partner = REMOVED.
     Those originals are copied into pipeline/removed_images/ for safekeeping.

Outputs (in pipeline/results/):
  pilot_rename_map.csv   new_name, source_filename, match
  removed_images.csv     source_filename, reason (fill the reason in by hand)

Run this against the ORIGINAL pilot CSV (pipeline/extracted_log.csv), not the
pipeline_500 copy, which gains 300 more rows once sample_300.py has run.
Read-only on your images: it never edits or moves anything in source_images
or sampled_renamed.
"""

import csv
import hashlib
import shutil
from pathlib import Path

from PIL import Image

ROOT = Path("C:/the-oracle-of-my-vision")
SOURCE_DIR = ROOT / "pipeline" / "source_images"
EXTRACTED_CSV = ROOT / "pipeline" / "extracted_log.csv"
RENAMED_DIR = ROOT / "pipeline" / "sampled_renamed"
OUT_MAP = ROOT / "pipeline" / "results" / "pilot_rename_map.csv"
OUT_REMOVED = ROOT / "pipeline" / "results" / "removed_images.csv"
REMOVED_DIR = ROOT / "pipeline" / "removed_images"

NEAR_THRESHOLD = 16  # max differing bits (of 64) to call a near match confident
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(path):
    """64-bit difference hash: survives re-saving and moderate cropping."""
    img = Image.open(path).convert("L").resize((9, 8), Image.LANCZOS)
    px = list(img.tobytes())  # one byte per pixel in "L" mode
    bits = 0
    for row in range(8):
        for col in range(8):
            bits = (bits << 1) | (px[row * 9 + col] < px[row * 9 + col + 1])
    return bits


def hamming(a, b):
    return bin(a ^ b).count("1")


def read_extracted():
    names, seen = [], set()
    with open(EXTRACTED_CSV, "r", newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if row and row[0] != "source_filename" and row[0] not in seen:
                seen.add(row[0])
                names.append(row[0])
    return names


def main():
    names = read_extracted()
    print(f"Source images listed in the CSV: {len(names)}")

    missing = [n for n in names if not (SOURCE_DIR / n).exists()]
    if missing:
        print(f"WARNING: {len(missing)} listed images are not in {SOURCE_DIR}: {missing[:10]}")
    names = [n for n in names if n not in set(missing)]

    renamed = sorted(p for p in RENAMED_DIR.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS)
    print(f"Images in sampled_renamed: {len(renamed)}")

    # 1. exact matches by file hash
    renamed_by_hash = {}
    for p in renamed:
        renamed_by_hash.setdefault(sha256(p), p.name)

    mapping = {}  # new_name -> (source_filename, match description)
    unmatched_sources = []
    for n in names:
        h = sha256(SOURCE_DIR / n)
        new_name = renamed_by_hash.get(h)
        if new_name and new_name not in mapping:
            mapping[new_name] = (n, "exact")
        else:
            unmatched_sources.append(n)
    print(f"Exact matches: {len(mapping)}")

    # 2. near matches for what is left (cropped / re-saved images)
    unmatched_renamed = [p for p in renamed if p.name not in mapping]
    src_hash = {n: dhash(SOURCE_DIR / n) for n in unmatched_sources}
    ren_hash = {p.name: dhash(p) for p in unmatched_renamed}

    candidates = sorted(
        (hamming(src_hash[s], ren_hash[r]), s, r)
        for s in unmatched_sources for r in ren_hash
    )
    used_sources, used_renamed = set(), set()
    for dist, s, r in candidates:
        if s in used_sources or r in used_renamed:
            continue
        used_sources.add(s)
        used_renamed.add(r)
        label = f"near d={dist}" if dist <= NEAR_THRESHOLD else f"CHECK d={dist}"
        mapping[r] = (s, label)

    # 3. leftovers
    removed = [s for s in unmatched_sources if s not in used_sources]
    renamed_without_source = [r for r in ren_hash if r not in used_renamed]

    OUT_MAP.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_MAP, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["new_name", "source_filename", "match"])
        for new_name in sorted(mapping):
            w.writerow([new_name, *mapping[new_name]])

    REMOVED_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_REMOVED, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source_filename", "reason"])
        for s in removed:
            shutil.copy2(SOURCE_DIR / s, REMOVED_DIR / s)
            w.writerow([s, ""])

    near = [(r, v) for r, v in sorted(mapping.items()) if v[1].startswith("near")]
    check = [(r, v) for r, v in sorted(mapping.items()) if v[1].startswith("CHECK")]

    print("\n--- Summary ---")
    print(f"Mapped to a ref_XXX: {len(mapping)} (exact {len(mapping) - len(near) - len(check)}, near {len(near)}, CHECK {len(check)})")
    print(f"Removed (in CSV, no ref_XXX partner): {len(removed)}")
    for s in removed:
        print(f"  {s}   (copy saved in {REMOVED_DIR})")
    if near:
        print("\nNear matches (likely your cropped images):")
        for r, (s, label) in near:
            print(f"  {r} <- {s}   [{label}]")
    if check:
        print("\nCHECK these by eye (weak visual match):")
        for r, (s, label) in check:
            print(f"  {r} <- {s}   [{label}]")
    if renamed_without_source:
        print(f"\nref images with no source in the CSV: {renamed_without_source}")
    print(f"\nWrote {OUT_MAP.name} and {OUT_REMOVED.name} to {OUT_MAP.parent}")
    print("Now open removed_images.csv and type the reason for each removal (watermark / border / etc.).")


if __name__ == "__main__":
    main()
