import csv
import random
import shutil
from pathlib import Path

ROOT = Path("C:/the-oracle-of-my-vision")
SOURCE_DIR = ROOT / "pipeline" / "source_images"
P500 = ROOT / "pipeline_500"
SAMPLED_DIR = P500 / "sampled"

EXCLUDE_CSVS = [
    ROOT / "pipeline" / "extracted_log.csv",
    P500 / "extracted_log.csv",
]
NEW_CSV = P500 / "extracted_log.csv"

SAMPLE_SIZE = 300
SEED = 500
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def read_names(csv_path):
    names = set()
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if row and row[0] != "source_filename":
                names.add(row[0])
    return names


def load_excluded():
    excluded = set()
    for path in EXCLUDE_CSVS + [NEW_CSV]:
        if path.exists():
            names = read_names(path)
            print(f"  {path}: {len(names)} names")
            excluded |= names
    return excluded


def append_new(names):
    write_header = not NEW_CSV.exists()
    with open(NEW_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["source_filename"])
        for name in names:
            writer.writerow([name])


def main():
    if SAMPLED_DIR.exists() and any(SAMPLED_DIR.iterdir()):
        print(f"{SAMPLED_DIR} already contains files - refusing to draw a second batch.")
        return

    print("Reading exclusion lists:")
    excluded = load_excluded()
    print(f"Total excluded source images: {len(excluded)}")

    available = sorted(
        p for p in SOURCE_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS and p.name not in excluded
    )
    print(f"Images available to draw from: {len(available)}")

    if len(available) < SAMPLE_SIZE:
        print(f"Not enough images left to draw {SAMPLE_SIZE}.")
        return

    chosen = random.Random(SEED).sample(available, SAMPLE_SIZE)

    SAMPLED_DIR.mkdir(parents=True, exist_ok=True)
    for p in chosen:
        shutil.copy2(p, SAMPLED_DIR / p.name)

    append_new([p.name for p in chosen])
    print(f"Copied {len(chosen)} new images into {SAMPLED_DIR} and recorded them in {NEW_CSV.name}.")


if __name__ == "__main__":
    main()
