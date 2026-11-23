import csv
import re
import shutil
from pathlib import Path

ROOT = Path("C:/the-oracle-of-my-vision")
P500 = ROOT / "pipeline_500"
SAMPLED_DIR = P500 / "sampled"
RENAMED_DIR = P500 / "sampled_renamed"
MAP_CSV = P500 / "rename_map.csv"

PREFIX = "ref"
EXPECTED_FIRST_NEW = 200
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def next_index():
    pattern = re.compile(rf"^{PREFIX}_(\d+)$")
    numbers = []
    for p in RENAMED_DIR.iterdir():
        if p.is_file():
            m = pattern.match(p.stem)
            if m:
                numbers.append(int(m.group(1)))
    return max(numbers) + 1 if numbers else 0


def load_done():
    if not MAP_CSV.exists():
        return set()
    with open(MAP_CSV, "r", newline="", encoding="utf-8") as f:
        return {row[1] for row in csv.reader(f) if row and row[0] != "new_name"}


def main():
    RENAMED_DIR.mkdir(parents=True, exist_ok=True)

    images = sorted(
        p for p in SAMPLED_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    )
    if not images:
        print(f"No images found in {SAMPLED_DIR}.")
        return

    done = load_done()
    todo = [p for p in images if p.name not in done]
    print(f"{len(images)} images in sampled, {len(done)} already renamed, {len(todo)} to do.")

    if not todo:
        print("Nothing to do - every image in sampled is already in sampled_renamed.")
        return

    index = next_index()
    first = index
    if not done and index != EXPECTED_FIRST_NEW:
        print(f"STOP: numbering would start at {PREFIX}_{index:03d}, expected {PREFIX}_{EXPECTED_FIRST_NEW:03d}.")
        print("Is your pilot's ref_000 ... ref_199 copied into sampled_renamed? Nothing was written.")
        return
    write_header = not MAP_CSV.exists()

    with open(MAP_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["new_name", "source_filename"])

        for p in todo:
            new_name = f"{PREFIX}_{index:03d}{p.suffix.lower()}"
            dest = RENAMED_DIR / new_name
            if dest.exists():
                raise RuntimeError(f"{dest} already exists - stopping so nothing gets overwritten.")
            shutil.copy2(p, dest)
            writer.writerow([new_name, p.name])
            f.flush()
            index += 1

    total = sum(1 for p in RENAMED_DIR.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS)
    print(f"Renamed {len(todo)} images: {PREFIX}_{first:03d} ... {PREFIX}_{index - 1:03d}")
    print(f"sampled_renamed now holds {total} images (expected 500).")


if __name__ == "__main__":
    main()
