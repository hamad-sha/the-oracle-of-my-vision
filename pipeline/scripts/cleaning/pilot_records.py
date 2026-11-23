import csv
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(os.environ.get("ORACLE_ROOT", "C:/the-oracle-of-my-vision"))
PILOT = ROOT / "pipeline"
SOURCE_DIR = PILOT / "source_images"
RENAMED_DIR = PILOT / "sampled_renamed"
EXTRACTED = PILOT / "extracted_log.csv"
MAP_CSV = PILOT / "rename_map.csv"
REMOVED_CSV = PILOT / "removed_images.csv"
CROP_CSV = PILOT / "crop_log.csv"
COMPOSITE_CSV = PILOT / "composite_flags.csv"
STATUS_CSV = PILOT / "review_status.csv"
STATUS_HEADER = ["timestamp", "ref_name", "source_filename", "status", "tags", "note", "composite", "composite_note"]

MAP_HEADER = ["new_name", "source_filename", "match", "hash_distance"]
REMOVED_HEADER = ["timestamp", "ref_slot", "removed_source", "replacement_source", "old_file", "new_file", "status",
                  "reason_tags", "reason_note"]
CROP_HEADER = ["ref_name", "source_filename", "kind", "left_pct", "right_pct", "top_pct", "bottom_pct",
               "original_size", "current_size", "fit_error", "tags", "note", "reviewed_at"]
NAME_FIXES = {"1973.jpg": "19739.jpg"}
PILOT_SIZE = 200
FIT_OK = 12.0
CROP_TAGS = ["Border", "Watermark", "Border + watermark", "Other"]


def read_rows(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_rows(path, header, rows):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dhash(path):
    with Image.open(path) as im:
        g = np.asarray(im.convert("L").resize((9, 8)), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()


def grey(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.float32)


def build_map():
    drawn = [l.strip().split(",")[0] for l in open(EXTRACTED, encoding="utf-8-sig") if l.strip()]
    drawn = [NAME_FIXES.get(s, s) for s in drawn]
    found = [s for s in drawn if (SOURCE_DIR / s).exists()]
    refs = sorted(p.name for p in RENAMED_DIR.glob("ref_*.jpg") if p.stem[4:].isdigit())
    src_sha = {sha256(SOURCE_DIR / s): s for s in found}
    src_hash = {s: dhash(SOURCE_DIR / s) for s in found}
    used, rows = set(), []
    for ref in refs:
        s = src_sha.get(sha256(RENAMED_DIR / ref))
        if s:
            rows.append({"new_name": ref, "source_filename": s, "match": "exact", "hash_distance": 0})
            used.add(s)
    done = {r["new_name"] for r in rows}
    pairs = []
    for ref in refs:
        if ref in done:
            continue
        h, cur = dhash(RENAMED_DIR / ref), grey(RENAMED_DIR / ref)
        near = sorted((int(np.count_nonzero(h != src_hash[s])), s) for s in found if s not in used)[:5]
        for d, s in near:
            pairs.append((fit(grey(SOURCE_DIR / s), cur), d, ref, s))
    for err, d, ref, s in sorted(pairs):
        if ref in done or s in used:
            continue
        sure = err <= FIT_OK
        rows.append({"new_name": ref, "source_filename": s, "match": "near" if sure else "CHECK", "hash_distance": d})
        done.add(ref)
        used.add(s)
    for ref in refs:
        if ref in done:
            continue
        h = dhash(RENAMED_DIR / ref)
        left = sorted((int(np.count_nonzero(h != src_hash[s])), s) for s in found if s not in used)
        if left:
            d, s = left[0]
            sure = fit(grey(SOURCE_DIR / s), grey(RENAMED_DIR / ref)) <= FIT_OK
            rows.append({"new_name": ref, "source_filename": s, "match": "near" if sure else "CHECK", "hash_distance": d})
            done.add(ref)
            used.add(s)
    rows.sort(key=lambda r: r["new_name"])
    write_rows(MAP_CSV, MAP_HEADER, rows)

    removed = build_removed(drawn, rows)
    counts = {k: sum(r["match"] == k for r in rows) for k in ("exact", "near", "CHECK")}
    print(f"rename_map.csv: {len(rows)} images {counts}")
    print(f"removed_images.csv: {len(removed)} replacements: "
          + ", ".join(f"{r['ref_slot']} {r['removed_source']}->{r['replacement_source']}" for r in removed))
    return rows


def build_removed(drawn, map_rows):
    first = sorted(drawn[:PILOT_SIZE], key=str.lower)
    extra = drawn[PILOT_SIZE:]
    now = {r["new_name"]: r["source_filename"] for r in map_rows}
    used = set(now.values())
    old = {}
    for r in read_rows(REMOVED_CSV):
        key = r.get("removed_source") or r.get("source_filename")
        old[key] = (r.get("reason_tags") or r.get("reason", ""), r.get("reason_note") or r.get("note", ""))
    chains = {}
    for k, orig in enumerate(first):
        slot = f"ref_{k:03d}.jpg"
        if now.get(slot, orig) != orig:
            chains[slot] = [orig, now[slot]]
    pending = []
    for s in extra:
        if s in used:
            for slot, ch in chains.items():
                if ch[-1] == s:
                    ch[-1:-1] = pending
            pending = []
        else:
            pending.append(s)
    out = []
    for slot in sorted(chains):
        ch = chains[slot]
        for a, b in zip(ch, ch[1:]):
            tags, note = old.get(a, ("", ""))
            out.append({"timestamp": "reconstructed", "ref_slot": slot, "removed_source": a, "replacement_source": b,
                        "old_file": "", "new_file": "", "status": "active" if b == ch[-1] else "superseded",
                        "reason_tags": tags, "reason_note": note})
    write_rows(REMOVED_CSV, REMOVED_HEADER, out)
    return out


def best_offset(big, small, xs, ys):
    h, w = small.shape
    best = (float("inf"), 0, 0)
    for y in ys:
        for x in xs:
            d = float(np.mean(np.abs(big[y:y + h, x:x + w] - small)))
            if d < best[0]:
                best = (d, x, y)
    return best


def locate(orig, cur):
    H, W = orig.shape
    h, w = cur.shape
    f = 4 if min(h, w) >= 64 else 1
    so = np.asarray(Image.fromarray(orig).resize((max(1, W // f), max(1, H // f))), dtype=np.float32)
    sc = np.asarray(Image.fromarray(cur).resize((max(1, w // f), max(1, h // f))), dtype=np.float32)
    _, cx, cy = best_offset(so, sc, range(so.shape[1] - sc.shape[1] + 1), range(so.shape[0] - sc.shape[0] + 1))
    xs = range(max(0, cx * f - f), min(W - w, cx * f + f) + 1)
    ys = range(max(0, cy * f - f), min(H - h, cy * f + f) + 1)
    return best_offset(orig, cur, xs, ys)


def fit(orig, cur):
    (H, W), (h, w) = orig.shape, cur.shape
    if (h, w) == (H, W):
        return float(np.mean(np.abs(orig - cur)))
    if h > H or w > W:
        return float("inf")
    return locate(orig, cur)[0]


def build_crop_log(map_rows):
    old = {r["ref_name"]: r for r in read_rows(CROP_CSV)}
    out = []
    for m in map_rows:
        if m["match"] == "exact":
            continue
        ref, src = m["new_name"], m["source_filename"]
        orig, cur = grey(SOURCE_DIR / src), grey(RENAMED_DIR / ref)
        (H, W), (h, w) = orig.shape, cur.shape
        row = {"ref_name": ref, "source_filename": src, "original_size": f"{W}x{H}", "current_size": f"{w}x{h}"}
        if (h, w) == (H, W):
            row.update(kind="same_size", fit_error=round(float(np.mean(np.abs(orig - cur))), 2))
        elif h > H or w > W:
            row.update(kind="not_a_crop", fit_error="")
        else:
            d, x, y = locate(orig, cur)
            row.update(kind="crop" if d <= FIT_OK else "not_a_crop", fit_error=round(d, 2))
            if row["kind"] == "crop":
                row.update(left_pct=round(100 * x / W, 1), right_pct=round(100 * (W - w - x) / W, 1),
                           top_pct=round(100 * y / H, 1), bottom_pct=round(100 * (H - h - y) / H, 1))
        o = old.get(ref, {})
        row.update(tags=o.get("tags", ""), note=o.get("note", ""), reviewed_at=o.get("reviewed_at", ""))
        out.append(row)
    write_rows(CROP_CSV, CROP_HEADER, out)
    kinds = {k: sum(r["kind"] == k for r in out) for k in ("crop", "same_size", "not_a_crop")}
    print(f"crop_log.csv: {len(out)} modified images {kinds}")


def build_review_status():
    crops = {r["ref_name"]: r for r in read_rows(CROP_CSV)}
    comps = {r["ref_name"]: r for r in read_rows(COMPOSITE_CSV)}
    out = []
    swaps = {}
    for r in read_rows(REMOVED_CSV):
        swaps.setdefault(r["ref_slot"], []).append(r)
    for m in read_rows(MAP_CSV):
        ref = m["new_name"]
        for r in swaps.get(ref, []):
            out.append({"timestamp": "reconstructed", "ref_name": ref, "source_filename": r["replacement_source"],
                        "status": "replaced", "tags": r["reason_tags"],
                        "note": r["reason_note"],
                        "composite": "", "composite_note": ""})
        c = crops.get(ref, {})
        cropped = c.get("kind") == "crop"
        comp = comps.get(ref) or comps.get(ref.replace(".jpg", "r.jpg"), {})
        out.append({"timestamp": c.get("reviewed_at") or "reconstructed", "ref_name": ref,
                    "source_filename": m["source_filename"], "status": "cropped" if cropped else "ok",
                    "tags": c.get("tags", "") if cropped else "", "note": c.get("note", ""),
                    "composite": comp.get("flag", ""), "composite_note": comp.get("note", "")})
    write_rows(STATUS_CSV, STATUS_HEADER, out)
    return out


def side_by_side(row):
    with Image.open(SOURCE_DIR / row["source_filename"]) as o, Image.open(RENAMED_DIR / row["ref_name"]) as c:
        o, c = o.convert("RGB"), c.convert("RGB")
    if row.get("left_pct", "") != "":
        W, H = o.size
        x0, y0 = W * float(row["left_pct"]) / 100, H * float(row["top_pct"]) / 100
        x1, y1 = W * (1 - float(row["right_pct"]) / 100), H * (1 - float(row["bottom_pct"]) / 100)
        ImageDraw.Draw(o).rectangle([x0, y0, x1 - 1, y1 - 1], outline=(255, 60, 60), width=max(2, W // 200))
    gap, height = 24, 520
    o = o.resize((max(1, o.width * height // o.height), height))
    c = c.resize((max(1, c.width * height // c.height), height))
    canvas = Image.new("RGB", (o.width + gap + c.width, height), (30, 30, 30))
    canvas.paste(o, (0, 0))
    canvas.paste(c, (o.width + gap, 0))
    return canvas


def run_ui():
    import gradio as gr

    def crops():
        return [r for r in read_rows(CROP_CSV) if r["kind"] == "crop"]

    def info(i):
        rows = crops()
        r = rows[i]
        done = sum(1 for x in rows if x["tags"])
        trims = ("not worked out" if r.get("left_pct", "") == "" else
                 f"left {r['left_pct']}%, right {r['right_pct']}%, top {r['top_pct']}%, bottom {r['bottom_pct']}%")
        text = (f"**{r['ref_name']}** ({i + 1} of {len(rows)}) | from {r['source_filename']} | {r['kind']} | "
                f"{r['original_size']} -> {r['current_size']}  \nTrimmed: {trims}  \n"
                f"Left: original, red box = what was kept. Right: the image as it is now.  \n"
                f"Reasons given: {done} of {len(rows)}")
        return side_by_side(r), text, r["tags"] or None, r["note"]

    def save(i, tag, note):
        shown = crops()
        if tag:
            ref = shown[i]["ref_name"]
            rows = read_rows(CROP_CSV)
            for r in rows:
                if r["ref_name"] == ref:
                    r.update(tags=tag, note=note or "", reviewed_at=time.strftime("%Y-%m-%d %H:%M:%S"))
            write_rows(CROP_CSV, CROP_HEADER, rows)
            build_review_status()
        return min(i + 1, len(shown) - 1)

    def removed_view():
        rows = read_rows(REMOVED_CSV)
        imgs = []
        for r in rows:
            if (SOURCE_DIR / r["removed_source"]).exists():
                with Image.open(SOURCE_DIR / r["removed_source"]) as im:
                    imgs.append((im.convert("RGB"), f"{r['ref_slot']}: {r['removed_source']}"))
        missing = [r["removed_source"] for r in rows if not (SOURCE_DIR / r["removed_source"]).exists()]
        return rows, imgs, ("Not in source_images (no file to show): " + ", ".join(missing)) if missing else ""

    def save_removed(name, reason, note):
        rows = read_rows(REMOVED_CSV)
        for r in rows:
            if r["removed_source"] == name:
                r.update(reason_tags=reason or "", reason_note=note or "")
        write_rows(REMOVED_CSV, REMOVED_HEADER, rows)
        build_review_status()
        return f"Saved {name}."

    start = next((k for k, r in enumerate(crops()) if not r["tags"]), 0)
    with gr.Blocks(title="Pilot records") as demo:
        gr.Markdown("## Pilot 200: why each image was cropped or removed")
        with gr.Tab("Crops"):
            img = gr.Image(type="pil", interactive=False, height=540, show_label=False)
            text = gr.Markdown()
            tag = gr.Radio(CROP_TAGS, label="What did this crop remove?")
            note = gr.Textbox(label="Comment (optional)")
            with gr.Row():
                b_prev = gr.Button("< Previous")
                b_next = gr.Button("Save and next >", variant="primary")
            with gr.Row():
                jump = gr.Number(label="Go to image number (1 to %d)" % len(crops()), value=start + 1, precision=0)
                b_go = gr.Button("Go")
            state = gr.State(start)
            outs = [img, text, tag, note]
            demo.load(info, state, outs)
            b_next.click(save, [state, tag, note], state).then(info, state, outs)
            b_prev.click(lambda i: max(0, i - 1), state, state).then(info, state, outs)
            b_go.click(lambda n: max(0, min(len(crops()) - 1, int(n or 1) - 1)), jump, state).then(info, state, outs)
        with gr.Tab("Removed images"):
            rows, imgs, missing = removed_view()
            gr.Gallery(value=imgs, columns=4, height=360, label="Drawn for the pilot but not used",
                       interactive=False, visible=bool(imgs))
            gr.Markdown(missing)
            name = gr.Dropdown([r["removed_source"] for r in rows], label="Image")
            reason = gr.Radio(["Watermark", "Border", "Other"], label="Why was it removed?")
            rnote = gr.Textbox(label="Comment (optional)")
            b_save = gr.Button("Save", variant="primary")
            rmsg = gr.Markdown()
            b_save.click(save_removed, [name, reason, rnote], rmsg)
    demo.launch()


if __name__ == "__main__":
    if "--status-only" in sys.argv:
        build_review_status()
        print(f"Saved {STATUS_CSV}")
        sys.exit()
    build_crop_log(build_map())
    build_review_status()
    if "--no-ui" not in sys.argv:
        run_ui()
