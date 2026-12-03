"""Misc check (3 Dec 2026): centre-crop vs letterbox.
The main run lets CLIP's standard preprocessing resize each photo's short side to 224 px and cut the centre
square, so wide or tall photos lose their edges. Here each photo is instead padded to a square with a neutral
grey border (letterbox), so CLIP sees the whole frame. Everything else is the main evaluation, unchanged."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import quick_eval as qe
import run_tests as rt

CACHE = qe.P500 / "results" / "embeddings_clip_b32_letterbox.npz"


def letterbox_embeddings(names):
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True); d = dict(zip(z["names"].tolist(), z["emb"]))
        if all(n in d for n in names):
            return np.stack([d[n] for n in names]).astype(np.float32)
    import torch
    from PIL import Image, ImageOps
    from transformers import CLIPModel, CLIPProcessor
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = CLIPModel.from_pretrained(qe.CLIP_NAME).to(dev).eval(); proc = CLIPProcessor.from_pretrained(qe.CLIP_NAME)
    fill = tuple(int(255 * m) for m in proc.image_processor.image_mean)
    out = {}
    with torch.no_grad():
        for i in range(0, len(names), 32):
            batch = names[i:i + 32]; ims = []
            for n in batch:
                im = ImageOps.exif_transpose(Image.open(qe.image_file(n))).convert("RGB")
                s = max(im.size); sq = Image.new("RGB", (s, s), fill)
                sq.paste(im, ((s - im.width) // 2, (s - im.height) // 2)); ims.append(sq)
            inp = proc(images=ims, return_tensors="pt").to(dev)
            f = model.visual_projection(model.vision_model(pixel_values=inp["pixel_values"]).pooler_output)
            f = f / f.norm(dim=-1, keepdim=True)
            for n, v in zip(batch, f.cpu().numpy()): out[n] = v
    np.savez(CACHE, names=np.array(list(out), dtype=object), emb=np.stack(list(out.values())))
    return np.stack([out[n] for n in names]).astype(np.float32)


def main():
    rows, _ = qe.load_comparisons(full=True)
    names, y = qe.bradley_terry(rows); y = np.asarray(y)
    R = {}
    for lab, X in (("centre_crop_main", qe.embeddings(names)), ("letterbox", letterbox_embeddings(names))):
        res = rt.evaluate(names, X, rows, y, boots=1000)[0]
        R[lab] = res
        print(lab, json.dumps({k: res[k] for k in ("rho", "rho_ci", "pair_accuracy", "test_pairs") if k in res}))
    (rt.OUT / "misc_letterbox.json").write_text(json.dumps(R, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
