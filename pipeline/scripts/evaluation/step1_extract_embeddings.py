import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

DATASET_DIR = Path("C:/the-oracle-of-my-vision/pipeline/sampled_renamed")
RESULTS_DIR = Path("C:/the-oracle-of-my-vision/pipeline/results")
CORE_DIR = RESULTS_DIR / "core data"
RUN_DIR = RESULTS_DIR / "test200"
SCORES_PATH = CORE_DIR / "scores.json"
EMBEDDINGS_OUTPUT_PATH = RUN_DIR / "embeddings.npz"

MODEL_NAME = "openai/clip-vit-base-patch32"


def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model = CLIPModel.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()
    return processor, model, device


def get_embedding(image_path, processor, model, device):
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.get_image_features(**inputs)
        image_features = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs

    image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
    embedding = image_features.squeeze().cpu().numpy()
    return embedding


def main():
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    with open(SCORES_PATH, "r", encoding="utf-8") as f:
        scores = json.load(f)

    processor, model, device = load_model()

    filenames = []
    embeddings = []

    for i, filename in enumerate(scores.keys()):
        image_path = DATASET_DIR / filename
        if not image_path.exists():
            print(f"WARNING: {filename} not found in {DATASET_DIR}, skipping.")
            continue

        embedding = get_embedding(image_path, processor, model, device)
        filenames.append(filename)
        embeddings.append(embedding)

        if (i + 1) % 20 == 0:
            print(f"Processed {i + 1}/{len(scores)} images...")

    embeddings_array = np.stack(embeddings)

    np.savez(
        EMBEDDINGS_OUTPUT_PATH,
        filenames=np.array(filenames),
        embeddings=embeddings_array,
    )
    print(f"\nSaved {len(filenames)} embeddings (shape {embeddings_array.shape}) to {EMBEDDINGS_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
