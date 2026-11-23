import json
from pathlib import Path
import gradio as gr
from PIL import Image

DATASET_DIR = Path("C:/the-oracle-of-my-vision/pipeline/sampled_renamed")
SPLIT_PATH = Path("C:/the-oracle-of-my-vision/pipeline/results/train_test_split.json")

with open(SPLIT_PATH, "r") as f:
    split_data = json.load(f)

test_filenames = split_data.get("test_images", [])
image_paths = [DATASET_DIR / fname for fname in test_filenames]

def get_image_data(idx):
    if not image_paths:
        return None, "No test images found in JSON.", idx
    if idx >= len(image_paths):
        idx = len(image_paths) - 1
    elif idx < 0:
        idx = 0

    path = image_paths[idx]
    img = Image.open(path) if path.exists() else None
    status = f"### Test Image {idx + 1} of {len(image_paths)}\n**Filename:** `{path.name}`"
    return img, status, idx

def next_image(idx):
    return get_image_data(idx + 1)

def prev_image(idx):
    return get_image_data(idx - 1)

with gr.Blocks(title="Test Set Viewer") as demo:
    current_idx = gr.State(0)

    status_md = gr.Markdown("Loading...")
    img_view = gr.Image(type="pil", label="Held-Out Test Photo", interactive=False)

    with gr.Row():
        prev_button = gr.Button("Previous")
        next_button = gr.Button("Next / OK")

    demo.load(fn=lambda: get_image_data(0), outputs=[img_view, status_md, current_idx])

    next_button.click(fn=next_image, inputs=[current_idx], outputs=[img_view, status_md, current_idx])
    prev_button.click(fn=prev_image, inputs=[current_idx], outputs=[img_view, status_md, current_idx])

if __name__ == "__main__":
    demo.launch()
