from pathlib import Path
import joblib
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
import gradio as gr

MODEL_NAME = "openai/clip-vit-base-patch32"
MODEL_PATH = Path("C:/the-oracle-of-my-vision/pipeline/results/taste_model.pkl")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

processor = CLIPProcessor.from_pretrained(MODEL_NAME)
model = CLIPModel.from_pretrained(MODEL_NAME).to(device)
model.eval()

taste_model = joblib.load(MODEL_PATH)


def predict_score(image):
    if image is None:
        return "Please provide an image."

    if isinstance(image, str):
        image = Image.open(image).convert("RGB")
    elif isinstance(image, np.ndarray):
        image = Image.fromarray(image).convert("RGB")

    inputs = processor(images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.get_image_features(**inputs)
        image_features = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs

    image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
    embedding = image_features.cpu().numpy()

    predicted_score = taste_model.predict(embedding)[0]
    return float(predicted_score)


demo = gr.Interface(
    fn=predict_score,
    inputs=gr.Image(type="pil"),
    outputs=gr.Number(label="Predicted Aesthetic Score"),
    title="The Oracle of My Vision",
    description="Upload an image to predict its alignment with your personal aesthetic preference model."
)

if __name__ == "__main__":
    demo.launch()
