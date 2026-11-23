import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

EMBEDDINGS_PATH = Path("C:/the-oracle-of-my-vision/pipeline/results/test200/embeddings.npz")
SCORES_PATH = Path("C:/the-oracle-of-my-vision/pipeline/results/core data/scores.json")
MODEL_OUTPUT_PATH = Path("C:/the-oracle-of-my-vision/pipeline/results/test200/taste_model.pkl")
SPLIT_OUTPUT_PATH = Path("C:/the-oracle-of-my-vision/pipeline/results/test200/train_test_split.json")

TEST_SIZE = 35
RANDOM_SEED = 42


def load_data():
    data = np.load(EMBEDDINGS_PATH, allow_pickle=True)
    filenames = data["filenames"]
    embeddings = data["embeddings"]

    with open(SCORES_PATH, "r") as f:
        scores_dict = json.load(f)

    scores = np.array([scores_dict[fname] for fname in filenames])

    return filenames, embeddings, scores


def main():
    filenames, embeddings, scores = load_data()
    print(f"Loaded {len(filenames)} images with embeddings and scores.")

    indices = np.arange(len(filenames))
    train_idx, test_idx = train_test_split(
        indices, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )

    X_train, y_train = embeddings[train_idx], scores[train_idx]
    X_test, y_test = embeddings[test_idx], scores[test_idx]

    print(f"Train set: {len(train_idx)} images | Test set: {len(test_idx)} images")

    split_record = {
        "train_images": filenames[train_idx].tolist(),
        "test_images": filenames[test_idx].tolist(),
    }
    with open(SPLIT_OUTPUT_PATH, "w") as f:
        json.dump(split_record, f, indent=2)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0, 1000.0], cv=5))
    ])

    model.fit(X_train, y_train)

    best_alpha = model.named_steps["regressor"].alpha_
    print(f"Optimal alpha selected via cross-validation: {best_alpha}")

    train_score = model.score(X_train, y_train)
    print(f"Training R^2 (in-sample, NOT the honest result): {train_score:.3f}")

    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_OUTPUT_PATH, "wb") as f:
        joblib.dump(model, f)

    print(f"Model saved to {MODEL_OUTPUT_PATH}")
    print("Run step4_evaluate.py next to get the honest held-out result.")


if __name__ == "__main__":
    main()
