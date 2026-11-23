import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error


RESULTS_DIR = Path(
    "C:/the-oracle-of-my-vision/pipeline/results"
)
CORE_DIR = RESULTS_DIR / "core data"

RUN_DIR = RESULTS_DIR / "test200"

EMBEDDINGS_PATH = RUN_DIR / "embeddings.npz"
MODEL_PATH = RUN_DIR / "taste_model.pkl"
SPLIT_PATH = RUN_DIR / "train_test_split.json"

SCORES_PATH = CORE_DIR / "scores.json"

PREDICTIONS_PATH = RUN_DIR / "predictions.csv"
EVALUATION_PATH = RUN_DIR / "evaluation.json"
EXPERIMENTS_PATH = RUN_DIR / "experiments.json"


def main():

    RUN_DIR.mkdir(parents=True, exist_ok=True)


    data = np.load(EMBEDDINGS_PATH, allow_pickle=True)

    all_filenames = list(data["filenames"])
    all_embeddings = data["embeddings"]


    with open(SCORES_PATH, "r", encoding="utf-8") as f:
        scores_dict = json.load(f)


    with open(SPLIT_PATH, "r", encoding="utf-8") as f:
        split = json.load(f)

    test_images = split["test_images"]


    model = joblib.load(MODEL_PATH)


    test_indices = [
        all_filenames.index(name)
        for name in test_images
    ]

    X_test = all_embeddings[test_indices]

    y_test_real = np.array([
        scores_dict[name]
        for name in test_images
    ])


    y_test_pred = model.predict(X_test)


    mae = mean_absolute_error(
        y_test_real,
        y_test_pred
    )

    correlation, p_value = spearmanr(
        y_test_real,
        y_test_pred
    )


    print("=" * 60)
    print("THE ORACLE OF MY VISION - HONEST TEST (test200)")
    print("=" * 60)

    print(f"\nHeld-out test set size: {len(test_images)} images")

    print("\nEvaluation metrics:")
    print(
        f"  Mean Absolute Error:      {mae:.4f}"
    )
    print(
        f"  Spearman rank correlation: {correlation:.3f}"
    )
    print(
        f"  Spearman p-value:          {p_value:.4f}"
    )

    print("\nPer-image comparison:")
    print("-" * 60)

    for name, real, pred in zip(
        test_images,
        y_test_real,
        y_test_pred
    ):

        difference = abs(real - pred)

        print(
            f"  {name}: "
            f"real={real:.3f}  "
            f"predicted={pred:.3f}  "
            f"diff={difference:.3f}"
        )


    with open(
        PREDICTIONS_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "image",
            "real_score",
            "predicted_score",
            "absolute_error"
        ])

        for name, real, pred in zip(
            test_images,
            y_test_real,
            y_test_pred
        ):

            writer.writerow([
                name,
                float(real),
                float(pred),
                float(abs(real - pred))
            ])


    evaluation = {

        "experiment_type": "held_out_test",

        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "test_set": {
            "number_of_images": len(test_images),
            "images": test_images
        },

        "metrics": {
            "mean_absolute_error": float(mae),
            "spearman_rank_correlation": float(correlation),
            "spearman_p_value": float(p_value)
        },

        "per_image": [
            {
                "image": name,
                "real_score": float(real),
                "predicted_score": float(pred),
                "absolute_error": float(abs(real - pred))
            }

            for name, real, pred in zip(
                test_images,
                y_test_real,
                y_test_pred
            )
        ]
    }

    with open(
        EVALUATION_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            evaluation,
            f,
            indent=4
        )


    if EXPERIMENTS_PATH.exists():

        with open(
            EXPERIMENTS_PATH,
            "r",
            encoding="utf-8"
        ) as f:

            experiments = json.load(f)

    else:

        experiments = []

    experiment_number = len(experiments) + 1

    experiment = {

        "experiment_id": f"exp_{experiment_number:03d}",

        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "test_set_size": len(test_images),

        "number_of_images": len(all_filenames),

        "evaluation": {
            "mae": float(mae),
            "spearman_rho": float(correlation),
            "spearman_p_value": float(p_value)
        },

        "files_used": {
            "embeddings": str(EMBEDDINGS_PATH),
            "scores": str(SCORES_PATH),
            "model": str(MODEL_PATH),
            "split": str(SPLIT_PATH)
        }
    }

    experiments.append(experiment)

    with open(
        EXPERIMENTS_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            experiments,
            f,
            indent=4
        )


    print("\n" + "=" * 60)
    print("RESEARCH RECORDS SAVED")
    print("=" * 60)

    print(f"  Predictions: {PREDICTIONS_PATH}")
    print(f"  Evaluation:  {EVALUATION_PATH}")
    print(f"  Experiments: {EXPERIMENTS_PATH}")


if __name__ == "__main__":
    main()
