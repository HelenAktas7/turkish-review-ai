from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


TRAIN_PATH = Path("data/processed/splits/train.csv")
MODEL_PATH = Path("models/sentiment_model.joblib")
THRESHOLD = 0.75


def main():
    train_df = pd.read_csv(TRAIN_PATH)

    model = make_pipeline(
        TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=50_000,
            sublinear_tf=True,
        ),
        LogisticRegression(
            class_weight="balanced",
            max_iter=500,
        ),
    )

    print(f"{len(train_df)} yorumla model eğitiliyor...")
    model.fit(train_df["sentence"], train_df["sentiment"])

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model": model,
        "threshold": THRESHOLD,
    }

    joblib.dump(artifact, MODEL_PATH)

    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"Model kaydedildi: {MODEL_PATH}")
    print(f"Dosya boyutu: {size_mb:.1f} MB")
    print(f"Kullanılacak eşik: {THRESHOLD}")


if __name__ == "__main__":
    main()