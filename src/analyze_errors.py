from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


TRAIN_PATH = Path("data/processed/splits/train.csv")
VALIDATION_PATH = Path("data/processed/splits/validation.csv")


def label_name(label):
    return "olumsuz" if label == 0 else "olumlu"


def show_examples(title, examples):
    print(f"\n{title}: toplam {len(examples)} yorum")

    sample_size = min(5, len(examples))
    sample = examples.sample(n=sample_size, random_state=42)

    for _, row in sample.iterrows():
        print(f"\nGerçek etiket: {label_name(row['sentiment'])}")
        print(f"Modelin tahmini: {label_name(row['prediction'])}")
        print(f"Yorum: {row['sentence'][:400]}")


def main():
    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)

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

    print("Model yeniden eğitiliyor...")
    model.fit(train_df["sentence"], train_df["sentiment"])

    results = validation_df.copy()
    negative_column = list(model.classes_).index(0)
    negative_scores = model.predict_proba(validation_df["sentence"])[:, negative_column]
    results["prediction"] = np.where(negative_scores >= 0.75, 0, 1)

    missed_negative = results[
        (results["sentiment"] == 0) & (results["prediction"] == 1)
    ]

    wrong_negative = results[
        (results["sentiment"] == 1) & (results["prediction"] == 0)
    ]

    show_examples("Modelin olumlu dediği, gerçekte olumsuz yorumlar", missed_negative)
    show_examples("Modelin olumsuz dediği, gerçekte olumlu yorumlar", wrong_negative)


if __name__ == "__main__":
    main()