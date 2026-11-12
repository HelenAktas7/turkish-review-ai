from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import FeatureUnion, make_pipeline


TRAIN_PATH = Path("data/processed/splits/train.csv")
VALIDATION_PATH = Path("data/processed/splits/validation.csv")


def main():
    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)

    model = make_pipeline(
        FeatureUnion(
            [
                (
                    "words",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=2,
                        max_features=50_000,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "characters",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=2,
                        max_features=50_000,
                        sublinear_tf=True,
                    ),
                ),
            ]
        ),
        LogisticRegression(
            class_weight="balanced",
            max_iter=500,
        ),
    )

    print("Kelime ve karakter özellikleriyle model eğitiliyor...")
    model.fit(train_df["sentence"], train_df["sentiment"])

    # Her doğrulama yorumu için olumsuzluk puanını al
    negative_column = list(model.classes_).index(0)
    negative_scores = model.predict_proba(
        validation_df["sentence"]
    )[:, negative_column]

    y_true = validation_df["sentiment"]
    thresholds = [value / 100 for value in range(50, 91, 5)]

    print("\nDoğrulama sonuçları:")
    print(
        "Eşik | Olumsuz precision | Olumsuz recall | "
        "Olumsuz F1 | Macro F1 | Yanlış alarm | Kaçan olumsuz"
    )

    for threshold in thresholds:
        predictions = np.where(negative_scores >= threshold, 0, 1)
        matrix = confusion_matrix(y_true, predictions, labels=[0, 1])

        negative_precision = precision_score(
            y_true, predictions, pos_label=0, zero_division=0
        )
        negative_recall = recall_score(
            y_true, predictions, pos_label=0, zero_division=0
        )
        negative_f1 = f1_score(
            y_true, predictions, pos_label=0, zero_division=0
        )
        macro_f1 = f1_score(
            y_true, predictions, labels=[0, 1], average="macro"
        )

        # Gerçek olumlu olup olumsuz tahmin edilenler
        false_alarm_count = matrix[1, 0]

        # Gerçek olumsuz olup olumlu tahmin edilenler
        missed_negative_count = matrix[0, 1]

        print(
            f"{threshold:.2f} | "
            f"{negative_precision:.3f} | "
            f"{negative_recall:.3f} | "
            f"{negative_f1:.3f} | "
            f"{macro_f1:.3f} | "
            f"{false_alarm_count} | "
            f"{missed_negative_count}"
        )


if __name__ == "__main__":
    main()