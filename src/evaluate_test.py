from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline


TRAIN_PATH = Path("data/processed/splits/train.csv")
TEST_PATH = Path("data/processed/splits/test.csv")


def main():
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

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

    print("Model eğitim verisiyle yeniden eğitiliyor...")
    model.fit(train_df["sentence"], train_df["sentiment"])

    print("Model daha önce kullanılmamış test verisinde değerlendiriliyor...")
    threshold = 0.75
    negative_column = list(model.classes_).index(0)
    negative_scores = model.predict_proba(test_df["sentence"])[:, negative_column]
    predictions = np.where(negative_scores >= threshold, 0, 1)

    print("\nTest sonuçları:")
    print(
        classification_report(
            test_df["sentiment"],
            predictions,
            labels=[0, 1],
            target_names=["olumsuz", "olumlu"],
            digits=3,
            zero_division=0,
        )
    )

    print("Karışıklık matrisi (satır=gerçek, sütun=tahmin; sıra: olumsuz, olumlu):")
    print(confusion_matrix(test_df["sentiment"], predictions, labels=[0, 1]))


if __name__ == "__main__":
    main()