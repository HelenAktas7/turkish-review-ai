from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline


TRAIN_PATH = Path("data/processed/splits/train.csv")
VALIDATION_PATH = Path("data/processed/splits/validation.csv")


def show_metrics(name, y_true, y_pred):
    print(f"\n{name}")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["olumsuz", "olumlu"],
            digits=3,
            zero_division=0,
        )
    )
    print("Karışıklık matrisi (satır=gerçek, sütun=tahmin; sıra: olumsuz, olumlu):")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))


def main():
    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)

    X_train = train_df["sentence"]
    y_train = train_df["sentiment"]
    X_validation = validation_df["sentence"]
    y_validation = validation_df["sentiment"]

    majority_label = y_train.mode().iloc[0]
    baseline_predictions = [majority_label] * len(y_validation)

    show_metrics(
        "Basit kıyas: her yoruma en sık etiketi ver",
        y_validation,
        baseline_predictions,
    )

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

    print("\nTF-IDF + Logistic Regression eğitiliyor...")
    model.fit(X_train, y_train)

    model_predictions = model.predict(X_validation)

    show_metrics(
        "TF-IDF + Logistic Regression",
        y_validation,
        model_predictions,
    )


if __name__ == "__main__":
    main()