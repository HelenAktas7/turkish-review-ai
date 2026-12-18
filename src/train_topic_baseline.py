from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline


TRAIN_PATH = Path("data/processed/topic_splits/train.csv")
VALIDATION_PATH = Path("data/processed/topic_splits/validation.csv")

MODEL_TOPICS = [
    "fiyat_deger",
    "kargo_teslimat",
    "kullanim_tasarim_uyumluluk",
    "satici_iade_garanti",
    "urun_kalite_performans",
]


def show_metrics(name, y_true, y_pred):
    print(f"\n{name}")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=MODEL_TOPICS,
            digits=3,
            zero_division=0,
        )
    )
    print("Karışıklık matrisi (satır=gerçek, sütun=tahmin):")
    print(f"Sıra: {', '.join(MODEL_TOPICS)}")
    print(confusion_matrix(y_true, y_pred, labels=MODEL_TOPICS))


def main():
    train_df = pd.read_csv(TRAIN_PATH, dtype={"annotation_id": str})
    validation_df = pd.read_csv(VALIDATION_PATH, dtype={"annotation_id": str})

    if validation_df["label_source"].ne("human_labeled").any():
        raise ValueError("Doğrulama kümesinde insan dışı etiket kaynağı var.")

    X_train = train_df["sentence"]
    y_train = train_df["topic"]
    X_val = validation_df["sentence"]
    y_val = validation_df["topic"]

    human_train_count = train_df["label_source"].eq("human_labeled").sum()
    ai_train_count = train_df["label_source"].eq("assistant_proposed").sum()

    print(f"Eğitim yorumu: {len(train_df)} ({human_train_count} insan + {ai_train_count} AI önerisi)")
    print(f"Doğrulama yorumu (insan etiketli): {len(validation_df)}")
    print("\nDoğrulama kümesi sınıf dağılımı:")
    print(y_val.value_counts().reindex(MODEL_TOPICS, fill_value=0))

    majority_topic = y_train.mode().iloc[0]
    dummy_predictions = [majority_topic] * len(y_val)
    show_metrics(
        f"Basit kıyas: her yoruma en sık konu ({majority_topic})",
        y_val,
        dummy_predictions,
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
    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)
    classes = list(model.classes_)

    show_metrics(
        "TF-IDF (kelime 1-2) + Logistic Regression (Doğrulama)",
        y_val,
        predictions,
    )

    print("\nDoğrulama kümesindeki hatalı tahminler:")
    errors = 0
    for idx, (_, row) in enumerate(validation_df.iterrows()):
        pred = predictions[idx]
        if pred != row["topic"]:
            errors += 1
            pred_prob = probabilities[idx, classes.index(pred)]
            true_prob = probabilities[idx, classes.index(row["topic"])]
            print(
                f"- [{row['annotation_id']}] Gerçek: {row['topic']} ({true_prob:.2f}) "
                f"| Tahmin: {pred} ({pred_prob:.2f})"
            )
            print(f"  Yorum: {row['sentence']}")

    if errors == 0:
        print("Doğrulama kümesinde hata yok.")
    else:
        print(f"\nToplam hata: {errors} / {len(validation_df)}")


if __name__ == "__main__":
    main()
