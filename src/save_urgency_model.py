from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import FeatureUnion


TRAIN_PATH = Path("data/processed/urgency_splits/train.csv")
VALIDATION_PATH = Path("data/processed/urgency_splits/validation.csv")
TEST_PATH = Path("data/processed/urgency_splits/test.csv")
MODEL_PATH = Path("models/urgency_model.joblib")

ENCODER_NAME = "intfloat/multilingual-e5-small"
EMB_WEIGHT = 2.0

URGENCY_BINARY_MAP = {
    "yok": "rutin",
    "dusuk": "rutin",
    "mudahale_gerekli": "mudahale_gerekli",
}
CLASSES = ["rutin", "mudahale_gerekli"]


def make_tfidf_union():
    return FeatureUnion(
        [
            (
                "words",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=50_000,
                    sublinear_tf=True,
                ),
            ),
            (
                "chars",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=80_000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def main():
    train_df = pd.read_csv(TRAIN_PATH, dtype={"annotation_id": str})
    val_df = pd.read_csv(VALIDATION_PATH, dtype={"annotation_id": str})
    test_df = pd.read_csv(TEST_PATH, dtype={"annotation_id": str})

    if test_df["label_source"].ne("human_labeled").any():
        raise ValueError("Aciliyet test kümesinde insan dışı etiket kaynağı var.")

    dev_df = pd.concat([train_df, val_df], ignore_index=True)
    dev_df["urgency_bin"] = dev_df["urgency_level"].map(URGENCY_BINARY_MAP)
    test_df["urgency_bin"] = test_df["urgency_level"].map(URGENCY_BINARY_MAP)

    human_dev = dev_df["label_source"].eq("human_labeled").sum()
    ai_dev = dev_df["label_source"].ne("human_labeled").sum()
    print(f"Eğitim+Doğrulama: {len(dev_df)} ({human_dev} insan + {ai_dev} AI)")
    print(f"Final Test (dokunulmamış insan etiketli): {len(test_df)}")

    encoder = SentenceTransformer(ENCODER_NAME)
    X_dev_emb = encoder.encode(
        [f"query: {t}" for t in dev_df["sentence"]],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    X_test_emb = encoder.encode(
        [f"query: {t}" for t in test_df["sentence"]],
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    tfidf = make_tfidf_union()
    X_dev = hstack([tfidf.fit_transform(dev_df["sentence"]), csr_matrix(X_dev_emb * EMB_WEIGHT)])
    X_test = hstack([tfidf.transform(test_df["sentence"]), csr_matrix(X_test_emb * EMB_WEIGHT)])

    classifier = LogisticRegression(
        class_weight="balanced",
        C=3.0,
        max_iter=1000,
    )
    classifier.fit(X_dev, dev_df["urgency_bin"])

    preds = classifier.predict(X_test)
    probs = classifier.predict_proba(X_test)
    urgent_col = list(classifier.classes_).index("mudahale_gerekli")
    urgent_probs = probs[:, urgent_col]

    macro_f1 = f1_score(
        test_df["urgency_bin"], preds, labels=CLASSES, average="macro", zero_division=0
    )
    acc = accuracy_score(test_df["urgency_bin"], preds)

    print("\n=== ACİLİYET FİNAL TEST SONUÇLARI (27 insan etiketli yorum) ===")
    print(
        classification_report(
            test_df["urgency_bin"],
            preds,
            labels=CLASSES,
            digits=3,
            zero_division=0,
        )
    )
    print(f"Test Macro F1 : {macro_f1:.3f}")
    print(f"Test Doğruluk : {acc:.3f} ({int(round(acc * len(test_df)))}/{len(test_df)})")
    print("\nKarışıklık matrisi (satır=gerçek, sütun=tahmin; sıra: rutin, mudahale_gerekli):")
    print(confusion_matrix(test_df["urgency_bin"], preds, labels=CLASSES))

    print("\nTest kümesindeki hatalı tahminler:")
    errors = 0
    for idx, (_, row) in enumerate(test_df.iterrows()):
        if preds[idx] != row["urgency_bin"]:
            errors += 1
            print(
                f"- [{row['annotation_id']}] Gerçek: {row['urgency_bin']} (ham: {row['urgency']}) "
                f"| Tahmin: {preds[idx]} (müdahale olasılığı={urgent_probs[idx]:.2f})"
            )
            print(f"  Yorum: {row['sentence']}")
    if errors == 0:
        print("Hata yok!")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "tfidf": tfidf,
        "classifier": classifier,
        "encoder_name": ENCODER_NAME,
        "emb_weight": EMB_WEIGHT,
        "classes": CLASSES,
        "urgent_threshold": 0.50,
        "watch_threshold": 0.30,
        "test_macro_f1": float(macro_f1),
        "test_accuracy": float(acc),
    }
    joblib.dump(artifact, MODEL_PATH)

    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"\nAciliyet modeli kaydedildi: {MODEL_PATH} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
