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


TRAIN_PATH = Path("data/processed/topic_splits/train.csv")
VALIDATION_PATH = Path("data/processed/topic_splits/validation.csv")
TEST_PATH = Path("data/processed/topic_splits/test.csv")
MODEL_PATH = Path("models/topic_model.joblib")

ENCODER_NAME = "intfloat/multilingual-e5-small"
EMB_WEIGHT = 2.0

MODEL_TOPICS_4 = [
    "fiyat_deger",
    "kargo_teslimat",
    "satici_iade_garanti",
    "urun_deneyimi",
]

TOPIC_MAP_4 = {
    "fiyat_deger": "fiyat_deger",
    "kargo_teslimat": "kargo_teslimat",
    "satici_iade_garanti": "satici_iade_garanti",
    "urun_kalite_performans": "urun_deneyimi",
    "kullanim_tasarim_uyumluluk": "urun_deneyimi",
}


def encode_e5(encoder: SentenceTransformer, texts):
    prefixed = [f"query: {t}" for t in texts]
    return encoder.encode(
        prefixed,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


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
        raise ValueError("Test kümesinde insan dışı etiket kaynağı var.")

    dev_df = pd.concat([train_df, val_df], ignore_index=True)
    dev_df["topic4"] = dev_df["topic"].map(TOPIC_MAP_4)
    test_df["topic4"] = test_df["topic"].map(TOPIC_MAP_4)

    human_dev = dev_df["label_source"].eq("human_labeled").sum()
    ai_dev = dev_df["label_source"].ne("human_labeled").sum()
    print(f"Eğitim+Doğrulama verisi: {len(dev_df)} ({human_dev} insan + {ai_dev} AI)")
    print(f"Final Test verisi (dokunulmamış insan etiketli): {len(test_df)}")

    print(f"\nEmbedding modeli yükleniyor: {ENCODER_NAME}")
    encoder = SentenceTransformer(ENCODER_NAME)

    print("Vektörler hesaplanıyor ve hibrit model eğitiliyor...")
    X_dev_emb = encode_e5(encoder, dev_df["sentence"].tolist())
    X_test_emb = encode_e5(encoder, test_df["sentence"].tolist())

    tfidf = make_tfidf_union()
    X_dev_tfidf = tfidf.fit_transform(dev_df["sentence"])
    X_test_tfidf = tfidf.transform(test_df["sentence"])

    X_dev = hstack([X_dev_tfidf, csr_matrix(X_dev_emb * EMB_WEIGHT)])
    X_test = hstack([X_test_tfidf, csr_matrix(X_test_emb * EMB_WEIGHT)])

    classifier = LogisticRegression(
        class_weight="balanced",
        C=3.0,
        max_iter=1000,
    )
    classifier.fit(X_dev, dev_df["topic4"])

    preds = classifier.predict(X_test)
    probs = classifier.predict_proba(X_test)
    classes = list(classifier.classes_)

    macro_f1 = f1_score(
        test_df["topic4"], preds, labels=MODEL_TOPICS_4, average="macro", zero_division=0
    )
    acc = accuracy_score(test_df["topic4"], preds)

    top2_hits = 0
    for idx, true_label in enumerate(test_df["topic4"]):
        top2 = [classes[i] for i in np.argsort(probs[idx])[-2:]]
        if true_label in top2:
            top2_hits += 1
    top2_acc = top2_hits / len(test_df)

    print("\n=== FİNAL TEST SONUÇLARI (27 insan etiketli yorum) ===")
    print(
        classification_report(
            test_df["topic4"],
            preds,
            labels=MODEL_TOPICS_4,
            digits=3,
            zero_division=0,
        )
    )
    print(f"Test Macro F1 : {macro_f1:.3f}")
    print(f"Test Doğruluk : {acc:.3f} ({int(round(acc * len(test_df)))}/{len(test_df)})")
    print(f"Top-2 Doğruluk: {top2_acc:.3f} ({top2_hits}/{len(test_df)})")
    print("\nKarışıklık matrisi (satır=gerçek, sütun=tahmin):")
    print(f"Sıra: {', '.join(MODEL_TOPICS_4)}")
    print(confusion_matrix(test_df["topic4"], preds, labels=MODEL_TOPICS_4))

    print("\nTest kümesindeki hatalı tahminler:")
    errors = 0
    for idx, (_, row) in enumerate(test_df.iterrows()):
        if preds[idx] != row["topic4"]:
            errors += 1
            order = np.argsort(probs[idx])[::-1]
            top_str = ", ".join(
                f"{classes[i]}={probs[idx][i]:.2f}" for i in order[:2]
            )
            print(
                f"- [{row['annotation_id']}] Gerçek: {row['topic4']} | "
                f"Tahmin: {preds[idx]} ({top_str})"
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
        "topics": MODEL_TOPICS_4,
        "topic_map": TOPIC_MAP_4,
        "test_macro_f1": float(macro_f1),
        "test_accuracy": float(acc),
        "test_top2_accuracy": float(top2_acc),
    }
    joblib.dump(artifact, MODEL_PATH)

    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"\nKonu modeli kaydedildi: {MODEL_PATH} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
