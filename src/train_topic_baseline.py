from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


ANNOTATIONS_PATH = Path("data/annotations/all_annotated_reviews.csv")
PROVENANCE_PATHS = [
    Path("data/annotations/batch_11_label_provenance.csv"),
    Path("data/annotations/batch_12_label_provenance.csv"),
]

# Pilot model: these five topics have enough labeled examples for a first pass.
MODEL_TOPICS = [
    "fiyat_deger",
    "kargo_teslimat",
    "kullanim_tasarim_uyumluluk",
    "satici_iade_garanti",
    "urun_kalite_performans",
]


def main():
    annotations = pd.read_csv(ANNOTATIONS_PATH, dtype={"annotation_id": str})
    provenance_frames = [
        pd.read_csv(path, dtype={"annotation_id": str}) for path in PROVENANCE_PATHS
    ]
    ai_proposed_ids = set(
        pd.concat(provenance_frames, ignore_index=True)["annotation_id"]
    )

    annotations = annotations[annotations["topic"].isin(MODEL_TOPICS)].copy()
    human_labeled = annotations[
        ~annotations["annotation_id"].isin(ai_proposed_ids)
    ].copy()
    ai_proposed = annotations[
        annotations["annotation_id"].isin(ai_proposed_ids)
    ].copy()

    if human_labeled["topic"].value_counts().reindex(MODEL_TOPICS, fill_value=0).min() < 2:
        raise ValueError("Her konu için test ayırmaya yetecek insan etiketli örnek yok.")

    human_train, human_test = train_test_split(
        human_labeled,
        test_size=0.20,
        random_state=42,
        stratify=human_labeled["topic"],
    )

    # AI-proposed labels are training-only. Test metrics use human-labeled rows.
    train_df = pd.concat([human_train, ai_proposed], ignore_index=True)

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

    print(f"Kullanılan konu başlıkları: {len(MODEL_TOPICS)}")
    print(f"İnsan etiketli eğitim yorumu: {len(human_train)}")
    print(f"Eğitime eklenen AI önerili yorum: {len(ai_proposed)}")
    print(f"Bağımsız insan etiketli test yorumu: {len(human_test)}")
    print("\nTest kümesi sınıf dağılımı:")
    print(human_test["topic"].value_counts().reindex(MODEL_TOPICS, fill_value=0))

    print("\nTF-IDF + Logistic Regression eğitiliyor...")
    model.fit(train_df["sentence"], train_df["topic"])
    predictions = model.predict(human_test["sentence"])

    print("\nİnsan etiketli test kümesi sonuçları:")
    print(
        classification_report(
            human_test["topic"],
            predictions,
            labels=MODEL_TOPICS,
            digits=3,
            zero_division=0,
        )
    )
    print("Karışıklık matrisi (satır=gerçek, sütun=tahmin):")
    print(confusion_matrix(human_test["topic"], predictions, labels=MODEL_TOPICS))
    print(
        "\nNot: Bu küçük test kümesi yalnızca ilk pilot ölçümüdür; "
        "genel kullanım başarısı iddiası için daha fazla bağımsız insan etiketi gerekir."
    )


if __name__ == "__main__":
    main()
