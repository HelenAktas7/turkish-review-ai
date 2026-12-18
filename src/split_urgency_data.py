from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


ANNOTATIONS_PATH = Path("data/annotations/all_annotated_reviews.csv")
PROVENANCE_PATHS = [
    Path("data/annotations/batch_11_label_provenance.csv"),
    Path("data/annotations/batch_12_label_provenance.csv"),
]
OUTPUT_DIR = Path("data/processed/urgency_splits")

URGENCY_MAP_3 = {
    "yok": "yok",
    "dusuk": "dusuk",
    "orta": "mudahale_gerekli",
    "yuksek": "mudahale_gerekli",
}
LEVELS_3 = ["yok", "dusuk", "mudahale_gerekli"]


def show_summary(name, frame):
    print(f"\n{name}: {len(frame)} yorum")
    counts = frame["urgency_level"].value_counts().reindex(LEVELS_3, fill_value=0)
    for level, count in counts.items():
        print(f"  {level}: {count}")


def main():
    annotations = pd.read_csv(ANNOTATIONS_PATH, dtype={"annotation_id": str})
    provenance = pd.concat(
        [
            pd.read_csv(path, dtype={"annotation_id": str})
            for path in PROVENANCE_PATHS
        ],
        ignore_index=True,
    )

    verified_mask = (
        provenance["independently_human_verified"]
        .astype(str)
        .str.lower()
        .eq("true")
    )
    ai_proposed_ids = set(provenance.loc[~verified_mask, "annotation_id"])

    annotations = annotations[annotations["urgency"].isin(URGENCY_MAP_3)].copy()
    annotations["urgency_level"] = annotations["urgency"].map(URGENCY_MAP_3)

    human_labeled = annotations[
        ~annotations["annotation_id"].isin(ai_proposed_ids)
    ].copy()
    ai_proposed = annotations[
        annotations["annotation_id"].isin(ai_proposed_ids)
    ].copy()

    human_train, human_holdout = train_test_split(
        human_labeled,
        test_size=0.30,
        random_state=42,
        stratify=human_labeled["urgency_level"],
    )
    validation, test = train_test_split(
        human_holdout,
        test_size=0.50,
        random_state=42,
        stratify=human_holdout["urgency_level"],
    )

    human_train["label_source"] = "human_labeled"
    ai_proposed["label_source"] = "assistant_proposed"
    validation["label_source"] = "human_labeled"
    test["label_source"] = "human_labeled"

    train = pd.concat([human_train, ai_proposed], ignore_index=True)
    columns = [
        "annotation_id",
        "sentence",
        "sentiment",
        "topic",
        "urgency",
        "urgency_level",
        "label_source",
    ]
    train = train[columns].sample(frac=1, random_state=42).reset_index(drop=True)
    validation = validation[columns].reset_index(drop=True)
    test = test[columns].reset_index(drop=True)

    all_ids = pd.concat(
        [train["annotation_id"], validation["annotation_id"], test["annotation_id"]],
        ignore_index=True,
    )
    if all_ids.duplicated().any():
        raise ValueError("Aynı yorum birden fazla aciliyet veri grubuna düşmüş.")
    if validation["label_source"].ne("human_labeled").any() or test[
        "label_source"
    ].ne("human_labeled").any():
        raise ValueError("Doğrulama ve testte insan dışı etiket kaynağı bulundu.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUTPUT_DIR / "train.csv", index=False, encoding="utf-8-sig")
    validation.to_csv(
        OUTPUT_DIR / "validation.csv", index=False, encoding="utf-8-sig"
    )
    test.to_csv(OUTPUT_DIR / "test.csv", index=False, encoding="utf-8-sig")

    print("Aciliyet bölmesi tamamlandı; model eğitilmedi.")
    print(f"İnsan etiketli toplam yorum: {len(human_labeled)}")
    print(f"Eğitime eklenen AI önerili yorum: {len(ai_proposed)}")
    show_summary("Eğitim", train)
    show_summary("Doğrulama", validation)
    show_summary("Test", test)
    print(f"\nDosyalar kaydedildi: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
