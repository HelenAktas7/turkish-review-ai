from pathlib import Path

import pandas as pd


CLEAN_PATH = Path("data/processed/turkish_product_reviews_clean.csv")
ANNOTATED_PATH = Path("data/annotations/all_annotated_reviews.csv")
OUTPUT_PATH = Path("data/annotations/batch_07_reviews.csv")


def main():
    df = pd.read_csv(CLEAN_PATH)
    annotated = pd.read_csv(ANNOTATED_PATH)

    already_selected = set(annotated["sentence"])
    remaining = df[~df["sentence"].isin(already_selected)]

    negative = remaining[remaining["sentiment"] == 0].sample(
        n=10, random_state=69
    )
    positive = remaining[remaining["sentiment"] == 1].sample(
        n=10, random_state=69
    )

    batch = pd.concat([negative, positive])
    batch = batch.sample(frac=1, random_state=69).reset_index(drop=True)

    batch.insert(
        0,
        "annotation_id",
        [f"A{i:03d}" for i in range(69, 89)],
    )
    batch["topic"] = ""
    batch["urgency"] = ""

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    batch.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"Yeni yorum sayısı: {len(batch)}")
    print(f"Olumsuz yorum: {(batch['sentiment'] == 0).sum()}")
    print(f"Olumlu yorum: {(batch['sentiment'] == 1).sum()}")
    print(f"Dosya kaydedildi: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()