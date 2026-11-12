from pathlib import Path

import pandas as pd


CLEAN_PATH = Path("data/processed/turkish_product_reviews_clean.csv")
PILOT_PATH = Path("data/annotations/pilot_reviews.csv")
OUTPUT_PATH = Path("data/annotations/batch_02_reviews.csv")


def main():
    df = pd.read_csv(CLEAN_PATH)
    pilot = pd.read_csv(PILOT_PATH)

    already_selected = set(pilot["sentence"])
    remaining = df[~df["sentence"].isin(already_selected)]

    negative = remaining[remaining["sentiment"] == 0].sample(
        n=10, random_state=43
    )
    positive = remaining[remaining["sentiment"] == 1].sample(
        n=10, random_state=43
    )

    batch = pd.concat([negative, positive])
    batch = batch.sample(frac=1, random_state=43).reset_index(drop=True)

    batch.insert(
        0,
        "annotation_id",
        [f"A{i:03d}" for i in range(21, 41)],
    )
    batch["topic"] = ""
    batch["urgency"] = ""

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    batch.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"Yeni yorum sayısı: {len(batch)}")
    print(f"Dosya kaydedildi: {OUTPUT_PATH}")
    print("Önceki 20 yorum bu gruba tekrar alınmadı.")


if __name__ == "__main__":
    main()