from pathlib import Path

import pandas as pd


CLEAN_PATH = Path("data/processed/turkish_product_reviews_clean.csv")
OUTPUT_PATH = Path("data/annotations/pilot_reviews.csv")


def main():
    df = pd.read_csv(CLEAN_PATH)

    negative = df[df["sentiment"] == 0].sample(n=10, random_state=42)
    positive = df[df["sentiment"] == 1].sample(n=10, random_state=42)

    pilot = pd.concat([negative, positive])
    pilot = pilot.sample(frac=1, random_state=42).reset_index(drop=True)

    pilot.insert(0, "annotation_id", [f"A{i:03d}" for i in range(1, len(pilot) + 1)])
    pilot["topic"] = ""
    pilot["urgency"] = ""

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pilot.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"Pilot yorum sayısı: {len(pilot)}")
    print(f"Dosya kaydedildi: {OUTPUT_PATH}")
    print("Konu ve aciliyet sütunları elle doldurulmak üzere boş bırakıldı.")


if __name__ == "__main__":
    main()