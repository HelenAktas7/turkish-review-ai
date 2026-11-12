from pathlib import Path

import pandas as pd


ANNOTATIONS_DIR = Path("data/annotations")
PILOT_PATH = ANNOTATIONS_DIR / "pilot_reviews.csv"
BATCH_02_PATH = ANNOTATIONS_DIR / "batch_02_reviews.csv"
OUTPUT_PATH = ANNOTATIONS_DIR / "all_annotated_reviews.csv"

REQUIRED_COLUMNS = {
    "annotation_id",
    "sentence",
    "sentiment",
    "topic",
    "urgency",
}


def main():
    pilot = pd.read_csv(PILOT_PATH)
    batch_02 = pd.read_csv(BATCH_02_PATH)

    for file_name, df in [
        ("pilot_reviews.csv", pilot),
        ("batch_02_reviews.csv", batch_02),
    ]:
        missing_columns = REQUIRED_COLUMNS - set(df.columns)
        if missing_columns:
            raise ValueError(
                f"{file_name} dosyasında eksik sütunlar: "
                f"{sorted(missing_columns)}"
            )

    combined = pd.concat([pilot, batch_02], ignore_index=True)

    duplicate_ids = combined[
        combined["annotation_id"].duplicated(keep=False)
    ]["annotation_id"].tolist()

    if duplicate_ids:
        raise ValueError(f"Tekrarlanan annotation_id değerleri: {duplicate_ids}")

    combined = combined.sort_values("annotation_id").reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"Pilot yorum sayısı: {len(pilot)}")
    print(f"İkinci grup yorum sayısı: {len(batch_02)}")
    print(f"Birleşik yorum sayısı: {len(combined)}")
    print(f"Dosya kaydedildi: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()