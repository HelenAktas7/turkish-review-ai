from pathlib import Path

import pandas as pd


CANDIDATES_PATH = Path("data/annotations/batch_09_candidates.csv")
OUTPUT_PATH = Path("data/annotations/batch_09_reviews.csv")

LABELS = {
    "A115": ("satici_iade_garanti", "yok"),
    "A119": ("satici_iade_garanti", "dusuk"),
    "A126": ("satici_iade_garanti", "dusuk"),
    "A127": ("satici_iade_garanti", "dusuk"),
    "A128": ("satici_iade_garanti", "yok"),
}


def main():
    if OUTPUT_PATH.exists():
        raise FileExistsError(f"{OUTPUT_PATH} zaten var.")

    candidates = pd.read_csv(
        CANDIDATES_PATH,
        dtype={"annotation_id": str},
    )

    selected = candidates[
        candidates["annotation_id"].isin(LABELS)
    ].copy()

    missing_ids = set(LABELS) - set(selected["annotation_id"])
    if missing_ids:
        raise ValueError(f"Aday dosyasında bulunamayan ID'ler: {sorted(missing_ids)}")

    selected["topic"] = selected["annotation_id"].map(
        lambda annotation_id: LABELS[annotation_id][0]
    )
    selected["urgency"] = selected["annotation_id"].map(
        lambda annotation_id: LABELS[annotation_id][1]
    )

    selected.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"Seçilen yorum sayısı: {len(selected)}")
    print(f"Dosya kaydedildi: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()