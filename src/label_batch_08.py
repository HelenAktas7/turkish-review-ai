from pathlib import Path

import pandas as pd


CANDIDATES_PATH = Path("data/annotations/batch_08_candidates.csv")
OUTPUT_PATH = Path("data/annotations/batch_08_reviews.csv")

SELECTED_IDS = {
    "A092",
    "A098",
    "A102",
    "A103",
    "A105",
    "A106",
    "A107",
}


def main():
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} zaten var; üzerine yazmamak için durdum."
        )

    candidates = pd.read_csv(
        CANDIDATES_PATH,
        dtype={"annotation_id": str},
    )

    selected = candidates[
        candidates["annotation_id"].isin(SELECTED_IDS)
    ].copy()

    found_ids = set(selected["annotation_id"])
    missing_ids = SELECTED_IDS - found_ids
    if missing_ids:
        raise ValueError(f"Aday dosyasında bulunamayan ID'ler: {sorted(missing_ids)}")

    selected["topic"] = "satici_iade_garanti"
    selected["urgency"] = "yok"

    selected.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"Seçilen yorum sayısı: {len(selected)}")
    print(f"Dosya kaydedildi: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()