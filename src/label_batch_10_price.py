from pathlib import Path

import pandas as pd


CANDIDATES_PATH = Path("data/annotations/batch_10_candidates.csv")
OUTPUT_PATH = Path("data/annotations/batch_10_price_reviews.csv")

TOPIC_BY_ID = {
    "A133": "fiyat_deger",
    "A138": "fiyat_deger",
    "A139": "fiyat_deger",
    "A140": "fiyat_deger",
    "A144": "fiyat_deger",
    "A157": "fiyat_deger",
    "A158": "fiyat_deger",
    "A160": "fiyat_deger",
    "A161": "fiyat_deger",
    "A164": "fiyat_deger",
    "A174": "fiyat_deger",
    "A189": "fiyat_deger",
    "A190": "fiyat_deger",
    "A200": "fiyat_deger",
    "A202": "fiyat_deger",
    "A204": "belirsiz",
}


def main():
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} zaten var. Önce dosyayı kontrol et."
        )

    candidates = pd.read_csv(CANDIDATES_PATH)
    selected_ids = set(TOPIC_BY_ID)

    batch = candidates[
        candidates["annotation_id"].isin(selected_ids)
    ].copy()

    missing_ids = selected_ids - set(batch["annotation_id"])
    if missing_ids:
        raise ValueError(f"Aday dosyasında bulunamayan ID'ler: {sorted(missing_ids)}")

    batch["topic"] = batch["annotation_id"].map(TOPIC_BY_ID)
    batch["urgency"] = "yok"

    # Arama grubu, son etiketli veri için gerekli olmadığından çıkarılır.
    batch = batch.drop(columns=["candidate_group"], errors="ignore")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    batch.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"Etiketlenen yorum sayısı: {len(batch)}")
    print("\nKonu dağılımı:")
    print(batch["topic"].value_counts())
    print("\nAciliyet dağılımı:")
    print(batch["urgency"].value_counts())
    print(f"\nDosya kaydedildi: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()