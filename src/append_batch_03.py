from pathlib import Path

import pandas as pd


MASTER_PATH = Path("data/annotations/all_annotated_reviews.csv")
BATCH_PATH = Path("data/annotations/batch_03_reviews.csv")


def main():
    master = pd.read_csv(MASTER_PATH, dtype={"annotation_id": str})
    batch = pd.read_csv(BATCH_PATH, dtype={"annotation_id": str})

    duplicate_ids = set(master["annotation_id"]) & set(batch["annotation_id"])
    if duplicate_ids:
        raise ValueError(f"Ana dosyada zaten bulunan ID'ler: {sorted(duplicate_ids)}")

    combined = pd.concat([master, batch], ignore_index=True)

    if combined["annotation_id"].duplicated().any():
        raise ValueError("Birleşik dosyada tekrarlanan yorum ID'si var.")

    combined = combined.sort_values("annotation_id").reset_index(drop=True)
    combined.to_csv(MASTER_PATH, index=False, encoding="utf-8-sig")

    print(f"Önceki yorum sayısı: {len(master)}")
    print(f"Eklenen yorum sayısı: {len(batch)}")
    print(f"Yeni toplam: {len(combined)}")
    print(f"Ana dosya güncellendi: {MASTER_PATH}")


if __name__ == "__main__":
    main()