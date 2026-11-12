from pathlib import Path
import shutil
import pandas as pd

MASTER_PATH = Path("data/annotations/all_annotated_reviews.csv")
BATCH_PATH = Path("data/annotations/batch_11_reviews.csv")
BACKUP_PATH = Path("data/annotations/all_annotated_reviews_before_ai_expansion.csv")
PROVENANCE_PATH = Path("data/annotations/batch_11_label_provenance.csv")


def main():
    master = pd.read_csv(MASTER_PATH, dtype={"annotation_id": str})
    batch = pd.read_csv(BATCH_PATH, dtype={"annotation_id": str})

    duplicates = set(master.annotation_id) & set(batch.annotation_id)
    if duplicates:
        raise ValueError(f"Ana dosyada zaten bulunan ID'ler: {sorted(duplicates)}")
    if batch[["topic", "urgency"]].isna().any().any():
        raise ValueError("Boş konu/aciliyet etiketi var; ekleme iptal edildi.")
    if BACKUP_PATH.exists():
        raise FileExistsError(f"Yedek zaten var: {BACKUP_PATH}")

    shutil.copy2(MASTER_PATH, BACKUP_PATH)
    combined = pd.concat([master, batch], ignore_index=True)
    combined.to_csv(MASTER_PATH, index=False, encoding="utf-8-sig")

    provenance = pd.DataFrame({
        "annotation_id": batch.annotation_id,
        "label_source": "assistant_proposed",
        "independently_human_verified": False,
    })
    provenance.to_csv(PROVENANCE_PATH, index=False, encoding="utf-8-sig")

    print(f"Önceki yorum sayısı: {len(master)}")
    print(f"Eklenen yorum sayısı: {len(batch)}")
    print(f"Yeni toplam: {len(combined)}")
    print(f"Yedek: {BACKUP_PATH}")
    print(f"Etiket kaynağı kaydı: {PROVENANCE_PATH}")


if __name__ == "__main__":
    main()
