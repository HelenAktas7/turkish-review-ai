from pathlib import Path
import shutil
import pandas as pd

MASTER_PATH = Path("data/annotations/all_annotated_reviews.csv")
BATCH_PATH = Path("data/annotations/batch_12_reviews.csv")
BACKUP_PATH = Path("data/annotations/all_annotated_reviews_before_batch_12.csv")
PROVENANCE_PATH = Path("data/annotations/batch_12_label_provenance.csv")


def main():
    master = pd.read_csv(MASTER_PATH, dtype={"annotation_id": str})
    batch = pd.read_csv(BATCH_PATH, dtype={"annotation_id": str})
    duplicate_ids = set(master.annotation_id) & set(batch.annotation_id)
    duplicate_sentences = set(master.sentence) & set(batch.sentence)
    if duplicate_ids:
        raise ValueError(f"Yinelenen ID: {sorted(duplicate_ids)}")
    if duplicate_sentences:
        raise ValueError(f"Yinelenen yorum metni sayısı: {len(duplicate_sentences)}")
    if batch[["topic", "urgency"]].isna().any().any():
        raise ValueError("Boş konu/aciliyet etiketi bulundu.")
    if BACKUP_PATH.exists():
        raise FileExistsError(f"Yedek zaten var: {BACKUP_PATH}")

    shutil.copy2(MASTER_PATH, BACKUP_PATH)
    combined = pd.concat([master, batch], ignore_index=True)
    combined.to_csv(MASTER_PATH, index=False, encoding="utf-8-sig")
    pd.DataFrame({
        "annotation_id": batch.annotation_id,
        "label_source": "assistant_proposed",
        "independently_human_verified": False,
    }).to_csv(PROVENANCE_PATH, index=False, encoding="utf-8-sig")
    print(f"Önceki yorum sayısı: {len(master)}")
    print(f"Eklenen yorum sayısı: {len(batch)}")
    print(f"Yeni toplam: {len(combined)}")
    print(f"Yedek: {BACKUP_PATH}")
    print(f"Kaynak kaydı: {PROVENANCE_PATH}")


if __name__ == "__main__":
    main()
