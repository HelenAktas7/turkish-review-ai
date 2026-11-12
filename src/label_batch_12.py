from pathlib import Path
import pandas as pd

CANDIDATES_PATH = Path("data/annotations/batch_12_candidates.csv")
OUTPUT_PATH = Path("data/annotations/batch_12_reviews.csv")

TOPIC_BY_ID = {}
for ids in ["A396 A404 A421 A426 A428 A435 A442 A443 A447 A449 A451 A453 A455 A461 A462 A473 A483 A497 A505 A514 A515 A521 A525"]:
    TOPIC_BY_ID.update({item: "satici_iade_garanti" for item in ids.split()})
for ids in ["A395 A401 A402 A412 A414 A416 A420 A430 A431 A454 A468 A471 A476 A479 A480 A481 A498 A499 A502 A503 A506 A508 A510"]:
    TOPIC_BY_ID.update({item: "kargo_teslimat" for item in ids.split()})
for ids in ["A397 A434 A441 A475 A482 A485 A522"]:
    TOPIC_BY_ID.update({item: "fiyat_deger" for item in ids.split()})

URGENCY_BY_ID = {
    "A396": "orta", "A428": "orta", "A435": "orta", "A443": "orta",
    "A447": "orta", "A449": "dusuk", "A461": "orta", "A462": "dusuk",
    "A483": "orta", "A515": "dusuk",
    "A395": "orta", "A414": "dusuk", "A430": "dusuk", "A431": "orta",
    "A454": "dusuk", "A481": "orta", "A498": "orta", "A499": "orta",
    "A502": "dusuk", "A508": "orta", "A397": "dusuk",
}


def main():
    if OUTPUT_PATH.exists():
        raise FileExistsError(f"{OUTPUT_PATH} zaten var; üzerine yazmadım.")
    candidates = pd.read_csv(CANDIDATES_PATH, dtype={"annotation_id": str})
    wanted = set(TOPIC_BY_ID)
    batch = candidates[candidates.annotation_id.isin(wanted)].copy()
    missing = wanted - set(batch.annotation_id)
    if missing:
        raise ValueError(f"Aday dosyasında bulunamayan ID'ler: {sorted(missing)}")
    if batch.annotation_id.duplicated().any():
        raise ValueError("Aday dosyasında yinelenen ID var.")

    batch["topic"] = batch.annotation_id.map(TOPIC_BY_ID)
    batch["urgency"] = batch.annotation_id.map(URGENCY_BY_ID).fillna("yok")
    batch = batch[["annotation_id", "sentence", "sentiment", "topic", "urgency"]].sort_values("annotation_id")
    batch.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"Etiketlenen yorum: {len(batch)}")
    print("Konu dağılımı:")
    print(batch.topic.value_counts().to_string())
    print("Aciliyet dağılımı:")
    print(batch.urgency.value_counts().to_string())
    print(f"Dosya kaydedildi: {OUTPUT_PATH}")
    print("Etiket kaynağı: asistan önerisi; bağımsız insan doğrulaması yok.")


if __name__ == "__main__":
    main()
