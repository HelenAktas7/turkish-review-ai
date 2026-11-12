from pathlib import Path
import pandas as pd

CANDIDATES_PATH = Path("data/annotations/batch_11_candidates.csv")
OUTPUT_PATH = Path("data/annotations/batch_11_reviews.csv")

TOPIC_BY_ID = {}
for ids in ["A230 A265 A271 A351 A381 A267"]:
    TOPIC_BY_ID.update({item: "urun_kalite_performans" for item in ids.split()})
for ids in ["A211 A220 A226 A221 A254 A275 A288 A296 A301 A321 A325 A335 A344 A384 A240 A345 A319 A213 A214 A225 A234 A237 A242 A262 A276 A283 A284 A303 A308 A314"]:
    TOPIC_BY_ID.update({item: "kullanim_tasarim_uyumluluk" for item in ids.split()})
for ids in ["A266 A320 A363 A379 A377 A309 A238 A362 A387 A389 A290"]:
    TOPIC_BY_ID.update({item: "satici_iade_garanti" for item in ids.split()})
for ids in ["A227 A231 A241 A277 A279 A285 A307 A311 A316 A322 A337 A359 A368 A371"]:
    TOPIC_BY_ID.update({item: "kargo_teslimat" for item in ids.split()})
for ids in ["A218 A228 A229 A245 A257 A286 A313 A323 A324 A326 A331 A346 A347 A355 A358 A372 A376 A393 A280 A317 A383"]:
    TOPIC_BY_ID.update({item: "fiyat_deger" for item in ids.split()})

URGENCY_BY_ID = {
    "A265": "orta", "A267": "yuksek",
    "A221": "orta", "A296": "orta", "A325": "orta", "A335": "orta", "A345": "orta",
    "A214": "dusuk", "A308": "dusuk",
    "A266": "dusuk", "A290": "orta", "A309": "dusuk", "A320": "dusuk",
    "A363": "orta", "A377": "orta", "A379": "orta",
    "A227": "orta", "A277": "orta", "A279": "orta", "A311": "dusuk",
    "A368": "orta", "A371": "orta",
    "A228": "dusuk",
}


def main():
    if OUTPUT_PATH.exists():
        raise FileExistsError(f"{OUTPUT_PATH} zaten var; üzerine yazmadım.")
    candidates = pd.read_csv(CANDIDATES_PATH, dtype={"annotation_id": str})
    selected_ids = set(TOPIC_BY_ID)
    batch = candidates[candidates["annotation_id"].isin(selected_ids)].copy()
    missing = selected_ids - set(batch["annotation_id"])
    if missing:
        raise ValueError(f"Aday dosyasında bulunamayan ID'ler: {sorted(missing)}")
    if batch["annotation_id"].duplicated().any():
        raise ValueError("Aday dosyasında yinelenen annotation_id bulundu.")

    batch["topic"] = batch["annotation_id"].map(TOPIC_BY_ID)
    batch["urgency"] = batch["annotation_id"].map(URGENCY_BY_ID).fillna("yok")
    batch = batch[["annotation_id", "sentence", "sentiment", "topic", "urgency"]]
    batch = batch.sort_values("annotation_id")
    batch.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"Etiketlenen yorum: {len(batch)}")
    print("Konu dağılımı:")
    print(batch["topic"].value_counts().to_string())
    print("Aciliyet dağılımı:")
    print(batch["urgency"].value_counts().to_string())
    print(f"Dosya kaydedildi: {OUTPUT_PATH}")
    print("Bu etiketler asistan tarafından önerilmiştir; bağımsız insan doğrulaması yapılmamıştır.")


if __name__ == "__main__":
    main()
