from pathlib import Path
import unicodedata
import pandas as pd

CLEAN_PATH = Path("data/processed/turkish_product_reviews_clean.csv")
ANNOTATIONS_DIR = Path("data/annotations")
MASTER_PATH = ANNOTATIONS_DIR / "all_annotated_reviews.csv"
OUTPUT_PATH = ANNOTATIONS_DIR / "batch_12_candidates.csv"

SEARCH_RULES = {
    "satici_iade_garanti": r"iade.{0,45}(redd|kabul|kod|surec|edemed|almad|yapmad)|para iadesi|garanti.{0,50}(redd|kapsam|servis|sorun|yapmad)|servis.{0,45}(ucret|ilgisiz|sorun|yardim|gelmedi|memnun)|satici.{0,45}(ilgilen|cevap|yanlis|eksik|sorun|tesekkur)|magaza.{0,45}(ilgilen|cevap|yanlis|eksik|sorun)|musteri hizmetleri",
    "kargo_teslimat": r"hizli kargo|hizli teslim|zamaninda geldi|ertesi gun geldi|paketlemesi (guzel|harika|kotu)|ozenli paket|sorunsuz teslim|kargo icin tesekkur|kargo.{0,45}(gec|bekle|hasar|eksik|yanlis|sorun)|gec (geldi|ulasti|teslim)|hasarli (geldi|kutu)|kutu hasarli|paketleme (kotu|yetersiz)|eksik geldi|yanlis geldi|teslim edilemedi",
    "fiyat_deger": r"fiyat performans|fiyatina gore|fiyatina deger|bu fiyata|piyasa fiyat|daha ucuz|en ucuz|uygun fiyat|pahali|ucuz|indirim|kampanya|ekonomik|parasina deger|fiyat farki",
}
QUOTAS = {
    "satici_iade_garanti": {0: 35, 1: 20},
    "kargo_teslimat": {0: 30, 1: 25},
    "fiyat_deger": {0: 15, 1: 8},
}


def normalize(value):
    value = str(value).lower().replace("ı", "i")
    return "".join(ch for ch in unicodedata.normalize("NFKD", value) if not unicodedata.combining(ch))


def main():
    if OUTPUT_PATH.exists():
        raise FileExistsError(f"{OUTPUT_PATH} zaten var; üzerine yazmadım.")

    clean = pd.read_csv(CLEAN_PATH)
    master = pd.read_csv(MASTER_PATH)
    seen = set(master["sentence"].dropna())
    # Daha önce insan/assistant tarafından incelenen adayları yeniden getirme.
    for path in ANNOTATIONS_DIR.glob("batch_*_candidates.csv"):
        prior = pd.read_csv(path)
        if "sentence" in prior.columns:
            seen.update(prior["sentence"].dropna())

    remaining = clean[~clean["sentence"].isin(seen)].copy()
    text = remaining["sentence"].fillna("").map(normalize)
    chosen = set()
    pieces = []
    seed = 121

    for group, pattern in SEARCH_RULES.items():
        match = text.str.contains(pattern, regex=True, na=False)
        pool = remaining[match & ~remaining["sentence"].isin(chosen)]
        for sentiment, quota in QUOTAS[group].items():
            part_pool = pool[pool["sentiment"] == sentiment]
            n = min(quota, len(part_pool))
            if n:
                part = part_pool.sample(n=n, random_state=seed).copy()
                part["candidate_group"] = group
                pieces.append(part)
                chosen.update(part["sentence"])
            seed += 1

    batch = pd.concat(pieces, ignore_index=True).sample(frac=1, random_state=129).reset_index(drop=True)
    batch.insert(0, "annotation_id", [f"A{i:03d}" for i in range(394, 394 + len(batch))])
    batch["topic"] = ""
    batch["urgency"] = ""
    batch = batch[["annotation_id", "sentence", "sentiment", "topic", "urgency", "candidate_group"]]
    batch.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"Aday sayısı: {len(batch)}")
    print(pd.crosstab(batch.candidate_group, batch.sentiment).to_string())
    print(f"Dosya: {OUTPUT_PATH}")
    print("Arama eşleşmesi henüz nihai konu etiketi değildir.")


if __name__ == "__main__":
    main()
