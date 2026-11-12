from pathlib import Path
import re
import unicodedata

import pandas as pd

CLEAN_PATH = Path("data/processed/turkish_product_reviews_clean.csv")
MASTER_PATH = Path("data/annotations/all_annotated_reviews.csv")
OUTPUT_PATH = Path("data/annotations/batch_11_candidates.csv")

# Bu terimler yalnızca aday aramak içindir; otomatik konu etiketi değildir.
SEARCH_RULES = {
    "satici_iade_garanti": r"iade|degisim|garanti|satici|magaza|servis|fatura|iade kod|para iadesi|eksik parca|yanlis urun",
    "kargo_teslimat": r"kargo|teslimat|paketleme|paket|sube|dagitim|gecik|ulas|ertesi gun|ayni gun kargo|kargoya",
    "kullanim_tasarim_uyumluluk": r"kurulum|montaj|beden|numara|uyum|tasarim|kullanim|kullanisli|ergonomi|sigm|boyut|olcu|takma|kuramadim",
    "fiyat_deger": r"fiyat|pahali|ucuz|indirim|kampanya|ekonomik|piyasa|parasina|fiyata|fiyatina",
    "urun_kalite_performans": r"kalite|performans|dayanik|bozul|bozuk|kiril|ariza|calism|islev|is gor|sesli|gurultu|koku|beklent|verim",
}

# 50 örneklik ilk pilot hedefi için eksik konu/sentiment hücrelerini tamamlayacak,
# yedekli aday sayıları. 0=olumsuz, 1=olumlu.
CANDIDATE_QUOTAS = {
    "satici_iade_garanti": {0: 31, 1: 15},
    "kargo_teslimat": {0: 29, 1: 23},
    "kullanim_tasarim_uyumluluk": {0: 24, 1: 18},
    "fiyat_deger": {0: 29, 1: 9},
    "urun_kalite_performans": {0: 4, 1: 3},
}


def normalize_for_search(value):
    value = str(value).lower().replace("ı", "i")
    value = unicodedata.normalize("NFKD", value)
    return "".join(ch for ch in value if not unicodedata.combining(ch))


def main():
    if OUTPUT_PATH.exists():
        raise FileExistsError(f"{OUTPUT_PATH} zaten var; üzerine yazmadım.")

    clean = pd.read_csv(CLEAN_PATH)
    master = pd.read_csv(MASTER_PATH)
    already_annotated = set(master["sentence"].dropna())
    remaining = clean[~clean["sentence"].isin(already_annotated)].copy()
    normalized = remaining["sentence"].fillna("").map(normalize_for_search)

    chosen_sentences = set()
    groups = []
    seed = 111

    for topic, pattern in SEARCH_RULES.items():
        matched = normalized.str.contains(pattern, regex=True, na=False)
        pool = remaining[matched & ~remaining["sentence"].isin(chosen_sentences)]
        topic_parts = []

        for sentiment, quota in CANDIDATE_QUOTAS[topic].items():
            sentiment_pool = pool[pool["sentiment"] == sentiment]
            n = min(quota, len(sentiment_pool))
            if n:
                part = sentiment_pool.sample(n=n, random_state=seed).copy()
                part["candidate_group"] = topic
                topic_parts.append(part)
                chosen_sentences.update(part["sentence"])
            seed += 1

        if topic_parts:
            groups.extend(topic_parts)

    batch = pd.concat(groups, ignore_index=True)
    batch = batch.sample(frac=1, random_state=119).reset_index(drop=True)
    batch.insert(0, "annotation_id", [f"A{i:03d}" for i in range(209, 209 + len(batch))])
    batch["topic"] = ""
    batch["urgency"] = ""
    batch = batch[["annotation_id", "sentence", "sentiment", "topic", "urgency", "candidate_group"]]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    batch.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"Aday toplamı: {len(batch)}")
    print("Aday grubu ve kaynak duygu dağılımı:")
    print(pd.crosstab(batch["candidate_group"], batch["sentiment"]).to_string())
    print(f"Dosya: {OUTPUT_PATH}")
    print("candidate_group arama kaynağıdır; nihai konu etiketi değildir.")


if __name__ == "__main__":
    main()
