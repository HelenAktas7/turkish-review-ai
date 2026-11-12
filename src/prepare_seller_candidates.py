import re
import unicodedata
from pathlib import Path

import pandas as pd


CLEAN_PATH = Path("data/processed/turkish_product_reviews_clean.csv")
ANNOTATED_PATH = Path("data/annotations/all_annotated_reviews.csv")
OUTPUT_PATH = Path("data/annotations/batch_09_candidates.csv")

SELLER_TERMS = (
    r"(?:iade|degisim).{0,50}"
    r"(?:edemedim|redded|kabul etmedi|almadi|yapmadi)|"
    r"(?:garanti|servis).{0,50}"
    r"(?:redded|kabul etmedi|cozmedi|yapmadi|ilgilenmedi)|"
    r"(?:satici|magaza).{0,60}"
    r"(?:yanlis|eksik|cevap vermedi|ilgilenmedi|geri donmedi)|"
    r"para iadesi.{0,40}(?:yapilmadi|yatmadi|gelmedi)"
)


def normalize_for_search(value):
    value = str(value).lower().replace("ı", "i")
    value = unicodedata.normalize("NFKD", value)
    return "".join(
        char for char in value
        if not unicodedata.combining(char)
    )


def main():
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} zaten var. Önce dosyayı kontrol et."
        )

    clean = pd.read_csv(CLEAN_PATH)
    annotated = pd.read_csv(ANNOTATED_PATH)

    already_labeled = set(annotated["sentence"].dropna())
    remaining = clean[~clean["sentence"].isin(already_labeled)].copy()

    searchable_text = remaining["sentence"].fillna("").map(normalize_for_search)
    candidates = remaining[
        searchable_text.str.contains(SELLER_TERMS, regex=True, na=False)
    ]

    batch = candidates.sample(
    n=min(20, len(candidates)),
    random_state=90,
    ).reset_index(drop=True)

    batch.insert(
    0,
    "annotation_id",
    [f"A{i:03d}" for i in range(109, 109 + len(batch))],
    )
    batch["topic"] = ""
    batch["urgency"] = ""

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    batch.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"Bulunan aday sayısı: {len(candidates)}")
    print(f"İncelemek için seçilen yorum: {len(batch)}")
    print(f"Dosya: {OUTPUT_PATH}")
    print("Bu dosyadaki yorumlar henüz ana etiket dosyasına eklenmedi.")


if __name__ == "__main__":
    main()