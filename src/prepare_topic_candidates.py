import re
import unicodedata
from pathlib import Path

import pandas as pd


ANNOTATIONS_DIR = Path("data/annotations")
CLEAN_PATH = Path("data/processed/turkish_product_reviews_clean.csv")
MASTER_PATH = ANNOTATIONS_DIR / "all_annotated_reviews.csv"
OUTPUT_PATH = ANNOTATIONS_DIR / "batch_10_candidates.csv"

PRICE_TERMS = (
    r"fiyat|pahali|ucuz|indirim|butce|"
    r"fiyat performans|parasina deger|deger mi"
)

SHIPPING_TERMS = (
    r"kargo|teslim|paketleme|paket|sube|dagitim|"
    r"gecik|ulas|hasarli|eksik geldi|yanlis geldi"
)


def normalize_for_search(value):
    value = str(value).lower().replace("ı", "i")
    value = unicodedata.normalize("NFKD", value)
    return "".join(
        char for char in value
        if not unicodedata.combining(char)
    )


def take_sample(frame, group_name, sample_size, random_state):
    if frame.empty:
        sample = frame.copy()
    else:
        sample = frame.sample(
            n=min(sample_size, len(frame)),
            random_state=random_state,
        ).copy()

    sample["candidate_group"] = group_name
    return sample


def main():
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} zaten var. Üzerine yazmamak için durdum."
        )

    clean = pd.read_csv(CLEAN_PATH)
    annotated = pd.read_csv(
        MASTER_PATH,
        dtype={"annotation_id": str},
    )

    already_seen = set(annotated["sentence"].dropna())

    # Daha önce oluşturulmuş aday dosyalarını da tekrar taramayalım.
    candidate_files = ANNOTATIONS_DIR.glob("batch_*_candidates.csv")
    for candidate_path in candidate_files:
        if candidate_path == OUTPUT_PATH:
            continue

        old_candidates = pd.read_csv(candidate_path)
        if "sentence" in old_candidates.columns:
            already_seen.update(old_candidates["sentence"].dropna())

    remaining = clean[~clean["sentence"].isin(already_seen)].copy()
    searchable_text = remaining["sentence"].fillna("").map(normalize_for_search)

    price_mask = searchable_text.str.contains(
        PRICE_TERMS,
        regex=True,
        na=False,
    )
    shipping_mask = searchable_text.str.contains(
        SHIPPING_TERMS,
        regex=True,
        na=False,
    )

    price_candidates = remaining[price_mask]
    price_batch = take_sample(
        price_candidates,
        "fiyat_arama",
        sample_size=30,
        random_state=101,
    )

    selected_sentences = set(price_batch["sentence"])

    # Fiyat grubunda seçilen bir yorumu kargo grubunda tekrar seçme.
    shipping_candidates = remaining[
        shipping_mask & ~remaining["sentence"].isin(selected_sentences)
    ]
    shipping_batch = take_sample(
        shipping_candidates,
        "kargo_arama",
        sample_size=30,
        random_state=102,
    )

    selected_sentences.update(shipping_batch["sentence"])

    # Anahtar kelime aramalarının dışında kalan yorumlardan keşif örnekleri al.
    matched_any_search = price_mask | shipping_mask
    exploration_candidates = remaining[
        ~matched_any_search
        & ~remaining["sentence"].isin(selected_sentences)
    ]
    exploration_batch = take_sample(
        exploration_candidates,
        "rastgele_kesif",
        sample_size=20,
        random_state=103,
    )

    batch = pd.concat(
        [price_batch, shipping_batch, exploration_batch],
        ignore_index=True,
    )

    batch = batch.sample(frac=1, random_state=104).reset_index(drop=True)
    batch.insert(
        0,
        "annotation_id",
        [f"A{i:03d}" for i in range(129, 129 + len(batch))],
    )

    batch["topic"] = ""
    batch["urgency"] = ""

    # Aday grubu, yalnızca bu geçici dosyada inceleme ipucu olarak tutuluyor.
    columns = [
        "annotation_id",
        "sentence",
        "sentiment",
        "topic",
        "urgency",
        "candidate_group",
    ]
    batch = batch[columns]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    batch.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"Fiyat adayı: {len(price_batch)}")
    print(f"Kargo adayı: {len(shipping_batch)}")
    print(f"Rastgele keşif adayı: {len(exploration_batch)}")
    print(f"Toplam aday: {len(batch)}")
    print(f"Dosya kaydedildi: {OUTPUT_PATH}")
    print("Bu dosyada konu ve aciliyet etiketleri bilerek boş bırakıldı.")


if __name__ == "__main__":
    main()