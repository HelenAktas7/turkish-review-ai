from pathlib import Path
import unicodedata
import pandas as pd


CLEAN_PATH = Path("data/processed/turkish_product_reviews_clean.csv")
ANNOTATED_PATH = Path("data/annotations/all_annotated_reviews.csv")

def normalize_for_search(value):
    value = str(value).lower().replace("ı", "i")
    value = unicodedata.normalize("NFKD", value)
    return "".join(
        character
        for character in value
        if not unicodedata.combining(character)
    )
def show_candidates(title, candidates):
    print(f"\n{title}")
    print(f"Aday sayısı: {len(candidates)}")

    sample = candidates.sample(
    n=min(20, len(candidates)),
    random_state=63,
)

    for _, row in sample.iterrows():
        print(f"\nDuygu etiketi: {row['sentiment']}")
        print(f"Yorum: {row['sentence'][:500]}")


def main():
    clean = pd.read_csv(CLEAN_PATH)
    annotated = pd.read_csv(ANNOTATED_PATH)

    already_labeled = set(annotated["sentence"].dropna())
    remaining = clean[~clean["sentence"].isin(already_labeled)].copy()

    text = remaining["sentence"].fillna("").map(normalize_for_search)

    seller_terms = (
    r"iade.{0,50}(?:edemedim|redded|kabul|almad|suresi|yasal|geri)|"
    r"garanti.{0,50}(?:sorun|redd|servis|bozuk|gonder)|"
    r"(?:satici|magaza|hepsiburada).{0,60}"
    r"(?:yanlis|eksik|sorun|iade|cevap|ilgilen)|"
    r"(?:yanlis|eksik) urun.{0,40}(?:gonder|geldi|teslim)"
)

    safety_terms = (
    r"(?:sarj|telefon|cihaz|makine|makina|urun|batarya|pil)"
    r".{0,40}(?:patladi|alev aldi|yanik koku|eridi)|"
    r"(?:elektrik carp(ti)?|yangin cikti|yanik olustu)"
)
    seller_candidates = remaining[
        text.str.contains(seller_terms, regex=True, na=False)
    ]
    safety_candidates = remaining[
        text.str.contains(safety_terms, regex=True, na=False)
    ]

    show_candidates("Satıcı / iade / garanti adayı yorumlar", seller_candidates)
    show_candidates("Güvenlik riski adayı yorumlar", safety_candidates)


if __name__ == "__main__":
    main()