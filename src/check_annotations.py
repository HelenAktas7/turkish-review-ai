from pathlib import Path

import pandas as pd


PILOT_PATH = Path("data/annotations/all_annotated_reviews.csv")

ALLOWED_TOPICS = {
    "kargo_teslimat",
    "urun_kalite_performans",
    "fiyat_deger",
    "kullanim_tasarim_uyumluluk",
    "satici_iade_garanti",
    "diger",
    "belirsiz",
}

ALLOWED_URGENCIES = {
    "yok",
    "dusuk",
    "orta",
    "yuksek",
    "belirsiz",
}


def main():
    df = pd.read_csv(PILOT_PATH)

    print(f"Okunan yorum sayısı: {len(df)}")
    print(f"Boş konu etiketi: {df['topic'].isna().sum()}")
    print(f"Boş aciliyet etiketi: {df['urgency'].isna().sum()}")

    invalid_topics = sorted(set(df["topic"].dropna()) - ALLOWED_TOPICS)
    invalid_urgencies = sorted(set(df["urgency"].dropna()) - ALLOWED_URGENCIES)

    print(f"Kurallar dışındaki konu etiketleri: {invalid_topics}")
    print(f"Kurallar dışındaki aciliyet etiketleri: {invalid_urgencies}")

    print("\nKonu dağılımı:")
    print(df["topic"].value_counts(dropna=False))

    print("\nAciliyet dağılımı:")
    print(df["urgency"].value_counts(dropna=False))


if __name__ == "__main__":
    main()