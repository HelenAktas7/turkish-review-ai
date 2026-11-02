from pathlib import Path

import pandas as pd


RAW_PATH = Path("data/raw/turkish_product_reviews.csv")
CLEAN_PATH = Path("data/processed/turkish_product_reviews_clean.csv")


def main():
    df = pd.read_csv(RAW_PATH)
    original_row_count = len(df)

    missing_text_count = df["sentence"].isna().sum()
    df = df.dropna(subset=["sentence"]).copy()

    df["sentence"] = df["sentence"].str.strip()
    empty_text_count = df["sentence"].eq("").sum()
    df = df[df["sentence"].ne("")].copy()

    labels_per_text = df.groupby("sentence")["sentiment"].nunique()
    conflicting_texts = labels_per_text[labels_per_text > 1].index
    conflicting_row_count = df["sentence"].isin(conflicting_texts).sum()
    df = df[~df["sentence"].isin(conflicting_texts)].copy()

    duplicate_row_count = df.duplicated(subset=["sentence"]).sum()
    df = df.drop_duplicates(subset=["sentence"], keep="first").copy()

    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)

    print(f"Başlangıçtaki satır sayısı: {original_row_count}")
    print(f"Boş metin nedeniyle çıkarılan satır: {missing_text_count + empty_text_count}")
    print(f"Çelişkili etiket nedeniyle çıkarılan satır: {conflicting_row_count}")
    print(f"Aynı yorumun tekrarlarından çıkarılan satır: {duplicate_row_count}")
    print(f"Temiz veri satır sayısı: {len(df)}")

    print("\nTemiz veri etiket dağılımı:")
    print(df["sentiment"].value_counts().rename(index={0: "olumsuz", 1: "olumlu"}))

    print(f"\nTemiz veri kaydedildi: {CLEAN_PATH}")


if __name__ == "__main__":
    main()