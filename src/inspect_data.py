from pathlib import Path

import pandas as pd


DATA_PATH = Path("data/raw/turkish_product_reviews.csv")


def main():
    df = pd.read_csv(DATA_PATH)

    print(f"Satır ve sütun sayısı: {df.shape}")
    print(f"Sütun adları: {df.columns.tolist()}")

    print("\nBoş değer sayıları:")
    print(df.isna().sum())

    blank_text_count = df["sentence"].fillna("").str.strip().eq("").sum()
    duplicate_count = df.duplicated(subset=["sentence"]).sum()
    conflicting_label_count = (
        df.groupby("sentence")["sentiment"].nunique().gt(1).sum()
    )

    print(f"\nBoş yorum sayısı: {blank_text_count}")
    print(f"Tekrar eden yorum satırı sayısı: {duplicate_count}")
    print(f"Farklı etiket almış aynı yorum sayısı: {conflicting_label_count}")

    print("\nEtiket dağılımı:")
    print(df["sentiment"].value_counts().rename(index={0: "olumsuz", 1: "olumlu"}))

    print("\nYorum uzunluğu (karakter):")
    text_lengths = df["sentence"].fillna("").str.len()
    print(text_lengths.describe(percentiles=[0.5, 0.9, 0.99]))

    for label, name in [(0, "Olumsuz"), (1, "Olumlu")]:
        print(f"\n{name} yorumlardan örnekler:")
        examples = df.loc[df["sentiment"] == label, "sentence"].sample(
            n=5, random_state=42
        )
        for example in examples:
            print(f"- {example}")


if __name__ == "__main__":
    main()