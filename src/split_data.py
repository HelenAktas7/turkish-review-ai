from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


CLEAN_PATH = Path("data/processed/turkish_product_reviews_clean.csv")
OUTPUT_DIR = Path("data/processed/splits")


def print_split_summary(name, data):
    print(f"\n{name}: {len(data)} satır")

    label_counts = data["sentiment"].value_counts().sort_index()
    label_percentages = (
        data["sentiment"]
        .value_counts(normalize=True)
        .sort_index()
        .mul(100)
    )

    for label_id, count in label_counts.items():
        label_name = "olumsuz" if label_id == 0 else "olumlu"
        percentage = label_percentages[label_id]
        print(f"  {label_name}: {count} (%{percentage:.2f})")


def main():
    df = pd.read_csv(CLEAN_PATH)

    train_df, remaining_df = train_test_split(
        df,
        test_size=0.30,
        random_state=42,
        stratify=df["sentiment"],
    )

    validation_df, test_df = train_test_split(
        remaining_df,
        test_size=0.50,
        random_state=42,
        stratify=remaining_df["sentiment"],
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
    validation_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

    print_split_summary("Eğitim", train_df)
    print_split_summary("Doğrulama", validation_df)
    print_split_summary("Test", test_df)

    print(f"\nBölünmüş dosyalar kaydedildi: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()