from collections import Counter
from pathlib import Path

from datasets import load_dataset


DATASET_ID = "fthbrmnby/turkish_product_reviews"


def main():
    print("Veri seti Hugging Face'ten yükleniyor...")
    dataset = load_dataset(DATASET_ID, split="train")

    print(f"Toplam satır: {len(dataset)}")
    print(f"Sütunlar: {dataset.column_names}")
    print(f"İlk örnek: {dataset[0]}")

    label_names = dataset.features["sentiment"].names
    label_counts = Counter(dataset["sentiment"])

    print("Etiket dağılımı:")
    for label_id, count in sorted(label_counts.items()):
        print(f"  {label_id} ({label_names[label_id]}): {count}")

    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "turkish_product_reviews.csv"
    dataset.to_csv(str(output_path), index=False)

    print(f"CSV kaydedildi: {output_path}")


if __name__ == "__main__":
    main()
