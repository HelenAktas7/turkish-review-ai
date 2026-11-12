from pathlib import Path

import pandas as pd


CANDIDATES_PATH = Path("data/annotations/batch_10_candidates.csv")
OUTPUT_PATH = Path("data/annotations/batch_10_reviews.csv")

SELECTED_IDS = {
    "A129",
    "A134",
    "A136",
    "A148",
    "A171",
    "A175",
}


def main():
    if OUTPUT_PATH.exists():
        raise FileExistsError(f"{OUTPUT_PATH} zaten var.")

    candidates = pd.read_csv(
        CANDIDATES_PATH,
        dtype={"annotation_id": str},
    )

    selected = candidates[
        candidates["annotation_id"].isin(SELECTED_IDS)
    ].copy()

    missing_ids = SELECTED_IDS - set(selected["annotation_id"])
    if missing_ids:
        raise ValueError(f"Aday dosyasında bulunamayan ID'ler: {sorted(missing_ids)}")

    # candidate_group arama yöntemini anlatıyor; nihai etiket dosyasına almıyoruz.
    selected = selected[
        ["annotation_id", "sentence", "sentiment"]
    ].copy()

    selected["topic"] = "kargo_teslimat"
    selected["urgency"] = "yok"

    selected = selected[
        ["annotation_id", "sentence", "sentiment", "topic", "urgency"]
    ]

    selected.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"Seçilen yorum sayısı: {len(selected)}")
    print(f"Dosya kaydedildi: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()