from pathlib import Path

import pandas as pd


BATCH_PATH = Path("data/annotations/batch_07_reviews.csv")

LABELS = {
    "A069": ("satici_iade_garanti", "yok"),
    "A070": ("urun_kalite_performans", "yok"),
    "A071": ("kullanim_tasarim_uyumluluk", "yok"),
    "A072": ("urun_kalite_performans", "dusuk"),
    "A073": ("urun_kalite_performans", "dusuk"),
    "A074": ("urun_kalite_performans", "yok"),
    "A075": ("urun_kalite_performans", "yok"),
    "A076": ("belirsiz", "yok"),
    "A077": ("urun_kalite_performans", "yok"),
    "A078": ("urun_kalite_performans", "yuksek"),
    "A079": ("kullanim_tasarim_uyumluluk", "dusuk"),
    "A080": ("urun_kalite_performans", "yok"),
    "A081": ("urun_kalite_performans", "orta"),
    "A082": ("urun_kalite_performans", "dusuk"),
    "A083": ("urun_kalite_performans", "yuksek"),
    "A084": ("kullanim_tasarim_uyumluluk", "dusuk"),
    "A085": ("urun_kalite_performans", "yok"),
    "A086": ("kargo_teslimat", "yok"),
    "A087": ("urun_kalite_performans", "dusuk"),
    "A088": ("fiyat_deger", "yok"),
}


def main():
    df = pd.read_csv(BATCH_PATH, dtype={"annotation_id": str})

    if len(df) != 20 or set(df["annotation_id"]) != set(LABELS):
        raise ValueError("Dosyada beklenen A069–A088 yorumları bulunamadı.")

    df["topic"] = df["annotation_id"].map(
        lambda annotation_id: LABELS[annotation_id][0]
    )
    df["urgency"] = df["annotation_id"].map(
        lambda annotation_id: LABELS[annotation_id][1]
    )

    df.to_csv(BATCH_PATH, index=False, encoding="utf-8-sig")
    print(f"{len(df)} yorum etiketlendi: {BATCH_PATH}")


if __name__ == "__main__":
    main()