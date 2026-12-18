import argparse
from pathlib import Path

import pandas as pd


ANNOTATIONS_PATH = Path("data/annotations/all_annotated_reviews.csv")
PROVENANCE_PATHS = [
    Path("data/annotations/batch_11_label_provenance.csv"),
    Path("data/annotations/batch_12_label_provenance.csv"),
]

TOPICS = [
    ("1", "fiyat_deger", "Fiyat / değer"),
    ("2", "kargo_teslimat", "Kargo / teslimat"),
    ("3", "satici_iade_garanti", "Satıcı / iade / garanti"),
    ("4", "urun_kalite_performans", "Ürün kalite / performans"),
    ("5", "kullanim_tasarim_uyumluluk", "Kullanım / tasarım / uyumluluk"),
    ("6", "diger", "Diğer"),
    ("7", "belirsiz", "Belirsiz"),
]
TOPIC_BY_KEY = {key: code for key, code, _ in TOPICS}

URGENCIES = [
    ("1", "yok", "Yok (rutin)"),
    ("2", "dusuk", "Düşük"),
    ("3", "orta", "Orta (çözüm gerekir)"),
    ("4", "yuksek", "Yüksek (güvenlik / ciddi zarar)"),
    ("5", "belirsiz", "Belirsiz"),
]
URGENCY_BY_KEY = {key: code for key, code, _ in URGENCIES}


def load_provenance():
    frames = []
    for path in PROVENANCE_PATHS:
        df = pd.read_csv(path, dtype={"annotation_id": str})
        df["independently_human_verified"] = (
            df["independently_human_verified"].astype(str).str.lower().eq("true")
        )
        frames.append((path, df))
    return frames


def save_all(annotations_df, provenance_frames):
    annotations_df.to_csv(ANNOTATIONS_PATH, index=False, encoding="utf-8-sig")
    for path, df in provenance_frames:
        df.to_csv(path, index=False, encoding="utf-8-sig")


def build_pending_queue(annotations_df, provenance_frames, topic_filter=None):
    pending_ids = []
    id_to_prov = {}
    for prov_idx, (_, df) in enumerate(provenance_frames):
        unverified = df[~df["independently_human_verified"]]
        for ann_id in unverified["annotation_id"]:
            pending_ids.append(ann_id)
            id_to_prov[ann_id] = prov_idx

    pending = annotations_df[annotations_df["annotation_id"].isin(pending_ids)].copy()
    if topic_filter:
        pending = pending[pending["topic"] == topic_filter].copy()

    return pending, id_to_prov


def prompt_choice(label_name, current_value, options, key_map):
    options_text = "  ".join(f"[{k}] {code}" for k, code, _ in options)
    print(f"\n{label_name} seçenekleri:\n  {options_text}")
    while True:
        raw = input(
            f"{label_name} için Enter=Onayla ({current_value}) | 1-{len(options)}=Değiştir | s=Atla | q=Çık: "
        ).strip().lower()
        if raw == "":
            return current_value, "ok"
        if raw in ("s", "q"):
            return None, raw
        if raw in key_map:
            return key_map[raw], "ok"
        print("Geçersiz giriş. Enter, rakam, 's' veya 'q' girin.")


def print_status(annotations_df, provenance_frames):
    total_ai = sum(len(df) for _, df in provenance_frames)
    verified_ai = sum(int(df["independently_human_verified"].sum()) for _, df in provenance_frames)
    remaining = total_ai - verified_ai
    original_human = len(annotations_df) - total_ai

    print("=== Etiket Doğrulama Durumu ===")
    print(f"Toplam yorum                 : {len(annotations_df)}")
    print(f"Başlangıç insan etiketi      : {original_human}")
    print(f"AI önerili -> insan onaylı   : {verified_ai} / {total_ai}")
    print(f"Toplam insan doğrulamalı     : {original_human + verified_ai}")
    print(f"Onay bekleyen AI önerisi     : {remaining}")

    if remaining > 0:
        pending, _ = build_pending_queue(annotations_df, provenance_frames)
        print("\nOnay bekleyenlerin önerilen konu dağılımı:")
        print(pending["topic"].value_counts().to_string())


def main():
    parser = argparse.ArgumentParser(
        description="AI önerili yorum etiketlerini terminalde tek tuşla doğrula ve düzelt."
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Sadece güncel doğrulama durumunu göster ve çık.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Bu oturumda incelenecek en fazla yorum sayısı (0 = sınırsız).",
    )
    parser.add_argument(
        "--topic",
        type=str,
        default=None,
        help="Sadece belirli bir önerilen konuya sahip yorumları getir (örn. fiyat_deger).",
    )
    parser.add_argument(
        "--topic-only",
        action="store_true",
        help="Sadece konu etiketini sor, aciliyeti mevcut öneriyle koru (daha hızlı).",
    )
    args = parser.parse_args()

    annotations_df = pd.read_csv(ANNOTATIONS_PATH, dtype={"annotation_id": str})
    provenance_frames = load_provenance()

    if args.status:
        print_status(annotations_df, provenance_frames)
        return

    pending, id_to_prov = build_pending_queue(
        annotations_df, provenance_frames, topic_filter=args.topic
    )

    if pending.empty:
        print("Seçilen filtreye uygun onay bekleyen AI önerisi kalmadı.")
        print_status(annotations_df, provenance_frames)
        return

    if args.limit > 0:
        pending = pending.head(args.limit)

    total_session = len(pending)
    reviewed = 0
    changed = 0
    skipped = 0

    print("\n=== Hızlı Etiket Doğrulama Aracı ===")
    print("Her karar anında kaydedilir; istediğin zaman 'q' ile çıkabilirsin.")
    print(f"Bu oturumda gösterilecek yorum: {total_session}\n")

    for position, (_, row) in enumerate(pending.iterrows(), start=1):
        ann_id = row["annotation_id"]
        sentiment_label = "olumlu (1)" if int(row["sentiment"]) == 1 else "olumsuz (0)"
        cur_topic = str(row["topic"])
        cur_urgency = str(row["urgency"])

        print("=" * 76)
        print(f"[{position}/{total_session}] ID: {ann_id} | Duygu: {sentiment_label}")
        print(f"Yorum:\n  {row['sentence']}")
        print(f"\nAI Önerisi -> Konu: {cur_topic} | Aciliyet: {cur_urgency}")

        new_topic, status = prompt_choice("Konu", cur_topic, TOPICS, TOPIC_BY_KEY)
        if status == "q":
            break
        if status == "s":
            skipped += 1
            print("-> Atlandı.")
            continue

        if args.topic_only:
            new_urgency = cur_urgency
        else:
            new_urgency, status = prompt_choice(
                "Aciliyet", cur_urgency, URGENCIES, URGENCY_BY_KEY
            )
            if status == "q":
                break
            if status == "s":
                skipped += 1
                print("-> Atlandı.")
                continue

        mask = annotations_df["annotation_id"] == ann_id
        was_changed = (new_topic != cur_topic) or (new_urgency != cur_urgency)
        annotations_df.loc[mask, "topic"] = new_topic
        annotations_df.loc[mask, "urgency"] = new_urgency

        prov_path, prov_df = provenance_frames[id_to_prov[ann_id]]
        prov_mask = prov_df["annotation_id"] == ann_id
        prov_df.loc[prov_mask, "independently_human_verified"] = True

        save_all(annotations_df, provenance_frames)

        reviewed += 1
        if was_changed:
            changed += 1
            print(f"-> Kaydedildi (DÜZELTİLDİ: {new_topic} / {new_urgency})")
        else:
            print(f"-> Kaydedildi (ONAYLANDI: {new_topic} / {new_urgency})")

    print("\n" + "=" * 76)
    print(
        f"Oturum özeti: {reviewed} doğrulandı ({changed} düzeltildi), {skipped} atlandı."
    )
    print_status(annotations_df, provenance_frames)


if __name__ == "__main__":
    main()
