import argparse
from pathlib import Path
import re

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer


SENTIMENT_MODEL_PATH = Path("models/sentiment_model.joblib")
TOPIC_MODEL_PATH = Path("models/topic_model.joblib")
URGENCY_MODEL_PATH = Path("models/urgency_model.joblib")

TOPIC_LABELS_TR = {
    "fiyat_deger": "Fiyat / Değer",
    "kargo_teslimat": "Kargo / Teslimat",
    "satici_iade_garanti": "Satıcı / İade / Garanti",
    "urun_deneyimi": "Ürün Deneyimi (Kalite & Kullanım)",
}

SAFETY_PATTERN = re.compile(
    r"elektrik\s*çarp|elektrik\s*carp|kıvılcım|kivilcim|alev\s*ald|duman\s*çık|duman\s*cik|"
    r"yanık|yanik|yaraland|kısa\s*devre|kisa\s*devre|zehirlen",
    re.IGNORECASE,
)


class ReviewAnalyzer:
    def __init__(self):
        sent_artifact = joblib.load(SENTIMENT_MODEL_PATH)
        self.sentiment_model = sent_artifact["model"]
        self.sentiment_threshold = sent_artifact["threshold"]
        self.sentiment_mixed_threshold = sent_artifact.get("mixed_threshold", 0.50)

        topic_artifact = joblib.load(TOPIC_MODEL_PATH)
        self.topic_tfidf = topic_artifact["tfidf"]
        self.topic_clf = topic_artifact["classifier"]
        self.topic_emb_weight = topic_artifact["emb_weight"]

        urgency_artifact = joblib.load(URGENCY_MODEL_PATH)
        self.urgency_tfidf = urgency_artifact["tfidf"]
        self.urgency_clf = urgency_artifact["classifier"]
        self.urgency_emb_weight = urgency_artifact["emb_weight"]
        self.urgent_threshold = urgency_artifact.get("urgent_threshold", 0.50)
        self.watch_threshold = urgency_artifact.get("watch_threshold", 0.30)

        # Konu ve aciliyet modelleri aynı E5 encoder'ı paylaşır.
        self.encoder = SentenceTransformer(topic_artifact["encoder_name"])

    def _extract_sentiment_keywords(self, review: str, is_negative_side: bool):
        clf = self.sentiment_model.named_steps["logisticregression"]
        weights = clf.coef_[0]

        if "featureunion" in self.sentiment_model.named_steps:
            union = self.sentiment_model.named_steps["featureunion"]
            word_vec = dict(union.transformer_list)["words"]
            names = word_vec.get_feature_names_out()
            vec = word_vec.transform([review]).toarray()[0]
            weights = weights[: len(names)]
        else:
            word_vec = self.sentiment_model.named_steps["tfidfvectorizer"]
            names = word_vec.get_feature_names_out()
            vec = word_vec.transform([review]).toarray()[0]

        contrib = vec * weights
        active = np.flatnonzero(vec)
        if len(active) == 0:
            return []

        if is_negative_side:
            top_idx = active[np.argsort(contrib[active])[:3]]
        else:
            top_idx = active[np.argsort(contrib[active])[-3:][::-1]]
        return [str(names[i]) for i in top_idx]

    def analyze(self, review: str) -> dict:
        # 1. Duygu
        neg_col = list(self.sentiment_model.classes_).index(0)
        neg_score = float(self.sentiment_model.predict_proba([review])[0, neg_col])
        if neg_score >= self.sentiment_threshold:
            sentiment = "OLUMSUZ"
        elif neg_score >= self.sentiment_mixed_threshold:
            sentiment = "KARIŞIK / OLUMSUZ EĞİLİMLİ"
        else:
            sentiment = "OLUMLU"

        keywords = self._extract_sentiment_keywords(
            review, is_negative_side=(neg_score >= self.sentiment_mixed_threshold)
        )

        # Ortak E5 embedding (hem konu hem aciliyet için tek kez hesaplanır)
        emb = self.encoder.encode(
            [f"query: {review}"],
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        # 2. Konu
        X_topic = hstack(
            [
                self.topic_tfidf.transform([review]),
                csr_matrix(emb * self.topic_emb_weight),
            ]
        )
        topic_probs = self.topic_clf.predict_proba(X_topic)[0]
        topic_classes = list(self.topic_clf.classes_)
        order = np.argsort(topic_probs)[::-1]
        ranked_topics = [(topic_classes[i], float(topic_probs[i])) for i in order]

        # 3. Aciliyet
        X_urgency = hstack(
            [
                self.urgency_tfidf.transform([review]),
                csr_matrix(emb * self.urgency_emb_weight),
            ]
        )
        urg_col = list(self.urgency_clf.classes_).index("mudahale_gerekli")
        urgent_score = float(self.urgency_clf.predict_proba(X_urgency)[0, urg_col])
        safety_hit = bool(SAFETY_PATTERN.search(review))

        if safety_hit:
            urgency_label = "YÜKSEK (GÜVENLİK RİSKİ SİNYALİ)"
        elif urgent_score >= self.urgent_threshold:
            urgency_label = "MÜDAHALE GEREKLİ (ORTA / YÜKSEK)"
        elif urgent_score >= self.watch_threshold:
            urgency_label = "DÜŞÜK (İZLEME / KÜÇÜK SORUN)"
        else:
            urgency_label = "YOK (RUTİN)"

        return {
            "sentiment": sentiment,
            "negative_score": neg_score,
            "sentiment_threshold": self.sentiment_threshold,
            "sentiment_mixed_threshold": self.sentiment_mixed_threshold,
            "sentiment_keywords": keywords,
            "topic": ranked_topics[0][0],
            "topic_confidence": ranked_topics[0][1],
            "topic_scores": ranked_topics,
            "urgency": urgency_label,
            "urgent_score": urgent_score,
            "safety_hit": safety_hit,
        }


def print_result(review: str, result: dict):
    print("\n" + "=" * 74)
    print(f"Yorum   : {review}")
    print("-" * 74)
    print(
        f"Duygu   : {result['sentiment']} "
        f"(olumsuzluk puanı: {result['negative_score']:.3f} | "
        f"karışık >= {result['sentiment_mixed_threshold']:.2f}, "
        f"olumsuz >= {result['sentiment_threshold']:.2f})"
    )
    if result["sentiment_keywords"]:
        print(f"Etkili  : {', '.join(result['sentiment_keywords'])}")

    main_code = result["topic"]
    main_name = TOPIC_LABELS_TR.get(main_code, main_code)
    print(f"Konu    : {main_name} [{main_code}] (%{result['topic_confidence'] * 100:.1f})")

    second_code, second_prob = result["topic_scores"][1]
    if second_prob >= 0.25:
        second_name = TOPIC_LABELS_TR.get(second_code, second_code)
        print(
            f"Not     : İkincil konu sinyali güçlü -> "
            f"{second_name} (%{second_prob * 100:.1f})"
        )

    print(
        f"Aciliyet: {result['urgency']} "
        f"(müdahale olasılığı: %{result['urgent_score'] * 100:.1f})"
    )

    print("\nKonu olasılıkları:")
    for code, prob in result["topic_scores"]:
        bar = "#" * int(round(prob * 25))
        print(f"  {code:<22} %{prob * 100:5.1f}  {bar}")
    print("=" * 74)


def main():
    parser = argparse.ArgumentParser(
        description="Türkçe müşteri yorumunu duygu, konu ve aciliyet açısından analiz et."
    )
    parser.add_argument(
        "reviews",
        nargs="*",
        help="Analiz edilecek bir veya daha fazla yorum (boş bırakılırsa etkileşimli mod açılır).",
    )
    args = parser.parse_args()

    print("Modeller yükleniyor (duygu + konu + aciliyet)...")
    analyzer = ReviewAnalyzer()

    if args.reviews:
        for text in args.reviews:
            cleaned = text.strip()
            if cleaned:
                print_result(cleaned, analyzer.analyze(cleaned))
        return

    print("Hazır! Analiz etmek istediğin yorumu yaz (çıkmak için 'q' veya boş satır).\n")
    while True:
        review = input("Yorum > ").strip()
        if not review or review.lower() == "q":
            print("Çıkış yapıldı.")
            break
        print_result(review, analyzer.analyze(review))


if __name__ == "__main__":
    main()
