from pathlib import Path

import joblib
import numpy as np


MODEL_PATH = Path("models/sentiment_model.joblib")


def main():
    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    threshold = artifact["threshold"]

    review = input("İncelenecek yorumu yaz: ").strip()

    if not review:
        print("Yorum boş olamaz.")
        return

    # Bu modelde sınıf 0 olumsuz, sınıf 1 olumlu
    negative_column = list(model.classes_).index(0)
    negative_score = model.predict_proba([review])[0, negative_column]

    if negative_score >= threshold:
        prediction = "olumsuz"
    else:
        prediction = "olumlu"

    print(f"\nTahmin: {prediction}")
    print(f"Olumsuzluk puanı: {negative_score:.3f}")
    print(f"Karar eşiği: {threshold:.2f}")

    # Modelin kullandığı kelime ve iki kelimelik ifadeleri al
    vectorizer = model.named_steps["tfidfvectorizer"]
    classifier = model.named_steps["logisticregression"]

    text_numbers = vectorizer.transform([review]).toarray()[0]
    feature_names = vectorizer.get_feature_names_out()
    weights = classifier.coef_[0]

    # Pozitif katkı olumlu, negatif katkı olumsuz yönündedir
    contributions = text_numbers * weights
    active_features = np.flatnonzero(text_numbers)

    toward_negative = active_features[
        np.argsort(contributions[active_features])[:5]
    ]
    toward_positive = active_features[
        np.argsort(contributions[active_features])[-5:][::-1]
    ]

    print("\nOlumsuz tahmini destekleyen ifadeler:")
    for index in toward_negative:
        print(f"- {feature_names[index]}")

    print("\nOlumlu tahmini destekleyen ifadeler:")
    for index in toward_positive:
        print(f"- {feature_names[index]}")


if __name__ == "__main__":
    main()