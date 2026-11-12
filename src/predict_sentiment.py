from pathlib import Path

import joblib


MODEL_PATH = Path("models/sentiment_model.joblib")


def main():
    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    threshold = artifact["threshold"]

    review = input("Analiz edilecek yorumu yaz: ").strip()

    if not review:
        print("Yorum boş olamaz.")
        return

    negative_column = list(model.classes_).index(0)
    negative_score = model.predict_proba([review])[0, negative_column]

    if negative_score >= threshold:
        prediction = "olumsuz"
    else:
        prediction = "olumlu"

    print(f"\nTahmin: {prediction}")
    print(f"Olumsuzluk puanı: {negative_score:.3f}")
    print(f"Karar eşiği: {threshold:.2f}")


if __name__ == "__main__":
    main()