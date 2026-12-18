from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC


TRAIN_PATH = Path("data/processed/topic_splits/train.csv")
VALIDATION_PATH = Path("data/processed/topic_splits/validation.csv")

MODEL_TOPICS = [
    "fiyat_deger",
    "kargo_teslimat",
    "kullanim_tasarim_uyumluluk",
    "satici_iade_garanti",
    "urun_kalite_performans",
]


def normalize_turkish(text: str) -> str:
    value = str(text).replace("İ", "i").replace("I", "ı").lower()
    value = value.replace("ı", "i")
    return "".join(
        ch
        for ch in unicodedata.normalize("NFKD", value)
        if not unicodedata.combining(ch)
    )


def build_candidates():
    word_baseline = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=50_000,
        sublinear_tf=True,
    )

    word_and_char = FeatureUnion(
        [
            (
                "words",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=50_000,
                    sublinear_tf=True,
                ),
            ),
            (
                "chars",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=80_000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )

    word_and_char_norm = FeatureUnion(
        [
            (
                "words",
                TfidfVectorizer(
                    preprocessor=normalize_turkish,
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=50_000,
                    sublinear_tf=True,
                ),
            ),
            (
                "chars",
                TfidfVectorizer(
                    preprocessor=normalize_turkish,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=80_000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )

    return [
        (
            "1. Baseline: Kelime TF-IDF (min_df=2) + LogReg",
            make_pipeline(
                word_baseline,
                LogisticRegression(class_weight="balanced", max_iter=500),
            ),
        ),
        (
            "2. Kelime+Karakter TF-IDF + LogReg (C=1.0)",
            make_pipeline(
                clone(word_and_char),
                LogisticRegression(class_weight="balanced", C=1.0, max_iter=500),
            ),
        ),
        (
            "3. Kelime+Karakter TF-IDF + LogReg (C=3.0)",
            make_pipeline(
                clone(word_and_char),
                LogisticRegression(class_weight="balanced", C=3.0, max_iter=500),
            ),
        ),
        (
            "4. Kelime+Karakter TF-IDF + LinearSVC (C=1.0)",
            make_pipeline(
                clone(word_and_char),
                LinearSVC(class_weight="balanced", C=1.0, random_state=42),
            ),
        ),
        (
            "5. TR-Norm Kelime+Karakter + LinearSVC (C=1.0)",
            make_pipeline(
                clone(word_and_char_norm),
                LinearSVC(class_weight="balanced", C=1.0, random_state=42),
            ),
        ),
        (
            "6. TR-Norm Kelime+Karakter + LogReg (C=3.0)",
            make_pipeline(
                clone(word_and_char_norm),
                LogisticRegression(class_weight="balanced", C=3.0, max_iter=500),
            ),
        ),
        (
            "7. TR-Norm Kelime+Karakter + ComplementNB",
            make_pipeline(
                clone(word_and_char_norm),
                ComplementNB(alpha=0.5),
            ),
        ),
    ]


def evaluate_human_cv(model_template, train_df):
    """5-fold CV evaluated strictly on human-labeled rows inside train_df.

    AI-proposed rows are added to every training fold only (never evaluated).
    """
    human_df = train_df[train_df["label_source"] == "human_labeled"].reset_index(
        drop=True
    )
    ai_df = train_df[train_df["label_source"] != "human_labeled"].reset_index(
        drop=True
    )

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.empty(len(human_df), dtype=object)

    for tr_idx, va_idx in splitter.split(human_df["sentence"], human_df["topic"]):
        fold_train = pd.concat(
            [human_df.iloc[tr_idx], ai_df], ignore_index=True
        )
        fold_val = human_df.iloc[va_idx]
        model = clone(model_template)
        model.fit(fold_train["sentence"], fold_train["topic"])
        oof_preds[va_idx] = model.predict(fold_val["sentence"])

    macro_f1 = f1_score(
        human_df["topic"],
        oof_preds,
        labels=MODEL_TOPICS,
        average="macro",
        zero_division=0,
    )
    acc = accuracy_score(human_df["topic"], oof_preds)
    return macro_f1, acc


def main():
    train_df = pd.read_csv(TRAIN_PATH, dtype={"annotation_id": str})
    val_df = pd.read_csv(VALIDATION_PATH, dtype={"annotation_id": str})

    if val_df["label_source"].ne("human_labeled").any():
        raise ValueError("Doğrulama kümesinde insan dışı etiket kaynağı var.")

    print(
        f"Eğitim: {len(train_df)} "
        f"({train_df['label_source'].eq('human_labeled').sum()} insan + "
        f"{train_df['label_source'].ne('human_labeled').sum()} AI)"
    )
    print(f"Sabit Doğrulama (insan): {len(val_df)}\n")

    header = (
        f"{'Model':<48} | {'CV-5 F1':>7} | {'CV-5 Acc':>8} | "
        f"{'Val F1':>6} | {'Val Acc':>7}"
    )
    print(header)
    print("-" * len(header))

    results = []
    for name, pipeline in build_candidates():
        cv_f1, cv_acc = evaluate_human_cv(pipeline, train_df)

        fitted = clone(pipeline)
        fitted.fit(train_df["sentence"], train_df["topic"])
        val_preds = fitted.predict(val_df["sentence"])
        val_f1 = f1_score(
            val_df["topic"],
            val_preds,
            labels=MODEL_TOPICS,
            average="macro",
            zero_division=0,
        )
        val_acc = accuracy_score(val_df["topic"], val_preds)

        results.append((name, cv_f1, cv_acc, val_f1, val_acc, val_preds))
        print(
            f"{name:<48} | {cv_f1:>7.3f} | {cv_acc:>8.3f} | "
            f"{val_f1:>6.3f} | {val_acc:>7.3f}"
        )

    best = max(results, key=lambda item: (item[1], item[3]))
    print(f"\nCV-5 Macro F1'e göre en iyi aday: {best[0]}")
    print("Bu adayın sabit doğrulama kümesindeki hataları:")
    best_preds = best[5]
    errors = 0
    for idx, (_, row) in enumerate(val_df.iterrows()):
        if best_preds[idx] != row["topic"]:
            errors += 1
            print(
                f"- [{row['annotation_id']}] Gerçek: {row['topic']} "
                f"| Tahmin: {best_preds[idx]}"
            )
            print(f"  Yorum: {row['sentence']}")
    print(f"Toplam hata: {errors} / {len(val_df)}")


if __name__ == "__main__":
    main()
