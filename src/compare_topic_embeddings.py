import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC


TRAIN_PATH = Path("data/processed/topic_splits/train.csv")
VALIDATION_PATH = Path("data/processed/topic_splits/validation.csv")
MODEL_NAME = "intfloat/multilingual-e5-small"

MODEL_TOPICS_5 = [
    "fiyat_deger",
    "kargo_teslimat",
    "kullanim_tasarim_uyumluluk",
    "satici_iade_garanti",
    "urun_kalite_performans",
]

MODEL_TOPICS_4 = [
    "fiyat_deger",
    "kargo_teslimat",
    "satici_iade_garanti",
    "urun_deneyimi",
]

TOPIC_MAP_4 = {
    "fiyat_deger": "fiyat_deger",
    "kargo_teslimat": "kargo_teslimat",
    "satici_iade_garanti": "satici_iade_garanti",
    "urun_kalite_performans": "urun_deneyimi",
    "kullanim_tasarim_uyumluluk": "urun_deneyimi",
}

TOPIC_DESCRIPTIONS = {
    "fiyat_deger": "Ürünün fiyatı, pahalı veya ucuz olması, indirim, fiyat performans ve fiyatına değip değmemesi.",
    "kargo_teslimat": "Kargonun geç, hızlı, eksik veya hasarlı ulaşması, paketleme ve teslimat süreci.",
    "kullanim_tasarim_uyumluluk": "Kurulum, kullanım kolaylığı, tasarım, boyut, ölçü, beden uyumu veya başka bir ürünle uyumluluk.",
    "satici_iade_garanti": "Satıcı ilgisi, mağaza iletişimi, garanti, yetkili servis, değişim veya para iadesi süreci.",
    "urun_kalite_performans": "Ürünün kalitesi, dayanıklılığı, malzeme sağlamlığı, çalışması veya beklenen performansı vermesi.",
    "urun_deneyimi": "Ürünün kalitesi, dayanıklılığı, performansı, çalışması, kurulumu, kullanımı, tasarımı ve uyumluluğu.",
}

MODEL_TOPICS = MODEL_TOPICS_5


def encode_e5(encoder: SentenceTransformer, texts, prefix: str = "query: "):
    prefixed = [f"{prefix}{t}" for t in texts]
    return encoder.encode(
        prefixed,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def evaluate_zero_shot(encoder, human_train_df, human_train_emb, val_df, val_emb):
    desc_texts = [TOPIC_DESCRIPTIONS[t] for t in MODEL_TOPICS]
    desc_emb = encode_e5(encoder, desc_texts, prefix="passage: ")

    cv_sims = human_train_emb @ desc_emb.T
    cv_preds = [MODEL_TOPICS[i] for i in np.argmax(cv_sims, axis=1)]
    cv_f1 = f1_score(
        human_train_df["topic"], cv_preds, labels=MODEL_TOPICS, average="macro", zero_division=0
    )
    cv_acc = accuracy_score(human_train_df["topic"], cv_preds)

    val_sims = val_emb @ desc_emb.T
    val_preds = [MODEL_TOPICS[i] for i in np.argmax(val_sims, axis=1)]
    val_f1 = f1_score(
        val_df["topic"], val_preds, labels=MODEL_TOPICS, average="macro", zero_division=0
    )
    val_acc = accuracy_score(val_df["topic"], val_preds)
    return cv_f1, cv_acc, val_f1, val_acc, val_preds


def evaluate_embedding_classifier(clf_template, train_df, train_emb, val_df, val_emb):
    human_mask = train_df["label_source"].eq("human_labeled").to_numpy()
    human_idx = np.flatnonzero(human_mask)
    ai_idx = np.flatnonzero(~human_mask)

    human_y = train_df.iloc[human_idx]["topic"].to_numpy()
    ai_y = train_df.iloc[ai_idx]["topic"].to_numpy()

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.empty(len(human_idx), dtype=object)

    for tr_rel, va_rel in splitter.split(human_idx, human_y):
        fold_tr_idx = np.concatenate([human_idx[tr_rel], ai_idx])
        fold_va_idx = human_idx[va_rel]
        fold_tr_y = np.concatenate([human_y[tr_rel], ai_y])

        clf = clone(clf_template)
        clf.fit(train_emb[fold_tr_idx], fold_tr_y)
        oof_preds[va_rel] = clf.predict(train_emb[fold_va_idx])

    cv_f1 = f1_score(human_y, oof_preds, labels=MODEL_TOPICS, average="macro", zero_division=0)
    cv_acc = accuracy_score(human_y, oof_preds)

    full_clf = clone(clf_template)
    full_clf.fit(train_emb, train_df["topic"])
    val_preds = full_clf.predict(val_emb)
    val_f1 = f1_score(
        val_df["topic"], val_preds, labels=MODEL_TOPICS, average="macro", zero_division=0
    )
    val_acc = accuracy_score(val_df["topic"], val_preds)
    return cv_f1, cv_acc, val_f1, val_acc, val_preds


def make_tfidf_union():
    return FeatureUnion(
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


def evaluate_hybrid(clf_template, train_df, train_emb, val_df, val_emb, emb_weight=2.0):
    human_mask = train_df["label_source"].eq("human_labeled").to_numpy()
    human_idx = np.flatnonzero(human_mask)
    ai_idx = np.flatnonzero(~human_mask)

    human_y = train_df.iloc[human_idx]["topic"].to_numpy()
    ai_y = train_df.iloc[ai_idx]["topic"].to_numpy()

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.empty(len(human_idx), dtype=object)

    for tr_rel, va_rel in splitter.split(human_idx, human_y):
        fold_tr_idx = np.concatenate([human_idx[tr_rel], ai_idx])
        fold_va_idx = human_idx[va_rel]
        fold_tr_y = np.concatenate([human_y[tr_rel], ai_y])

        vec = make_tfidf_union()
        X_tr_tfidf = vec.fit_transform(train_df.iloc[fold_tr_idx]["sentence"])
        X_va_tfidf = vec.transform(train_df.iloc[fold_va_idx]["sentence"])

        X_tr = hstack([X_tr_tfidf, csr_matrix(train_emb[fold_tr_idx] * emb_weight)])
        X_va = hstack([X_va_tfidf, csr_matrix(train_emb[fold_va_idx] * emb_weight)])

        clf = clone(clf_template)
        clf.fit(X_tr, fold_tr_y)
        oof_preds[va_rel] = clf.predict(X_va)

    cv_f1 = f1_score(human_y, oof_preds, labels=MODEL_TOPICS, average="macro", zero_division=0)
    cv_acc = accuracy_score(human_y, oof_preds)

    vec = make_tfidf_union()
    X_tr_full = hstack(
        [vec.fit_transform(train_df["sentence"]), csr_matrix(train_emb * emb_weight)]
    )
    X_val_full = hstack(
        [vec.transform(val_df["sentence"]), csr_matrix(val_emb * emb_weight)]
    )

    full_clf = clone(clf_template)
    full_clf.fit(X_tr_full, train_df["topic"])
    val_preds = full_clf.predict(X_val_full)
    val_f1 = f1_score(
        val_df["topic"], val_preds, labels=MODEL_TOPICS, average="macro", zero_division=0
    )
    val_acc = accuracy_score(val_df["topic"], val_preds)
    return cv_f1, cv_acc, val_f1, val_acc, val_preds


def main():
    global MODEL_TOPICS

    parser = argparse.ArgumentParser(
        description="Konu sınıflandırmada E5 embedding ve hibrit modelleri karşılaştır."
    )
    parser.add_argument(
        "--four-class",
        action="store_true",
        help="urun_kalite_performans ve kullanim_tasarim_uyumluluk sınıflarını urun_deneyimi altında birleştir.",
    )
    args = parser.parse_args()

    train_df = pd.read_csv(TRAIN_PATH, dtype={"annotation_id": str})
    val_df = pd.read_csv(VALIDATION_PATH, dtype={"annotation_id": str})

    if val_df["label_source"].ne("human_labeled").any():
        raise ValueError("Doğrulama kümesinde insan dışı etiket kaynağı var.")

    if args.four_class:
        MODEL_TOPICS = MODEL_TOPICS_4
        train_df["topic"] = train_df["topic"].map(TOPIC_MAP_4)
        val_df["topic"] = val_df["topic"].map(TOPIC_MAP_4)
        print("Mod: 4 sınıf (urun_kalite_performans + kullanim_tasarim_uyumluluk -> urun_deneyimi)")
    else:
        MODEL_TOPICS = MODEL_TOPICS_5
        print("Mod: 5 sınıf (orijinal konu başlıkları)")

    print(f"Embedding modeli yükleniyor: {MODEL_NAME}")
    encoder = SentenceTransformer(MODEL_NAME)

    print("Yorumlar vektöre çevriliyor...")
    train_emb = encode_e5(encoder, train_df["sentence"].tolist(), prefix="query: ")
    val_emb = encode_e5(encoder, val_df["sentence"].tolist(), prefix="query: ")

    human_train_mask = train_df["label_source"].eq("human_labeled").to_numpy()
    human_train_df = train_df[human_train_mask].reset_index(drop=True)
    human_train_emb = train_emb[human_train_mask]

    header = (
        f"\n{'Model':<48} | {'CV-5 F1':>7} | {'CV-5 Acc':>8} | "
        f"{'Val F1':>6} | {'Val Acc':>7}"
    )
    print(header)
    print("-" * len(header))

    results = []

    zs = evaluate_zero_shot(encoder, human_train_df, human_train_emb, val_df, val_emb)
    results.append(("0. Zero-Shot E5 (0 eğitim örneği)", *zs))

    embedding_clfs = [
        (
            "1. E5-small + LogisticRegression (C=1.0)",
            LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000),
        ),
        (
            "2. E5-small + LogisticRegression (C=5.0)",
            LogisticRegression(class_weight="balanced", C=5.0, max_iter=1000),
        ),
        (
            "3. E5-small + LogisticRegression (C=10.0)",
            LogisticRegression(class_weight="balanced", C=10.0, max_iter=1000),
        ),
        (
            "4. E5-small + LinearSVC (C=1.0)",
            LinearSVC(class_weight="balanced", C=1.0, random_state=42),
        ),
    ]

    for name, clf in embedding_clfs:
        res = evaluate_embedding_classifier(clf, train_df, train_emb, val_df, val_emb)
        results.append((name, *res))

    hybrid_clfs = [
        (
            "5. Hibrit (E5-small + TF-IDF) + LogReg (C=3.0)",
            LogisticRegression(class_weight="balanced", C=3.0, max_iter=1000),
        ),
        (
            "6. Hibrit (E5-small + TF-IDF) + LinearSVC",
            LinearSVC(class_weight="balanced", C=1.0, random_state=42),
        ),
    ]

    for name, clf in hybrid_clfs:
        res = evaluate_hybrid(clf, train_df, train_emb, val_df, val_emb, emb_weight=2.0)
        results.append((name, *res))

    for name, cv_f1, cv_acc, val_f1, val_acc, _ in results:
        print(
            f"{name:<48} | {cv_f1:>7.3f} | {cv_acc:>8.3f} | "
            f"{val_f1:>6.3f} | {val_acc:>7.3f}"
        )

    best = max(results, key=lambda item: (item[1], item[3]))
    print(f"\nCV-5 Macro F1'e göre en iyi aday: {best[0]}")
    print(f"\nSabit doğrulama ({len(val_df)} yorum) detaylı raporu:")
    print(
        classification_report(
            val_df["topic"],
            best[5],
            labels=MODEL_TOPICS,
            digits=3,
            zero_division=0,
        )
    )
    print("Doğrulama kümesindeki hatalı tahminler:")
    errors = 0
    for idx, (_, row) in enumerate(val_df.iterrows()):
        if best[5][idx] != row["topic"]:
            errors += 1
            print(
                f"- [{row['annotation_id']}] Gerçek: {row['topic']} "
                f"| Tahmin: {best[5][idx]}"
            )
            print(f"  Yorum: {row['sentence']}")
    print(f"Toplam hata: {errors} / {len(val_df)}")


if __name__ == "__main__":
    main()
