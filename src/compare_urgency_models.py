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


TRAIN_PATH = Path("data/processed/urgency_splits/train.csv")
VALIDATION_PATH = Path("data/processed/urgency_splits/validation.csv")
ENCODER_NAME = "intfloat/multilingual-e5-small"
EMB_WEIGHT = 2.0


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


def eval_scheme(name, labels, y_train_series, y_val_series, train_df, val_df, train_emb, val_emb):
    human_mask = train_df["label_source"].eq("human_labeled").to_numpy()
    human_idx = np.flatnonzero(human_mask)
    ai_idx = np.flatnonzero(~human_mask)

    human_y = y_train_series.iloc[human_idx].to_numpy()
    ai_y = y_train_series.iloc[ai_idx].to_numpy()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.empty(len(human_idx), dtype=object)

    clf_tpl = LogisticRegression(class_weight="balanced", C=3.0, max_iter=1000)

    for tr_r, va_r in skf.split(human_idx, human_y):
        idx_tr = np.concatenate([human_idx[tr_r], ai_idx])
        idx_va = human_idx[va_r]
        y_tr = np.concatenate([human_y[tr_r], ai_y])

        vec = make_tfidf_union()
        X_tr = hstack([vec.fit_transform(train_df.iloc[idx_tr]["sentence"]), csr_matrix(train_emb[idx_tr] * EMB_WEIGHT)])
        X_va = hstack([vec.transform(train_df.iloc[idx_va]["sentence"]), csr_matrix(train_emb[idx_va] * EMB_WEIGHT)])
        oof[va_r] = clone(clf_tpl).fit(X_tr, y_tr).predict(X_va)

    cv_f1 = f1_score(human_y, oof, labels=labels, average="macro", zero_division=0)
    cv_acc = accuracy_score(human_y, oof)

    vec = make_tfidf_union()
    X_tr_full = hstack([vec.fit_transform(train_df["sentence"]), csr_matrix(train_emb * EMB_WEIGHT)])
    X_val_full = hstack([vec.transform(val_df["sentence"]), csr_matrix(val_emb * EMB_WEIGHT)])
    val_preds = clone(clf_tpl).fit(X_tr_full, y_train_series).predict(X_val_full)

    val_f1 = f1_score(y_val_series, val_preds, labels=labels, average="macro", zero_division=0)
    val_acc = accuracy_score(y_val_series, val_preds)

    print(f"\n=== {name} ===")
    print(f"CV-5 Macro F1 (123 insan): {cv_f1:.3f} | CV-5 Acc: {cv_acc:.3f}")
    print(f"Sabit Val Macro F1 (27 insan): {val_f1:.3f} | Val Acc: {val_acc:.3f}")
    print(classification_report(y_val_series, val_preds, labels=labels, digits=3, zero_division=0))


def main():
    train_df = pd.read_csv(TRAIN_PATH, dtype={"annotation_id": str})
    val_df = pd.read_csv(VALIDATION_PATH, dtype={"annotation_id": str})

    encoder = SentenceTransformer(ENCODER_NAME)
    train_emb = encoder.encode([f"query: {t}" for t in train_df["sentence"]], normalize_embeddings=True, show_progress_bar=False)
    val_emb = encoder.encode([f"query: {t}" for t in val_df["sentence"]], normalize_embeddings=True, show_progress_bar=False)

    # 1) 3-class: yok / dusuk / mudahale_gerekli
    eval_scheme(
        "3-Sınıf (yok / dusuk / mudahale_gerekli)",
        ["yok", "dusuk", "mudahale_gerekli"],
        train_df["urgency_level"],
        val_df["urgency_level"],
        train_df,
        val_df,
        train_emb,
        val_emb,
    )

    # 2) Binary: rutin (yok+dusuk) vs mudahale_gerekli (orta+yuksek)
    bin_map = {"yok": "rutin", "dusuk": "rutin", "mudahale_gerekli": "mudahale_gerekli"}
    eval_scheme(
        "2-Sınıf (rutin vs mudahale_gerekli)",
        ["rutin", "mudahale_gerekli"],
        train_df["urgency_level"].map(bin_map),
        val_df["urgency_level"].map(bin_map),
        train_df,
        val_df,
        train_emb,
        val_emb,
    )

    # 3) Binary: sorun_yok (yok) vs sorun_var (dusuk+orta+yuksek)
    any_map = {"yok": "yok", "dusuk": "sorun_var", "mudahale_gerekli": "sorun_var"}
    eval_scheme(
        "2-Sınıf (yok vs sorun_var [dusuk+orta+yuksek])",
        ["yok", "sorun_var"],
        train_df["urgency_level"].map(any_map),
        val_df["urgency_level"].map(any_map),
        train_df,
        val_df,
        train_emb,
        val_emb,
    )


if __name__ == "__main__":
    main()
