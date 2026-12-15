"""Train the final attrition model and save it for the Streamlit app.

Usage:
    python train.py --data data/WA_Fn-UseC_-HR-Employee-Attrition.csv
"""
import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import CAT_COLS, RAW_FIELDS, build_features

RANDOM_STATE = 42


def make_pipeline(num_cols):
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), CAT_COLS),
    ])
    model = LogisticRegression(C=0.03, solver="liblinear",  # L2 penalty (default)
                               class_weight="balanced", max_iter=5000)
    return Pipeline([("pre", pre), ("model", model)])


def main(data_path: str, out_path: str) -> None:
    df = pd.read_csv(data_path, encoding="utf-8-sig")
    X = build_features(df)
    y = (df["Attrition"] == "Yes").astype(int)
    num_cols = [c for c in X.columns if c not in CAT_COLS]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 1. Report held-out performance (same split as the notebook)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                              random_state=RANDOM_STATE, stratify=y)
    pipe = make_pipeline(num_cols)
    oof = cross_val_predict(pipe, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    p, r, t = precision_recall_curve(y_tr, oof)
    thr = float(t[np.argmax((2 * p * r / (p + r + 1e-9))[:-1])])
    pipe.fit(X_tr, y_tr)
    prob = pipe.predict_proba(X_te)[:, 1]
    pred = (prob >= thr).astype(int)
    print(f"Held-out test  ROC-AUC {roc_auc_score(y_te, prob):.3f} | "
          f"PR-AUC {average_precision_score(y_te, prob):.3f} | "
          f"Recall {recall_score(y_te, pred):.3f} | F1 {f1_score(y_te, pred):.3f}")

    # 2. Refit on all data for deployment; threshold + cost curve from out-of-fold predictions
    final = make_pipeline(num_cols)
    oof_all = cross_val_predict(final, X, y, cv=cv, method="predict_proba")[:, 1]
    p, r, t = precision_recall_curve(y, oof_all)
    threshold = float(t[np.argmax((2 * p * r / (p + r + 1e-9))[:-1])])
    final.fit(X, y)

    raw = df[RAW_FIELDS]
    is_num = {c: pd.api.types.is_numeric_dtype(raw[c]) for c in RAW_FIELDS}
    defaults = {c: (int(raw[c].median()) if is_num[c] else str(raw[c].mode()[0]))
                for c in RAW_FIELDS}
    options = {c: sorted(map(str, raw[c].unique())) for c in RAW_FIELDS if not is_num[c]}

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    joblib.dump({
        "pipeline": final,
        "threshold": threshold,
        "num_cols": num_cols,
        "defaults": defaults,
        "options": options,
        "oof_prob": oof_all.round(5),
        "oof_true": y.to_numpy(),
    }, out_path)
    print(f"Deployment threshold {threshold:.3f} | saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/WA_Fn-UseC_-HR-Employee-Attrition.csv")
    parser.add_argument("--out", default="models/attrition_pipeline.pkl")
    args = parser.parse_args()
    main(args.data, args.out)
