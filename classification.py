import json
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score, average_precision_score,
                             make_scorer)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DB_PATH = r"D:\US\mgr\praca mgr\db\mgr.db"

DATASET_IDS = list(range(4, 10))
RUN_TAG = "fixed_avg_v1"


RF_PARAMS = dict(
    n_estimators=400,
    max_depth=20,
    max_features='log2',
    min_samples_split=2,
    min_samples_leaf=1,
    bootstrap=False,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1,
)
MLP_PARAMS = dict(
    hidden_layer_sizes=(100, 100),
    activation="relu",
    alpha=1e-3,
    learning_rate_init=5e-3,
    solver="adam",
    early_stopping=True,
    max_iter=1000,
    random_state=42,
)

OUT_DIR = Path(r"D:\US\mgr\praca mgr\data")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CSV_OUT = OUT_DIR / f"cv_results_fixed_{RUN_TAG}.csv"


def get_dataset_meta(conn, dataset_id: int):
    row = conn.execute("SELECT name, description FROM datasets WHERE dataset_id=?",
                       (dataset_id,)).fetchone()
    if not row:
        return None, None
    return row[0], row[1]


def load_table(conn, name: str) -> pd.DataFrame:
    return pd.read_sql_query(f'SELECT * FROM "{name}"', conn)


def infer_class_col(df: pd.DataFrame) -> str:
    if 'class_bin' in df.columns:
        return 'class_bin'
    if 'class' in df.columns:
        return 'class'

    for c in df.columns[::-1]:
        if df[c].nunique() <= 10:
            return c
    raise ValueError("Nie znaleziono kolumny decyzyjnej (class / class_bin).")


def features_target(df: pd.DataFrame, class_col: str):
    drop = {'dataset_id', 'row_id', class_col}
    feats = [c for c in df.columns if c not in drop]
    X = df[feats].copy()
    y = df[class_col].copy()
    return X, y, feats


def adaptive_k(y: np.ndarray, k_max_outer=10):
    _, counts = np.unique(y, return_counts=True)
    return max(2, min(k_max_outer, int(counts.min())))


def make_models():
    rf = RandomForestClassifier(**RF_PARAMS)
    mlp = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("mlp", MLPClassifier(**MLP_PARAMS))
    ])
    return rf, mlp


def specificity_score(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = np.unique(y_true)
    if len(labels) != 2:
        return np.nan

    pos = labels.max()
    neg = labels.min()
    tn = np.sum((y_true == neg) & (y_pred == neg))
    fp = np.sum((y_true == neg) & (y_pred == pos))
    return tn / (tn + fp) if (tn + fp) > 0 else np.nan


def make_scoring(is_binary: bool):
    scoring = {
        "accuracy": "accuracy",
        "precision_macro": make_scorer(precision_score, average="macro", zero_division=0),
        "recall_macro": make_scorer(recall_score, average="macro", zero_division=0),
        "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
        "precision_weighted": make_scorer(precision_score, average="weighted", zero_division=0),
        "recall_weighted": make_scorer(recall_score, average="weighted", zero_division=0),
        "f1_weighted": make_scorer(f1_score, average="weighted", zero_division=0),
        "balanced_accuracy": make_scorer(balanced_accuracy_score),
        "mcc": make_scorer(matthews_corrcoef),
    }
    if is_binary:
        scoring["f1"] = make_scorer(f1_score, zero_division=0)
        scoring["specificity"] = make_scorer(specificity_score)
    return scoring


def ensure_results_table(conn: sqlite3.Connection):
    conn.execute("""
    CREATE TABLE IF NOT EXISTS cv_results (
        result_id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_tag TEXT NOT NULL,
        dataset_id INTEGER NOT NULL,
        object_name TEXT NOT NULL,
        class_col TEXT NOT NULL,
        n_rows INTEGER NOT NULL,
        n_features INTEGER NOT NULL,
        n_classes INTEGER NOT NULL,
        model_type TEXT NOT NULL,
        params_json TEXT NOT NULL,
        cv_splits INTEGER NOT NULL,
        -- średnie
        accuracy_mean REAL,
        precision_macro_mean REAL,
        recall_macro_mean REAL,
        f1_macro_mean REAL,
        precision_weighted_mean REAL,
        recall_weighted_mean REAL,
        f1_weighted_mean REAL,
        balanced_accuracy_mean REAL,
        mcc_mean REAL,
        f1_mean REAL,
        roc_auc_mean REAL,
        pr_auc_mean REAL,
        specificity_mean REAL,
        -- odchylenia std
        accuracy_std REAL,
        precision_macro_std REAL,
        recall_macro_std REAL,
        f1_macro_std REAL,
        precision_weighted_std REAL,
        recall_weighted_std REAL,
        f1_weighted_std REAL,
        balanced_accuracy_std REAL,
        mcc_std REAL,
        f1_std REAL,
        roc_auc_std REAL,
        pr_auc_std REAL,
        specificity_std REAL,
        created_at TEXT NOT NULL
    )
    """)
    conn.commit()


def insert_result(conn, row: dict):
    cols = ", ".join(row.keys())
    placeholders = ", ".join(["?"] * len(row))
    conn.execute(f"INSERT INTO cv_results ({cols}) VALUES ({placeholders})", tuple(row.values()))


def summarize_cv(cv_res: dict, is_binary: bool) -> dict:
    def mu_sd(key):
        vals = cv_res.get(f"test_{key}")
        if vals is None:
            return (np.nan, np.nan)
        return (float(np.mean(vals)), float(np.std(vals)))

    metrics = [
        "accuracy",
        "precision_macro", "recall_macro", "f1_macro",
        "precision_weighted", "recall_weighted", "f1_weighted",
        "balanced_accuracy", "mcc",
    ]
    if is_binary:
        metrics += ["f1", "specificity"]
    out = {}
    for m in metrics:
        mu, sd = mu_sd(m)
        out[f"{m}_mean"] = mu
        out[f"{m}_std"] = sd

    out["roc_auc_mean"] = np.nan
    out["roc_auc_std"]  = np.nan
    out["pr_auc_mean"]  = np.nan
    out["pr_auc_std"]   = np.nan
    return out

def main():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    ensure_results_table(conn)

    all_rows_for_csv = []

    for dataset_id in DATASET_IDS:
        name, _ = get_dataset_meta(conn, dataset_id)
        if not name:
            print(f"[{dataset_id}] Brak wpisu w datasets")
            continue

        try:
            df = load_table(conn, name)
        except Exception as e:
            print(f"[{dataset_id} | {name}] Nie mogę wczytać: {e}")
            continue

        try:
            class_col = infer_class_col(df)
        except Exception as e:
            print(f"[{dataset_id} | {name}] Brak kolumny klasy: {e}")
            continue

        X, y, feats = features_target(df, class_col)
        y = np.asarray(y)
        classes = np.unique(y)
        is_binary = (len(classes) == 2)

        k = adaptive_k(y, k_max_outer=10)
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)

        rf, mlp = make_models()
        scoring = make_scoring(is_binary)

        print(f"\n=== DATASET_ID={dataset_id} | {name} ===")
        print(f"n={len(df)}, p={len(feats)}, classes={classes} | class_col={class_col} | K={k}")

        rf_cv = cross_validate(rf, X, y, scoring=scoring, cv=cv, n_jobs=-1, return_estimator=False)
        rf_sum = summarize_cv(rf_cv, is_binary)
        rf_row = dict(
            run_tag=RUN_TAG,
            dataset_id=dataset_id,
            object_name=name,
            class_col=class_col,
            n_rows=len(df),
            n_features=len(feats),
            n_classes=len(classes),
            model_type="RF",
            params_json=json.dumps(RF_PARAMS),
            cv_splits=k,
            created_at=datetime.now().isoformat(timespec="seconds"),
        )
        rf_row.update(rf_sum)
        insert_result(conn, rf_row)

        mlp_cv = cross_validate(mlp, X, y, scoring=scoring, cv=cv, n_jobs=-1, return_estimator=False)
        mlp_sum = summarize_cv(mlp_cv, is_binary)
        mlp_params_for_json = {"pipeline": "StandardScaler -> MLPClassifier", **MLP_PARAMS}
        mlp_row = dict(
            run_tag=RUN_TAG,
            dataset_id=dataset_id,
            object_name=name,
            class_col=class_col,
            n_rows=len(df),
            n_features=len(feats),
            n_classes=len(classes),
            model_type="MLP",
            params_json=json.dumps(mlp_params_for_json),
            cv_splits=k,
            created_at=datetime.now().isoformat(timespec="seconds"),
        )
        mlp_row.update(mlp_sum)
        insert_result(conn, mlp_row)

        conn.commit()

        flat_rf = {"model": "RF", **rf_row}
        flat_mlp = {"model": "MLP", **mlp_row}
        all_rows_for_csv.append(flat_rf)
        all_rows_for_csv.append(flat_mlp)

        def pretty_print(label, s):
            print(f"[{label}] CV({k}) summary:")
            for m in ["accuracy", "precision_macro", "recall_macro", "f1_macro",
                      "precision_weighted", "recall_weighted", "f1_weighted",
                      "balanced_accuracy", "mcc"]:
                print(f"  {m}: {s.get(m+'_mean', np.nan):.4f} ± {s.get(m+'_std', np.nan):.4f}")
            if is_binary:
                for m in ["f1", "specificity", "roc_auc", "pr_auc"]:
                    print(f"  {m}: {s.get(m+'_mean', np.nan):.4f} ± {s.get(m+'_std', np.nan):.4f}")

        pretty_print("RF", rf_sum)
        pretty_print("MLP", mlp_sum)

    if all_rows_for_csv:
        df_out = pd.DataFrame(all_rows_for_csv)
        df_out.to_csv(CSV_OUT, index=False, encoding="utf-8")
        print(f"\nZapisano CSV podgląd: {CSV_OUT}")
    else:
        print("\nBrak wyników do zapisania (CSV).")

    conn.close()


if __name__ == "__main__":
    main()
