import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

from sklearn.model_selection import StratifiedKFold, cross_validate, RandomizedSearchCV
from sklearn.metrics import make_scorer, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


DB_PATH = r"D:\US\mgr\praca mgr\db\mgr.db" 
DATASET_IDS = list(range(2, 28+1)) 
EXCLUDE_IDS = [1, 4, 5, 6, 7, 8, 9]
DATASET_IDS = [i for i in DATASET_IDS if i not in EXCLUDE_IDS]

TUNE = True          
N_ITER_RF = 25       
N_ITER_MLP = 20      
RANDOM_STATE = 42
N_JOBS = -1

OUT_DIR = Path(r"D:\US\mgr\praca mgr\data")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CSV_OUT = OUT_DIR / "cv_results_preview.csv"


def get_dataset_name(conn, dataset_id: int) -> str:
    q = "SELECT name FROM datasets WHERE dataset_id=?"
    row = conn.execute(q, (dataset_id,)).fetchone()
    return row[0] if row else f"<id:{dataset_id}>"


def load_table(conn, table_name: str) -> pd.DataFrame:
    return pd.read_sql_query(f'SELECT * FROM "{table_name}"', conn)


def infer_class_col(df: pd.DataFrame) -> str:

    if 'class_bin' in df.columns:
        return 'class_bin'
    if 'class' in df.columns:
        return 'class'

    for c in df.columns[::-1]:
        if df[c].nunique() <= 10 and df[c].dtype.kind in ('i', 'b', 'u', 'f', 'O'):
            return c
    raise ValueError("Nie znaleziono kolumny decyzyjnej (class/class_bin).")


def get_feature_matrix(df: pd.DataFrame, class_col: str):
    drop_cols = {'dataset_id', 'row_id', class_col}
    feats = [c for c in df.columns if c not in drop_cols]
    X = df[feats].copy()
    y = df[class_col].copy()
    return X, y, feats


def adaptive_cv_splits(y: np.ndarray):

    _, counts = np.unique(y, return_counts=True)
    min_count = int(counts.min())
    outer_k = max(2, min(10, min_count))
    inner_k = max(2, min(5, min_count))
    return outer_k, inner_k


def build_models(TUNE: bool, inner_cv):

    rf_base = RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        class_weight='balanced',
    )

    if TUNE:
        rf_param_space = {
            "n_estimators": [200, 400, 600, 800],
            "max_depth": [None, 10, 20, 30],
            "max_features": [None, "sqrt", "log2"],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "bootstrap": [True, False],
        }
        rf_model = RandomizedSearchCV(
            rf_base,
            rf_param_space,
            n_iter=N_ITER_RF,
            scoring="accuracy",
            n_jobs=N_JOBS,
            cv=inner_cv,
            random_state=RANDOM_STATE,
            refit=True,
        )
    else:

        rf_model = RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
            class_weight='balanced',
            n_estimators=400,
            max_depth=None,
            max_features=None,
            min_samples_split=2,
            min_samples_leaf=1,
            bootstrap=True,
        )

    mlp_base = Pipeline(steps=[
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("mlp", MLPClassifier(random_state=RANDOM_STATE, max_iter=1000, early_stopping=True))
    ])

    if TUNE:
        mlp_param_space = {
            "mlp__hidden_layer_sizes": [(50,), (100,), (50,50), (100,100), (150,)],
            "mlp__activation": ["relu", "tanh"],
            "mlp__alpha": [1e-5, 1e-4, 1e-3, 1e-2],
            "mlp__learning_rate_init": [1e-4, 5e-4, 1e-3, 5e-3],
            "mlp__solver": ["adam"],
            "mlp__batch_size": ["auto"],
            "mlp__shuffle": [True],
            "mlp__n_iter_no_change": [20],
        }
        mlp_model = RandomizedSearchCV(
            mlp_base,
            mlp_param_space,
            n_iter=N_ITER_MLP,
            scoring="accuracy",
            n_jobs=N_JOBS,
            cv=inner_cv,
            random_state=RANDOM_STATE,
            refit=True,
        )
    else:
        mlp_model = Pipeline(steps=[
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("mlp", MLPClassifier(
                random_state=RANDOM_STATE,
                max_iter=1000,
                early_stopping=True,
                hidden_layer_sizes=(100,100),
                activation="tanh",
                alpha=1e-4,
                learning_rate_init=5e-3,
                solver="adam",
            ))
        ])

    return rf_model, mlp_model


def compute_scores_binary(y_true, y_proba_or_pred, kind="rf"):
    if kind in ("rf", "mlp") and hasattr(y_proba_or_pred, "shape") and y_proba_or_pred.ndim == 2 and y_proba_or_pred.shape[1] == 2:
        y_pred = (y_proba_or_pred[:,1] >= 0.5).astype(int)
        roc = roc_auc_score(y_true, y_proba_or_pred[:,1])
    else:
        y_pred = y_proba_or_pred
        roc = np.nan

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "roc_auc": roc,
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def evaluate_model(model, X, y, outer_cv, is_binary: bool, label: str):
    scoring = {
        "accuracy": "accuracy",
        "precision_macro": make_scorer(precision_score, average="macro", zero_division=0),
        "recall_macro": make_scorer(recall_score, average="macro", zero_division=0),
        "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    }
    if is_binary:
        scoring["f1"] = make_scorer(f1_score, zero_division=0)

    cv_res = cross_validate(model, X, y, cv=outer_cv, scoring=scoring, n_jobs=N_JOBS, return_estimator=False)
    summary = {m: (cv_res[f"test_{m}"].mean(), cv_res[f"test_{m}"].std()) for m in scoring.keys()}
    print(f"[{label}] CV({outer_cv.get_n_splits()}) summary:")
    for m, (mu, sd) in summary.items():
        print(f"  {m}: {mu:.4f} ± {sd:.4f}")
    return summary


def main():
    rng = np.random.RandomState(RANDOM_STATE)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    rows_out = []

    for dataset_id in DATASET_IDS:
        name = get_dataset_name(conn, dataset_id)
        try:
            df = load_table(conn, name)
        except Exception as e:
            print(f"\n=== DATASET_ID={dataset_id} | {name} ===")
            print(f"Nie mogę wczytać tabeli '{name}': {e}")
            continue

        print(f"\n=== DATASET_ID={dataset_id} | {name} ===")
        try:
            class_col = infer_class_col(df)
        except Exception as e:
            print(f"Nie wykryto kolumny klasy: {e}")
            continue

        X, y, feats = get_feature_matrix(df, class_col)
        y = np.asarray(y)
        classes = np.unique(y)
        is_binary = (len(classes) == 2)

        print(f"n={len(df)}, p={len(feats)}, classes={classes} | class_col={class_col}")

        outer_k, inner_k = adaptive_cv_splits(y)
        outer_cv = StratifiedKFold(n_splits=outer_k, shuffle=True, random_state=RANDOM_STATE)
        inner_cv = StratifiedKFold(n_splits=inner_k, shuffle=True, random_state=RANDOM_STATE)

        rf_model, mlp_model = build_models(TUNE=TUNE, inner_cv=inner_cv)

        if TUNE:

            try:
                rf_model.fit(X, y)
                print(f"[RF] best params: {rf_model.best_params_}")
            except Exception as e:
                print(f"[RF] tuning fit problem: {e}")
            try:
                mlp_model.fit(X, y)
                print(f"[MLP] best params: {mlp_model.best_params_}")
            except Exception as e:
                print(f"[MLP] tuning fit problem: {e}")


        rf_sum = evaluate_model(rf_model, X, y, outer_cv, is_binary, "RF")
        mlp_sum = evaluate_model(mlp_model, X, y, outer_cv, is_binary, "MLP")


        def flat(prefix, dct):
            out = {}
            for k, (mu, sd) in dct.items():
                out[f"{prefix}_{k}_mean"] = mu
                out[f"{prefix}_{k}_std"] = sd
            return out

        row = {
            "dataset_id": dataset_id,
            "object_name": name,
            "n_rows": len(df),
            "n_features": len(feats),
            "class_col": class_col,
            "n_classes": len(classes),
            "cv_outer_k": outer_k,
            "tune": int(TUNE),
        }
        row.update(flat("rf", rf_sum))
        row.update(flat("mlp", mlp_sum))
        rows_out.append(row)

    conn.close()

    if rows_out:
        res = pd.DataFrame(rows_out)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = CSV_OUT.with_name(f"cv_results_preview_{ts}.csv")
        res.to_csv(out_path, index=False, encoding="utf-8")
        print(f"\nZapisano podgląd wyników do: {out_path}")
    else:
        print("\nBrak wyników do zapisania.")


if __name__ == "__main__":
    main()
