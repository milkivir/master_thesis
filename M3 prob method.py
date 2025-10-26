import sqlite3
import pandas as pd
import numpy as np
from collections import Counter

DB_PATH = r"D:\US\mgr\praca mgr\db\mgr.db"

DATASET_ID_RANGE = range(4, 10)  # 4..9

ALPHA = 0.5

SEED = 42

DRY_RUN = False

SPECIAL_EXCLUDE = {"row_id", "dataset_id"}

def get_view_name(conn, dataset_id: int) -> str:
    row = conn.execute("SELECT name FROM datasets WHERE dataset_id = ?", (dataset_id,)).fetchone()
    if not row:
        raise ValueError(f"Brak wpisu w datasets dla dataset_id={dataset_id}")
    return row[0]

def read_frame(conn, object_name: str) -> pd.DataFrame:
    df = pd.read_sql_query(f'SELECT * FROM "{object_name}"', conn)
    return df

def detect_class_col(df: pd.DataFrame) -> str:
    if "class_bin" in df.columns:
        return "class_bin"
    if "class" in df.columns:
        return "class"
    raise ValueError("Nie znaleziono kolumny klasy (oczekiwano 'class_bin' albo 'class').")

def conflict_stats(df: pd.DataFrame, class_col: str):
    features = [c for c in df.columns if c not in SPECIAL_EXCLUDE and c != class_col]
    if not features:
        return {
            "n_rows": len(df),
            "n_cols": df.shape[1],
            "unique_vectors": len(df),
            "conflicting_groups": 0,
            "conflicting_rows": 0,
        }
    grp = df.groupby(features, dropna=False, sort=False)
    multi = grp[class_col].nunique(dropna=False)
    conflict_keys = multi[multi > 1].index

    if len(conflict_keys) == 0:
        conf_rows = 0
        conf_groups = 0
    else:
        idx = pd.MultiIndex.from_frame(df[features])
        mask = idx.isin(conflict_keys)
        conf_rows = int(mask.sum())
        conf_groups = int(len(conflict_keys))

    unique_vectors = int(grp.size().shape[0])

    return {
        "n_rows": len(df),
        "n_cols": df.shape[1],
        "unique_vectors": unique_vectors,
        "conflicting_groups": conf_groups,
        "conflicting_rows": conf_rows,
    }

def minority_share(df: pd.DataFrame, class_col: str) -> float:
    vc = df[class_col].value_counts(dropna=True)
    if len(vc) == 0:
        return 0.0
    minority = vc.min()
    total = vc.sum()
    return float(minority) / float(total) if total else 0.0

def probabilistic_resolve(df: pd.DataFrame, class_col: str, alpha: float, rng: np.random.Generator):
    features = [c for c in df.columns if c not in SPECIAL_EXCLUDE and c != class_col]
    if not features:
        return df.copy(), 0

    out = df.copy()

    global_counts = out[class_col].value_counts(dropna=False)
    eps = 1e-12

    grp = out.groupby(features, dropna=False, sort=False)

    changed = 0

    for key, sub in grp:
        dec_counts = sub[class_col].value_counts(dropna=False)

        if len(dec_counts) <= 1:
            continue

        all_decisions = list(dec_counts.index.union(global_counts.index))

        local_vec = np.array([float(dec_counts.get(d, 0.0)) for d in all_decisions], dtype=float)
        global_vec = np.array([float(global_counts.get(d, 0.0)) for d in all_decisions], dtype=float)

        if local_vec.sum() == 0:
            local_p = np.ones_like(local_vec) / len(local_vec)
        else:
            local_p = local_vec / local_vec.sum()

        if global_vec.sum() == 0:
            global_p = np.ones_like(global_vec) / len(global_vec)
        else:
            global_p = global_vec / global_vec.sum()

        logits = (1.0 - alpha) * np.log(local_p + eps) + alpha * np.log(global_p + eps)

        logits -= logits.max()
        weights = np.exp(logits)
        prob = weights / weights.sum()

        chosen = rng.choice(all_decisions, p=prob)

        idx = sub.index

        changed += int((out.loc[idx, class_col] != chosen).sum())
        out.loc[idx, class_col] = chosen

    return out, changed

def create_materialized_table(conn, table_name: str, df: pd.DataFrame):
    df.to_sql(table_name, conn, if_exists="replace", index=False)

def insert_into_datasets(conn, name: str, description: str) -> int:
    row = conn.execute("SELECT COALESCE(MAX(dataset_id),0) FROM datasets;").fetchone()
    next_id = int(row[0]) + 1
    conn.execute("INSERT INTO datasets (dataset_id, name, description) VALUES (?, ?, ?)",
                 (next_id, name, description))
    return next_id

def main():
    rng = np.random.default_rng(SEED)

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("BEGIN;")

        try:
            for ds_id in DATASET_ID_RANGE:
                view_name = get_view_name(conn, ds_id)
                df = read_frame(conn, view_name)
                class_col = detect_class_col(df)

                before = conflict_stats(df, class_col)
                before_min_share = minority_share(df, class_col)

                df_after, changed = probabilistic_resolve(df, class_col, ALPHA, rng)
                after = conflict_stats(df_after, class_col)

                suffix = f"_prob_a{int(round(ALPHA*100)):02d}"
                out_name = f"{view_name}{suffix}"

                print(f"\n=== DATASET_ID={ds_id} | VIEW='{view_name}' | α={ALPHA} ===")
                print(f"- BEFORE: conflicts={before['conflicting_rows']} rows in {before['conflicting_groups']} groups")
                print(f"- AFTER : conflicts={after['conflicting_rows']} rows in {after['conflicting_groups']} groups")
                print(f"- changed rows (class reassigned): {changed}")

                if not DRY_RUN:
                    create_materialized_table(conn, out_name, df_after)

                    desc = (f"probabilistic resolution α={ALPHA}; "
                            f"changed={changed}; "
                            f"before: {before['conflicting_rows']} rows/{before['conflicting_groups']} groups; "
                            f"after: {after['conflicting_rows']} rows/{after['conflicting_groups']} groups")
                    new_id = insert_into_datasets(conn, out_name, desc)

                    print(f"  -> zapisano tabelę '{out_name}' oraz dodano wpis w datasets (dataset_id={new_id}).")
                else:
                    print("  [DRY_RUN] Pominę zapis tabeli i wpis do datasets.")

            if not DRY_RUN:
                conn.commit()
                print("\nGotowe: wszystkie wyniki zapisane.")
            else:
                conn.rollback()
                print("\nDRY_RUN: wycofano transakcję — nic nie zapisano.")
        except Exception as e:
            conn.rollback()
            raise

if __name__ == "__main__":
    main()
