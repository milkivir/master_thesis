import sqlite3, numpy as np, pandas as pd

DB_PATH = r"D:\US\mgr\praca mgr\db\mgr.db"
SOURCE_ID_MIN, SOURCE_ID_MAX = 4, 9
SEED = 123456

rng = np.random.default_rng(SEED)

def get_sources(conn):
    rows = conn.execute("""
        SELECT dataset_id, name
        FROM datasets
        WHERE dataset_id BETWEEN ? AND ?
        ORDER BY dataset_id
    """, (SOURCE_ID_MIN, SOURCE_ID_MAX)).fetchall()
    return [(r[0], r[1]) for r in rows]

def detect_class_col(cols):
    if "class_bin" in cols: return "class_bin"
    if "class" in cols:     return "class"
    raise ValueError("Nie znaleziono kolumny klasy (class_bin ani class).")

def feature_cols(cols, class_col):
    skip = {class_col, "row_id", "dataset_id"}
    return [c for c in cols if c not in skip]

def resolve_majority(df: pd.DataFrame, feats, class_col: str) -> pd.DataFrame:
    out = df.copy()
    if not feats:

        counts = out[class_col].value_counts()
        maxc = counts.max()
        winners = counts[counts == maxc].index.to_list()
        winner = winners[0] if len(winners) == 1 else rng.choice(winners)
        out[class_col] = winner
        return out

    def pick_mode(series: pd.Series):
        counts = series.value_counts()
        maxc = counts.max()
        winners = counts[counts == maxc].index.to_list()
        return winners[0] if len(winners) == 1 else rng.choice(winners)

    modes = (
        out.groupby(feats, dropna=False)[class_col]
           .agg(pick_mode)
           .rename("resolved_class")
           .reset_index()
    )
    out = out.merge(modes, on=feats, how="left")
    out[class_col] = out["resolved_class"]
    out.drop(columns=["resolved_class"], inplace=True)
    return out

def next_dataset_id(conn):
    val = conn.execute("SELECT COALESCE(MAX(dataset_id), 0) FROM datasets;").fetchone()[0]
    return int(val) + 1

def main():
    conn = sqlite3.connect(DB_PATH, timeout=60)
    conn.execute("PRAGMA foreign_keys=ON;")
    sources = get_sources(conn)
    if not sources:
        print("Brak źródeł w datasets (id 4–9).")
        return

    for src_id, src_name in sources:
        df = pd.read_sql_query(f'SELECT * FROM "{src_name}"', conn)
        class_col = detect_class_col(df.columns)
        feats = feature_cols(df.columns, class_col)

        resolved = resolve_majority(df, feats, class_col)

        assert len(resolved) == len(df), "Majority method should not change row count!"
        changed = (resolved[class_col] != df[class_col]).sum()
        print(f"Zmian klas: {changed} / {len(df)} ( {changed/len(df):.1%} )")

        new_name = f"{src_name}_m2_majority"
        new_id = next_dataset_id(conn)

        if "dataset_id" in resolved.columns:
            resolved["dataset_id"] = new_id
        else:
            resolved.insert(0, "dataset_id", new_id)
            

        resolved.to_sql(new_name, conn, if_exists="replace", index=False)
        try:
            conn.execute(f'CREATE INDEX IF NOT EXISTS idx_{new_name}_rowid ON "{new_name}"(row_id);')
            conn.execute(f'CREATE INDEX IF NOT EXISTS idx_{new_name}_class ON "{new_name}"("{class_col}");')
        except Exception:
            pass

        desc = f"clean M2: majority (ties random); source={src_name}; features={len(feats)}; seed={SEED}"
        conn.execute("INSERT INTO datasets(dataset_id, name, description) VALUES (?, ?, ?);",
                     (new_id, new_name, desc))
        conn.commit()

        changed = (resolved[class_col] != df[class_col]).sum()
        print(f"[{src_name}] -> {new_name} | wierszy {len(resolved)} (zmieniono klas w {changed}) | new dataset_id={new_id}")

    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    except Exception:
        pass
    conn.close()

if __name__ == "__main__":
    main()

