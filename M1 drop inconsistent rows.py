import sqlite3
import pandas as pd

DB_PATH = r"D:\US\mgr\praca mgr\db\mgr.db"
SOURCE_ID_MIN, SOURCE_ID_MAX = 4, 9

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

def drop_conflicts(df, feats, class_col):
    if not feats:
        return df.copy()
    grp = df.groupby(feats, dropna=False)[class_col].nunique()
    conflict_keys = set(k for k, n in grp.items() if n > 1)
    if not conflict_keys:
        return df.copy()
    key_tuples = list(zip(*[df[c] for c in feats]))
    mask = [tuple(k) not in conflict_keys for k in key_tuples]
    return df.loc[mask].reset_index(drop=True)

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

        cleaned = drop_conflicts(df, feats, class_col)

        new_name = f"{src_name}_m1_drop"
        new_id = next_dataset_id(conn)

        if "dataset_id" in cleaned.columns:
            cleaned["dataset_id"] = new_id
        else:
            cleaned.insert(0, "dataset_id", new_id)

        cleaned.to_sql(new_name, conn, if_exists="replace", index=False)
        try:
            conn.execute(f'CREATE INDEX IF NOT EXISTS idx_{new_name}_rowid ON "{new_name}"(row_id);')
            conn.execute(f'CREATE INDEX IF NOT EXISTS idx_{new_name}_class ON "{new_name}"("{class_col}");')
        except Exception:
            pass

        desc = f"clean M1: drop conflicts; source={src_name}; features={len(feats)}"
        conn.execute("INSERT INTO datasets(dataset_id, name, description) VALUES (?, ?, ?);",
                     (new_id, new_name, desc))
        conn.commit()

        removed = len(df) - len(cleaned)
        print(f"[{src_name}] -> {new_name} | {len(df)} → {len(cleaned)} (usunieto {removed}) | new dataset_id={new_id}")

    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    except Exception:
        pass
    conn.close()

if __name__ == "__main__":
    main()
