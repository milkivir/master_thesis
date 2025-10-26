import sqlite3
import re
from typing import List, Optional

DB_PATH = r"D:\US\mgr\praca mgr\db\mgr.db"

def get_columns(conn, obj: str) -> List[str]:

    try:
        rows = conn.execute(f'PRAGMA table_info("{obj}")').fetchall()
        if rows:
            return [r[1] for r in rows]
    except sqlite3.OperationalError:
        pass
    cur = conn.execute(f'SELECT * FROM "{obj}" LIMIT 1')
    return [d[0] for d in cur.description]

def has_column(conn, obj: str, col: str) -> bool:
    cols = get_columns(conn, obj)
    return col in cols

def detect_class_col(conn, obj: str) -> Optional[str]:
    if has_column(conn, obj, "class_bin"):
        return "class_bin"
    if has_column(conn, obj, "class"):
        return "class"
    return None

def count_rows(conn, obj: str) -> int:
    return conn.execute(f'SELECT COUNT(*) FROM "{obj}"').fetchone()[0]

def count_cols(conn, obj: str) -> int:
    return len(get_columns(conn, obj))

def count_nulls_total(conn, obj: str) -> int:
    cols = get_columns(conn, obj)
    if not cols:
        return 0
    expr = " + ".join([f"SUM(CASE WHEN {quote(c)} IS NULL THEN 1 ELSE 0 END)" for c in cols])
    sql = f'SELECT {expr} FROM "{obj}"'
    return conn.execute(sql).fetchone()[0] or 0

def quote(col: str) -> str:
    return '"' + col.replace('"', '""') + '"'

def base_object_of(conn, name: str) -> str:
    row = conn.execute("SELECT type, sql FROM sqlite_master WHERE name=?", (name,)).fetchone()
    if not row:
        return name
    typ, sql = row
    if typ == "table":
        return name
    if sql:
        m = re.search(r'\bFROM\s+["\[]?([A-Za-z0-9_]+)', sql, flags=re.IGNORECASE)
        if m:
            return m.group(1)
    return name

def removed_from_desc(desc: Optional[str]) -> str:
    if not desc:
        return ""
    m = re.search(r'REMOVED:\s*(.*)$', desc, flags=re.IGNORECASE)
    return m.group(1).strip() if m else ""

def list_distinct_values(conn, obj: str, col: str, limit: int = 5) -> str:
    sql = f'SELECT DISTINCT {quote(col)} FROM "{obj}" ORDER BY {quote(col)} LIMIT {limit}'
    vals = [str(r[0]) for r in conn.execute(sql)]
    return ", ".join(vals)

def declared_type(conn, obj: str, col: str) -> str:

    rows = conn.execute(f'PRAGMA table_info("{obj}")').fetchall()
    for r in rows:
        if r[1] == col:
            return (r[2] or "").strip()
    return ""

def count_distinct(conn, obj: str, col: str) -> int:
    sql = f'SELECT COUNT(DISTINCT {quote(col)}) FROM "{obj}"'
    return conn.execute(sql).fetchone()[0]

def count_missing(conn, obj: str, col: str) -> int:
    sql = f'SELECT SUM(CASE WHEN {quote(col)} IS NULL THEN 1 ELSE 0 END) FROM "{obj}"'
    res = conn.execute(sql).fetchone()[0]
    return int(res or 0)

def conflict_stats(conn, obj: str, feature_cols: List[str], class_col: Optional[str]):
    """
    Zwraca: unique_feature_rows, conflicting_groups, conflicting_rows, conflict_pct
    """
    n_rows = count_rows(conn, obj)
    if n_rows == 0 or not feature_cols:
        return 0, 0, 0, 0.0


    feat_list = ", ".join(quote(c) for c in feature_cols)
    unique_sql = f'SELECT COUNT(*) FROM (SELECT DISTINCT {feat_list} FROM "{obj}")'
    unique_feature_rows = conn.execute(unique_sql).fetchone()[0]

    if not class_col:

        return unique_feature_rows, 0, 0, 0.0


    g_sql = f'''
    WITH g AS (
      SELECT {feat_list},
             COUNT(*) AS cnt,
             COUNT(DISTINCT {quote(class_col)}) AS dc
      FROM "{obj}"
      GROUP BY {feat_list}
    )
    SELECT
      COALESCE(SUM(CASE WHEN dc>1 THEN 1 END),0) AS conflicting_groups,
      COALESCE(SUM(CASE WHEN dc>1 THEN cnt END),0) AS conflicting_rows
    FROM g;
    '''
    conflicting_groups, conflicting_rows = conn.execute(g_sql).fetchone()
    conflict_pct = (100.0 * conflicting_rows / n_rows) if n_rows else 0.0
    return unique_feature_rows, conflicting_groups, conflicting_rows, conflict_pct


conn = sqlite3.connect(DB_PATH)
conn.execute("PRAGMA foreign_keys = ON;")


conn.executescript("""
BEGIN;

DROP TABLE IF EXISTS dataset_analysis;
CREATE TABLE dataset_analysis (
  dataset_id INTEGER PRIMARY KEY,
  object_name TEXT NOT NULL,
  base_object TEXT NOT NULL,
  n_rows INTEGER NOT NULL,
  n_cols INTEGER NOT NULL,
  nulls_total INTEGER NOT NULL,
  unique_feature_rows INTEGER NOT NULL,
  conflicting_groups INTEGER NOT NULL,
  conflicting_rows INTEGER NOT NULL,
  conflict_pct REAL NOT NULL,
  removed_columns TEXT,
  FOREIGN KEY(dataset_id) REFERENCES datasets(dataset_id)
);

DROP TABLE IF EXISTS dataset_column_profile;
CREATE TABLE dataset_column_profile (
  dataset_id INTEGER NOT NULL,
  object_name TEXT NOT NULL,
  column_name TEXT NOT NULL,
  declared_type TEXT,
  n_unique INTEGER NOT NULL,
  n_missing INTEGER NOT NULL,
  sample_values TEXT,
  PRIMARY KEY (dataset_id, object_name, column_name),
  FOREIGN KEY(dataset_id) REFERENCES datasets(dataset_id)
);

COMMIT;
""")


datasets = conn.execute("SELECT dataset_id, name, description FROM datasets ORDER BY dataset_id").fetchall()

for ds_id, obj_name, desc in datasets:

    class_col = detect_class_col(conn, obj_name)


    cols = get_columns(conn, obj_name)


    skip = {"row_id", "dataset_id"}
    if class_col:
        skip.add(class_col)
    feature_cols = [c for c in cols if c not in skip]


    n_rows = count_rows(conn, obj_name)
    n_cols = len(cols)
    nulls_total = count_nulls_total(conn, obj_name)
    unique_feat_rows, conf_groups, conf_rows, conf_pct = conflict_stats(conn, obj_name, feature_cols, class_col)


    base_obj = base_object_of(conn, obj_name)


    removed_cols_txt = removed_from_desc(desc)


    conn.execute("""
      INSERT INTO dataset_analysis
      (dataset_id, object_name, base_object, n_rows, n_cols, nulls_total,
       unique_feature_rows, conflicting_groups, conflicting_rows, conflict_pct, removed_columns)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (ds_id, obj_name, base_obj, n_rows, n_cols, nulls_total,
          unique_feat_rows, conf_groups, conf_rows, round(conf_pct, 10), removed_cols_txt))


    for c in cols:
        decl = declared_type(conn, obj_name, c)
        nuniq = count_distinct(conn, obj_name, c)
        nmiss = count_missing(conn, obj_name, c)
        sample = list_distinct_values(conn, obj_name, c, limit=5)
        conn.execute("""
          INSERT INTO dataset_column_profile
          (dataset_id, object_name, column_name, declared_type, n_unique, n_missing, sample_values)
          VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (ds_id, obj_name, c, decl, nuniq, nmiss, sample))

conn.commit()


print("== dataset_analysis ==")
for row in conn.execute("SELECT * FROM dataset_analysis ORDER BY dataset_id"):
    print(row)

print("\n== dataset_column_profile (pierwsze 10) ==")
for row in conn.execute("SELECT * FROM dataset_column_profile ORDER BY dataset_id, object_name, column_name LIMIT 10"):
    print(row)

conn.close()
