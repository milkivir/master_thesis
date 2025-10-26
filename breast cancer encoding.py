import sqlite3
import pandas as pd
import numpy as np
import re

DB_PATH = r"D:\US\mgr\praca mgr\db\mgr.db"
SOURCE_TABLE = "breast_cancer"
TARGET_TABLE = "breast_cancer_encoded"
TARGET_DATASET_ID = 3

conn = sqlite3.connect(DB_PATH)

q = """
SELECT
  "age","menopause","tumor-size","inv-nodes","node-caps",
  "deg-malig","breast","breast-quad","irradiat","class",
  "row_id"
FROM breast_cancer
"""
df = pd.read_sql_query(q, conn)
df = df.applymap(lambda x: np.nan if str(x).strip() == "?" else (str(x).strip() if isinstance(x,str) else x))

def ordinal_map_from_ranges(series: pd.Series) -> dict:
    uniq = sorted(
        {str(x).strip() for x in series.dropna().unique()},
        key=lambda s: float(s.split("-", 1)[0]) if "-" in s else float(s)
    )
    return {label: i+1 for i, label in enumerate(uniq)}

def apply_map(series: pd.Series, mapping: dict) -> pd.Series:
    return series.map(mapping).astype("Int64")

age_order = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79"]
age_map = {lab: i+1 for i, lab in enumerate(age_order)}
df["age_ord"] = apply_map(df["age"], age_map)

tumor_map = ordinal_map_from_ranges(df["tumor-size"])
invnodes_map = ordinal_map_from_ranges(df["inv-nodes"])

df["tumor_size_ord"] = apply_map(df["tumor-size"], tumor_map)
df["inv_nodes_ord"]  = apply_map(df["inv-nodes"], invnodes_map)

df["deg_malig_num"] = pd.to_numeric(df["deg-malig"], errors="coerce").astype("Int64")

nominal_cols = ["menopause","node-caps","breast","breast-quad","irradiat"]
dummies = pd.get_dummies(
    df[nominal_cols].astype("category"),
    prefix=[re.sub(r"\W","_", c) for c in nominal_cols]
)
dummies.columns = [re.sub(r"\W","_", c) for c in dummies.columns]

class_map = {"recurrence-events": 1, "no-recurrence-events": 0}
class_bin = df["class"].str.lower().map(class_map).fillna(0).astype(int)

num_ord_cols = ["age_ord", "tumor_size_ord", "inv_nodes_ord", "deg_malig_num"]
final_df = pd.concat([df[num_ord_cols], dummies], axis=1)

for c in num_ord_cols:
    final_df[c] = pd.to_numeric(final_df[c], errors="coerce")
    final_df[c] = final_df[c].fillna(final_df[c].median())

final_df["class_bin"] = class_bin
final_df["dataset_id"] = TARGET_DATASET_ID
final_df["row_id"] = pd.to_numeric(df["row_id"], errors="coerce").astype("Int64")

ordered_cols = (["row_id","dataset_id"] + num_ord_cols + list(dummies.columns) + ["class_bin"])
final_df = final_df[ordered_cols]

ddl_cols = []
ddl_cols += ['"row_id" INTEGER PRIMARY KEY']
ddl_cols += ['"dataset_id" INTEGER NOT NULL']
ddl_cols += [f'"{c}" INTEGER' for c in ["age_ord","tumor_size_ord","inv_nodes_ord","deg_malig_num"]]
ddl_cols += [f'"{c}" INTEGER' for c in dummies.columns]
ddl_cols += ['"class_bin" INTEGER']

create_sql = f"""
DROP TABLE IF EXISTS {TARGET_TABLE};
CREATE TABLE {TARGET_TABLE} (
  {", ".join(ddl_cols)}
);
"""
conn.executescript(create_sql)

final_df.to_sql(TARGET_TABLE, conn, if_exists="append", index=False)

conn.execute(f'CREATE INDEX IF NOT EXISTS idx_{TARGET_TABLE}_class ON {TARGET_TABLE}(class_bin);')
conn.execute(f'CREATE INDEX IF NOT EXISTS idx_{TARGET_TABLE}_dataset ON {TARGET_TABLE}(dataset_id);')

rows = conn.execute(f"SELECT COUNT(*) FROM {TARGET_TABLE};").fetchone()[0]
print("Zapisano wierszy:", rows)

conn.close()
