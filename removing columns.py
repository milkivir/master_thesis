import sqlite3

DB_PATH = r"D:\US\mgr\praca mgr\db\mgr.db"


def q(name: str) -> str:
    return '"' + name.replace('"','""') + '"'

def get_cols(conn, obj):

    cols = [r[1] for r in conn.execute(f"PRAGMA table_info({q(obj)});").fetchall()]
    if cols:
        return cols
    cur = conn.execute(f"SELECT * FROM {q(obj)} LIMIT 0;")
    return [d[0] for d in cur.description]

def create_view_drop(conn, base, view_name, cols_to_drop):
    base_cols = get_cols(conn, base)
    keep = [c for c in base_cols if c not in cols_to_drop]
    if not keep:
        raise ValueError(f"Po usunięciu {cols_to_drop} nic nie zostaje do SELECT w {view_name}")
    select_list = ", ".join(q(c) for c in keep)
    conn.executescript(f"""
        DROP VIEW IF EXISTS {q(view_name)};
        CREATE VIEW {q(view_name)} AS
        SELECT {select_list}
        FROM {q(base)};
    """)
    print(f"OK: {view_name} (usunięto: {', '.join(cols_to_drop)})")

def register_dataset(conn, name, description):
    conn.execute("""
        INSERT INTO datasets(name, description)
        SELECT ?, ?
        WHERE NOT EXISTS (SELECT 1 FROM datasets WHERE name = ?)
    """, (name, description, name))

def summarize(conn, name):
    cols = get_cols(conn, name)
    class_col = "class_bin" if "class_bin" in cols else ("class" if "class" in cols else None)
    cond_cols = [c for c in cols if c not in {"row_id","dataset_id",class_col}]
    n_rows = conn.execute(f"SELECT COUNT(*) FROM {q(name)};").fetchone()[0]
    n_cols = len(cols)
    nulls = 0
    for c in cols:
        nulls += conn.execute(
            f'SELECT SUM(CASE WHEN {q(c)} IS NULL THEN 1 ELSE 0 END) FROM {q(name)};'
        ).fetchone()[0] or 0
    if cond_cols:
        gb = ", ".join(q(c) for c in cond_cols)
        conflicting_groups = conn.execute(f"""
            SELECT COUNT(*) FROM (
              SELECT COUNT(DISTINCT {q(class_col)}) AS dc
              FROM {q(name)}
              GROUP BY {gb}
              HAVING dc > 1
            )
        """).fetchone()[0]
        conflicting_rows = conn.execute(f"""
            SELECT COALESCE(SUM(cnt),0) FROM (
              SELECT COUNT(*) AS cnt, COUNT(DISTINCT {q(class_col)}) AS dc
              FROM {q(name)}
              GROUP BY {gb}
              HAVING dc > 1
            )
        """).fetchone()[0] or 0
    else:
        conflicting_groups = 0
        conflicting_rows = 0
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS dataset_summary(
          table_name TEXT PRIMARY KEY,
          n_rows INTEGER,
          n_cols INTEGER,
          nulls_total INTEGER,
          conflicting_groups INTEGER,
          conflicting_rows INTEGER
        );
    """)
    conn.execute("""
        INSERT INTO dataset_summary(table_name,n_rows,n_cols,nulls_total,conflicting_groups,conflicting_rows)
        VALUES(?,?,?,?,?,?)
        ON CONFLICT(table_name) DO UPDATE SET
          n_rows=excluded.n_rows,
          n_cols=excluded.n_cols,
          nulls_total=excluded.nulls_total,
          conflicting_groups=excluded.conflicting_groups,
          conflicting_rows=excluded.conflicting_rows
    """, (name, n_rows, n_cols, nulls, conflicting_groups, conflicting_rows))


with sqlite3.connect(DB_PATH) as conn:
    base_bc = "breast_cancer_encoded"
    cols_bc = get_cols(conn, base_bc)

    meno_cols   = [c for c in cols_bc if c.startswith("menopause_")]
    caps_cols   = [c for c in cols_bc if c.startswith("node_caps_")]
    breast_cols = [c for c in cols_bc if c.startswith("breast_") and not c.startswith("breast_quad_")]
    quad_cols   = [c for c in cols_bc if c.startswith("breast_quad_")]
    irra_cols   = [c for c in cols_bc if c.startswith("irradiat_")]

    views_bc = [
        ("v_bc_enc_drop_age",            ["age_ord"],                         "breast_cancer_encoded: removed age_ord"),
        ("v_bc_enc_drop_menopause_all",  meno_cols,                           "breast_cancer_encoded: removed menopause (all dummies)"),
        ("v_bc_enc_drop_breast_quad",    quad_cols,                           "breast_cancer_encoded: removed breast_quad (all dummies)"),
        ("v_bc_enc_drop_meno_irr",       meno_cols + irra_cols,               "breast_cancer_encoded: removed menopause + irradiat"),
    ]
    for vname, drops, desc in views_bc:
        create_view_drop(conn, base_bc, vname, drops)
        register_dataset(conn, vname, desc)

    base_ly = "lymphography"
    cols_ly = get_cols(conn, base_ly)
    protect = {"row_id","dataset_id","class"}

    def drop_safe(*names):
        return [c for c in names if c in cols_ly and c not in protect]

    views_ly = [
        ("v_ly_drop_lymphatics",          drop_safe("lymphatics"),                                           "lymphography: removed lymphatics"),
        ("v_ly_drop_nodes_dimin_enlar",   drop_safe("lym_nodes_dimin","lym_nodes_enlar"),                     "lymphography: removed lym_nodes_dimin + lym_nodes_enlar"),
        ("v_ly_drop_changes_block",       drop_safe("changes_in_node","changes_in_stru","changes_in_lym"),    "lymphography: removed changes_in_node/stru/lym"),
        ("v_ly_drop_defect_and_excl",     drop_safe("defect_in_node","exclusion_of_no"),                      "lymphography: removed defect_in_node + exclusion_of_no"),
    ]
    for vname, drops, desc in views_ly:
        create_view_drop(conn, base_ly, vname, drops)
        register_dataset(conn, vname, desc)

    to_sum = [base_bc, base_ly] + [v[0] for v in views_bc] + [v[0] for v in views_ly]
    for name in to_sum:
        summarize(conn, name)

    conn.commit()

print("Utworzono widoki i dodano wpisy do datasets.")
