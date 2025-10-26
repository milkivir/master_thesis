import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind
from sqlalchemy import create_engine
import pingouin as pg


DB_PATH = r"D:/US/mgr/praca mgr/db/mgr.db"
engine = create_engine(f"sqlite:///{DB_PATH}")
cv = pd.read_sql("SELECT * FROM cv_results", engine)


for col in [c for c in cv.columns if "_mean" in c]:
    cv[col] = (
        cv[col]
        .astype(str)
        .str.replace("%", "", regex=False)
        .str.replace(",", ".", regex=False)
        .replace(["None", "nan", "NaN", ""], np.nan)
    )
    cv[col] = pd.to_numeric(cv[col], errors="coerce")
    if cv[col].max() > 1:
        cv[col] /= 100

metric = "accuracy_mean"


def detect_family(name):
    n = str(name).lower()
    if "breast" in n or "bc_" in n:
        return "breast"
    if "lympho" in n or "ly_" in n:
        return "lympho"
    return None


def detect_method(dataset_id, name):
    if dataset_id in [2, 3]:
        return "RAW"
    elif 4 <= dataset_id <= 9:
        return "INCONSISTENT"
    elif 10 <= dataset_id <= 15:
        return "M1"
    elif 16 <= dataset_id <= 21:
        return "M2"
    elif 22 <= dataset_id <= 27:
        return "M3"
    else:
        n = str(name).lower()
        if "raw" in n or "encoded" in n:
            return "RAW"
        if "incons" in n:
            return "INCONSISTENT"
        if "m1" in n:
            return "M1"
        if "m2" in n:
            return "M2"
        if "m3" in n:
            return "M3"
        return None


cv["family"] = cv["object_name"].apply(detect_family)
cv["method"] = cv.apply(lambda r: detect_method(r["dataset_id"], r["object_name"]), axis=1)

print("\n=== A1: M1 vs M2 vs M3 ===")
a1_results = []
for fam in ["breast", "lympho"]:
    for model in ["RF", "MLP"]:
        subset = cv[
            (cv["family"] == fam)
            & (cv["model_type"] == model)
            & (cv["method"].isin(["M1", "M2", "M3"]))
        ]
        if subset["method"].nunique() >= 3:
            aov = pg.anova(dv=metric, between="method", data=subset, detailed=True)
            posthoc = pg.pairwise_tests(dv=metric, between="method", data=subset, padjust="bonf")
            print(f"\n📈 {fam.upper()} – {model}")
            print(aov[["Source", "F", "p-unc", "np2"]])
            print(posthoc[["A", "B", "T", "p-corr", "hedges"]])
            a1_results.append(
                {
                    "family": fam,
                    "model": model,
                    "p": aov.loc[0, "p-unc"],
                    "sig": "Yes" if aov.loc[0, "p-unc"] < 0.05 else "No",
                }
            )

sns.boxplot(
    data=cv[cv["method"].isin(["M1", "M2", "M3"])],
    x="method",
    y=metric,
    hue="model_type",
    palette="Set2",
)
plt.title("A1: Porównanie metod czyszczenia (M1–M3)")
plt.tight_layout()
plt.show()

from scipy.stats import ttest_1samp

print("\n=== A2: RAW vs M1 / M2 / M3 (one-sample t-test) ===")
a2_results = []

for fam in ["breast", "lympho"]:
    for model in ["RF", "MLP"]:
        raw = cv[
            (cv["family"] == fam)
            & (cv["model_type"] == model)
            & (cv["method"] == "RAW")
        ][metric].dropna()

        if raw.empty:
            continue

        raw_val = raw.mean()
        for method in ["M1", "M2", "M3"]:
            clean = cv[
                (cv["family"] == fam)
                & (cv["model_type"] == model)
                & (cv["method"] == method)
            ][metric].dropna()
            if len(clean) > 1:
                t_stat, p_val = ttest_1samp(clean, popmean=raw_val)
                a2_results.append({
                    "family": fam,
                    "model": model,
                    "comparison": f"{fam}-{model}: RAW({raw_val:.3f}) vs {method}",
                    "method": method,
                    "raw_acc": raw_val,
                    "clean_mean": clean.mean(),
                    "t_stat": round(t_stat, 4),
                    "p": round(p_val, 6),
                    "sig": "Yes" if p_val < 0.05 else "No"
                })

a2_df = pd.DataFrame(a2_results)
if a2_df.empty:
    print("⚠️ Brak danych do testu A2 – sprawdź dane RAW i M1–M3.")
else:
    print(a2_df[["family", "model", "method", "t_stat", "p", "sig"]])

    for fam in ["breast", "lympho"]:
        fam_data = a2_df[a2_df["family"] == fam]
        plt.figure(figsize=(8, 5))
        sns.barplot(data=fam_data, x="method", y="clean_mean", hue="model", palette="Set2")
        plt.axhline(
            fam_data["raw_acc"].mean(),
            color="red", linestyle="--", label="RAW baseline"
        )
        plt.title(f"A2: Porównanie metod czyszczenia vs RAW – {fam.capitalize()}")
        plt.ylabel("Średnia dokładność (accuracy_mean)")
        plt.legend()
        plt.tight_layout()
        plt.show()


print("\n=== B1: RF vs MLP ===")
b1_results = []
for fam in ["breast", "lympho"]:
    for method in ["RAW", "INCONSISTENT", "M1", "M2", "M3"]:
        rf = cv[
            (cv["family"] == fam)
            & (cv["model_type"] == "RF")
            & (cv["method"] == method)
        ][metric].dropna()
        mlp = cv[
            (cv["family"] == fam)
            & (cv["model_type"] == "MLP")
            & (cv["method"] == method)
        ][metric].dropna()
        if len(rf) > 1 and len(mlp) > 1:
            t_stat, p_val = ttest_ind(rf, mlp, equal_var=False)
            b1_results.append(
                {
                    "family": fam,
                    "method": method,
                    "p": round(p_val, 6),
                    "sig": "Yes" if p_val < 0.05 else "No",
                }
            )
print(pd.DataFrame(b1_results))

print("\n=== C1: INCONSISTENT vs M1–M3 ===")
c1_results = []
for fam in ["breast", "lympho"]:
    for model in ["RF", "MLP"]:
        inc = cv[
            (cv["family"] == fam)
            & (cv["model_type"] == model)
            & (cv["method"] == "INCONSISTENT")
        ][metric].dropna()
        cleaned = cv[
            (cv["family"] == fam)
            & (cv["model_type"] == model)
            & (cv["method"].isin(["M1", "M2", "M3"]))
        ][metric].dropna()
        if len(inc) > 1 and len(cleaned) > 1:
            t_stat, p_val = ttest_ind(cleaned, inc, equal_var=False)
            c1_results.append(
                {
                    "family": fam,
                    "model": model,
                    "p": round(p_val, 6),
                    "sig": "Yes" if p_val < 0.05 else "No",
                }
            )
print(pd.DataFrame(c1_results))

print("\n=== D1: Dwuczynnikowa ANOVA ===")
subset = cv[cv["method"].isin(["RAW", "M1", "M2", "M3"])].copy()
aov2 = pg.anova(dv=metric, between=["model_type", "method"], data=subset, detailed=True)
print(aov2[["Source", "F", "p-unc", "np2"]])

plt.figure(figsize=(8, 5))
sns.pointplot(data=subset, x="method", y=metric, hue="model_type", dodge=True, markers=["o", "s"])
plt.title("D1: Średnie accuracy dla metod czyszczenia (RF vs MLP)")
plt.ylabel("accuracy_mean")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=subset[subset["family"] == "breast"],
    x="method",
    y=metric,
    hue="model_type",
    palette="Set2",
)
plt.title("D1: Breast Cancer – wpływ modelu i metody")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=subset[subset["family"] == "lympho"],
    x="method",
    y=metric,
    hue="model_type",
    palette="Set3",
)
plt.title("D1: Lymphography – wpływ modelu i metody")
plt.tight_layout()
plt.show()
