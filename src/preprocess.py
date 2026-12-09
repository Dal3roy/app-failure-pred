"""COM774 CW1 - Data pipeline: cleaning + pre-processing of the job-failure dataset.

Stage A (deterministic cleaning, safe before the split): ids, types, units, labels, duplicates,
          impossible values/sentinels.
Stage B (learned transforms, fit on TRAIN only to avoid leakage): split, imputation,
          outlier flag, feature engineering, scaling.
Run:  python inject_anomalies.py && python preprocess.py
"""
import json, re
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

BLUE, ORANGE, GREY, GREEN = "#2B5C8A", "#D9822B", "#8A8F98", "#3C8D5A"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "figure.dpi": 150})
LOGC = ["network_log10_MBps", "local_IO_log10_MBps", "NFS_IO_log10_MBps"]
BASE = ["memory_GB"] + LOGC
log = {}

raw = pd.read_csv("data/jobs_raw_dirty.csv", dtype=str)       # read everything as text, convert deliberately
df = raw.copy()
log["raw_rows"], log["raw_cols"] = raw.shape
raw_num = {c: pd.to_numeric(raw[c], errors="coerce") for c in BASE}
log["raw_missing_cells"] = int(raw.isna().sum().sum())
log["raw_missing_by_col"] = {k: int(v) for k, v in raw.isna().sum().items() if v > 0}
log["raw_exact_duplicates"] = int(raw.duplicated().sum())

# ================================================================ STAGE A
# A1. job_id: one canonical format ------------------------------------------------
log["job_id_nonstandard"] = int((~raw["job_id"].str.fullmatch(r"jobID\d+")).sum())
df["job_id"] = "jobID" + df["job_id"].str.extract(r"(\d+)")[0]
assert df["job_id"].notna().all()

# A2. memory: text with units -> numeric GB ---------------------------------------
def parse_mem(v):
    if pd.isna(v):
        return np.nan
    m = re.fullmatch(r"\s*([\d,]*\.?\d+)\s*(gb|mb)?\s*", str(v).lower())
    if not m:
        return np.nan
    x = float(m.group(1).replace(",", ""))
    return x / 1024 if m.group(2) == "mb" else x
log["memory_text_values"] = int(raw["memory_GB"].str.contains(r"[A-Za-z]", na=False).sum())
df["memory_GB"] = df["memory_GB"].map(parse_mem)
for c in LOGC:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# A3. target label: many spellings -> 0/1; missing label rows cannot be imputed ----------
lab = {"1": 1, "1.0": 1, "yes": 1, "true": 1, "failed": 1, "0": 0, "0.0": 0, "no": 0, "false": 0, "ok": 0}
log["label_variants_before"] = int(raw["failed"].dropna().nunique())
log["label_nonbinary_spellings"] = int((~raw["failed"].dropna().isin(["0", "1"])).sum())
df["failed"] = df["failed"].str.strip().str.lower().map(lab)
log["label_unmapped"] = int(df["failed"].isna().sum() - raw["failed"].isna().sum())

# A4. duplicates (after ids/types are canonical, so near-duplicates become visible) ------
n0 = len(df); df = df.drop_duplicates(); log["dropped_exact_dups"] = n0 - len(df)
n1 = len(df); df = df.drop_duplicates(subset="job_id", keep="first"); log["dropped_near_dups"] = n1 - len(df)

# A5. rows with no label are unusable for supervised learning -> drop -------------------
log["dropped_missing_label"] = int(df["failed"].isna().sum())
df = df.dropna(subset=["failed"]).copy(); df["failed"] = df["failed"].astype(int)

# A6. impossible values / sentinels -> NaN (imputed later, never guessed here) -----------
rules = {"memory_GB": (df.memory_GB <= 0) | (df.memory_GB > 4096)}
for c in LOGC:
    rules[c] = (df[c] == -999) | (df[c] > 6) | (df[c] < -3.0001)
log["impossible_values"] = {}
for c, mask in rules.items():
    log["impossible_values"][c] = int(mask.sum()); df.loc[mask, c] = np.nan
log["impossible_total"] = int(sum(log["impossible_values"].values()))
log["rows_clean"] = len(df)
log["missing_after_stageA"] = {k: int(v) for k, v in df.isna().sum().items() if v > 0}
log["missing_after_stageA_total"] = int(df.isna().sum().sum())
df = df.reset_index(drop=True)
df.to_csv("data/jobs_cleaned_stageA.csv", index=False)

# ---- validation against the untouched original (only possible because anomalies were injected)
orig = pd.read_csv("data/train_data_original.csv").set_index("job_id")
chk = df.set_index("job_id")
common = orig.index.intersection(chk.index)
log["gt_rows_recovered"] = f"{len(common)}/{len(orig)}"
log["gt_label_agreement"] = round(float((orig.loc[common, "failed"] == chk.loc[common, "failed"]).mean()), 4)
for c in BASE:
    a, b = orig.loc[common, c], chk.loc[common, c]
    ok = b.notna()
    log[f"gt_{c}_match_where_not_missing"] = round(float(np.isclose(a[ok], b[ok], rtol=0.01, atol=0.01).mean()), 4)

# ================================================================ STAGE B
# B1. stratified split (8% positives -> keep the same failure rate in train and test) ---
train, test = train_test_split(df, test_size=0.2, stratify=df["failed"], random_state=774)
train, test = train.copy(), test.copy()
log["train_rows"], log["test_rows"] = len(train), len(test)
log["train_fail_rate"], log["test_fail_rate"] = round(train.failed.mean(), 4), round(test.failed.mean(), 4)

# B2. impute base measurements (median, fit on train) ---------------------------------
imp = SimpleImputer(strategy="median").fit(train[BASE])
log["impute_medians"] = {c: round(float(v), 3) for c, v in zip(BASE, imp.statistics_)}
for x in (train, test):
    x[BASE] = imp.transform(x[BASE])

# B3. outlier flag: IQR fence on log10(memory), learned from train ---------------------
lm = np.log10(train["memory_GB"]); q1, q3 = lm.quantile([.25, .75])
fence_log = q3 + 1.5 * (q3 - q1); log["memory_fence_GB"] = round(float(10 ** fence_log), 1)

def engineer(x):
    x = x.copy()
    x["log10_memory"] = np.log10(x["memory_GB"])
    x["is_high_memory"] = (x["log10_memory"] > fence_log).astype(int)          # kept, not removed: real large jobs
    x["nfs_active"] = (x["NFS_IO_log10_MBps"] > -3.0).astype(int)              # -3.0 is a detection floor
    loc, nfs = 10 ** x["local_IO_log10_MBps"], 10 ** x["NFS_IO_log10_MBps"]
    x["io_total_log10"] = np.log10(loc + nfs)
    x["local_io_share"] = loc / (loc + nfs)
    x["net_per_gb_log10"] = x["network_log10_MBps"] - x["log10_memory"]
    return x

train, test = engineer(train), engineer(test)
log["pct_high_memory_train"] = round(100 * train.is_high_memory.mean(), 2)
log["fail_rate_high_memory"] = round(float(train.loc[train.is_high_memory == 1, "failed"].mean()), 4)
log["fail_rate_nfs_active"] = round(float(train.loc[train.nfs_active == 1, "failed"].mean()), 4)
log["fail_rate_nfs_floor"] = round(float(train.loc[train.nfs_active == 0, "failed"].mean()), 4)
log["pct_nfs_floor"] = round(100 * float((df["NFS_IO_log10_MBps"].dropna() == -3.0).mean()), 1)

# B4. scale continuous features (fit on train); binary flags untouched -----------------
cont = ["log10_memory", "network_log10_MBps", "local_IO_log10_MBps", "NFS_IO_log10_MBps",
        "io_total_log10", "local_io_share", "net_per_gb_log10"]
binf = ["nfs_active", "is_high_memory"]
sc = StandardScaler().fit(train[cont])
def finish(x):
    out = pd.DataFrame(sc.transform(x[cont]), columns=cont, index=x.index)
    for b in binf:
        out[b] = x[b].values
    out["failed"] = x["failed"].values
    return out.reset_index(drop=True)
Xtr, Xte = finish(train), finish(test)
Xtr.to_csv("data/train_processed.csv", index=False); Xte.to_csv("data/test_processed.csv", index=False)
joblib.dump({"imputer": imp, "scaler": sc, "fence_log": fence_log, "cont": cont, "bin": binf}, "data/preprocessor.joblib")
log["n_features_final"] = len(cont) + len(binf)
log["remaining_nans"] = int(Xtr.isna().sum().sum() + Xte.isna().sum().sum())
log["dropped_cols"] = ["job_id (identifier)", "memory_GB (replaced by log10_memory)"]

# B5. baseline models: is the prepared data usable? ------------------------------------
X, y = Xtr.drop(columns="failed"), Xtr["failed"]; Xt, yt = Xte.drop(columns="failed"), Xte["failed"]
base = {}
for n, m in [("logreg", LogisticRegression(max_iter=1000, class_weight="balanced")), ("gbm", GradientBoostingClassifier(random_state=0))]:
    p = m.fit(X, y).predict_proba(Xt)[:, 1]
    base[n] = {"roc_auc": round(roc_auc_score(yt, p), 3), "pr_auc": round(average_precision_score(yt, p), 3)}
log["baseline"] = base; log["baseline_chance_pr"] = round(float(yt.mean()), 3)

# ================================================================ FIGURES
miss = (raw.isna().mean() * 100).sort_values(); miss = miss[miss > 0]
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.barh(miss.index, miss.values, color=BLUE)
for i, v in enumerate(miss.values): ax.text(v + .06, i, f"{v:.1f}%", va="center", fontsize=11)
ax.set_xlim(0, miss.max() * 1.2); ax.set_xlabel("% of rows missing"); ax.set_title("Missing values in the raw data")
fig.tight_layout(); fig.savefig("figures/f1_missing.png"); plt.close()

sent_total = int(sum(((raw_num[c] == -999).sum()) for c in LOGC))
issues = {"Memory as text with units": log["memory_text_values"],
          "Non-standard job_id format": log["job_id_nonstandard"],
          "Label spellings (10 → 2)": log["label_nonbinary_spellings"],
          "Missing values (cells)": log["raw_missing_cells"],
          "Duplicate rows": log["dropped_exact_dups"] + log["dropped_near_dups"],
          "Impossible / sentinel values": log["impossible_total"],
          "Rows with no label": int(raw["failed"].isna().sum())}
log["issues_table"] = issues
s = pd.Series(issues).sort_values()
fig, ax = plt.subplots(figsize=(8.5, 4.6))
ax.barh(s.index, s.values, color=ORANGE)
for i, v in enumerate(s.values): ax.text(v + 25, i, f"{v:,}", va="center", fontsize=11)
ax.set_xlim(0, s.max() * 1.15); ax.set_xlabel("Cells / rows affected"); ax.set_title("Data-quality issues detected")
fig.tight_layout(); fig.savefig("figures/f2_issues.png"); plt.close()

fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
axs[0].hist(df["memory_GB"].dropna().clip(upper=df["memory_GB"].quantile(.995)), bins=60, color=GREY)
axs[0].set_title("memory_GB: heavily right-skewed"); axs[0].set_xlabel("GB (capped at 99.5th pct for display)"); axs[0].set_ylabel("jobs")
axs[1].hist(Xtr["log10_memory"], bins=60, color=GREEN)
axs[1].set_title("log10 + standardised"); axs[1].set_xlabel("z-score")
fig.tight_layout(); fig.savefig("figures/f3_memory.png"); plt.close()

cb = df["failed"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(5.2, 4.2))
bars = ax.bar(["success", "failed"], cb.values, color=[BLUE, ORANGE])
for b, v in zip(bars, cb.values): ax.text(b.get_x() + b.get_width() / 2, v + 250, f"{v:,}\n({v / cb.sum():.1%})", ha="center", fontsize=11)
ax.set_ylim(0, cb.max() * 1.2); ax.set_title("Target balance (cleaned)"); ax.set_ylabel("jobs")
fig.tight_layout(); fig.savefig("figures/f4_balance.png"); plt.close()
log["class_counts"] = {"success": int(cb[0]), "failed": int(cb[1])}

fig, ax = plt.subplots(figsize=(7.5, 4))
ax.hist(df["NFS_IO_log10_MBps"].dropna(), bins=70, color=BLUE)
ax.annotate(f"{log['pct_nfs_floor']}% of jobs sit at the\n−3.0 detection floor", xy=(-3, ax.get_ylim()[1] * .9), xytext=(-1.2, ax.get_ylim()[1] * .75),
            arrowprops=dict(arrowstyle="->", color=ORANGE), color=ORANGE, fontsize=13, fontweight="bold")
ax.set_xlabel("NFS_IO_log10_MBps"); ax.set_ylabel("jobs"); ax.set_title("NFS I/O is censored at −3.0")
fig.tight_layout(); fig.savefig("figures/f5_nfs.png"); plt.close()

corr = Xtr.corr()["failed"].drop("failed").sort_values()
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.barh(corr.index, corr.values, color=[ORANGE if v > 0 else BLUE for v in corr.values])
ax.axvline(0, color="black", lw=.8); ax.set_xlabel("Pearson correlation with failure"); ax.set_title("Feature-target signals")
fig.tight_layout(); fig.savefig("figures/f6_corr.png"); plt.close()
log["corr"] = {k: round(float(v), 3) for k, v in corr.reindex(corr.abs().sort_values(ascending=False).index).items()}

json.dump(log, open("data/pipeline_log.json", "w"), indent=2, default=str)
print(json.dumps(log, indent=2, default=str))
