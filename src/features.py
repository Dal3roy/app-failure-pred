"""Reusable cleaning/feature logic, shared by preprocess.py, the scoring API and the tests."""
import re
import numpy as np
import pandas as pd

BASE = ["memory_GB", "network_log10_MBps", "local_IO_log10_MBps", "NFS_IO_log10_MBps"]
LOGC = BASE[1:]
CONT = ["log10_memory", "network_log10_MBps", "local_IO_log10_MBps", "NFS_IO_log10_MBps",
        "io_total_log10", "local_io_share", "net_per_gb_log10"]
BIN = ["nfs_active", "is_high_memory"]
FEATURES = CONT + BIN

LABEL_MAP = {"1": 1, "1.0": 1, "yes": 1, "true": 1, "failed": 1,
             "0": 0, "0.0": 0, "no": 0, "false": 0, "ok": 0}


def parse_mem(v):
    """'1,024 MB' / '44.4 GB' / '15.2' -> GB as float. Unparseable or missing -> NaN."""
    if pd.isna(v):
        return np.nan
    m = re.fullmatch(r"\s*([\d,]*\.?\d+)\s*(gb|mb)?\s*", str(v).lower())
    if not m:
        return np.nan
    x = float(m.group(1).replace(",", ""))
    return x / 1024 if m.group(2) == "mb" else x


def standardise_job_id(v):
    """' JOBID123 ', 'job-123', 'jobid123' -> 'jobID123'. No digits -> None."""
    m = re.search(r"\d+", str(v))
    return f"jobID{m.group()}" if m else None


def map_label(v):
    """Many spellings -> 0/1. Unknown or missing -> NaN."""
    return LABEL_MAP.get(str(v).strip().lower(), np.nan)


def clean_ranges(df):
    """Impossible values and sentinels -> NaN (same rules as training)."""
    df = df.copy()
    df.loc[(df["memory_GB"] <= 0) | (df["memory_GB"] > 4096), "memory_GB"] = np.nan
    for c in LOGC:
        df.loc[(df[c] == -999) | (df[c] > 6) | (df[c] < -3.0001), c] = np.nan
    return df


def engineer(x, fence_log):
    """Derived features. x must already be imputed (no NaN in BASE)."""
    x = x.copy()
    x["log10_memory"] = np.log10(x["memory_GB"])
    x["is_high_memory"] = (x["log10_memory"] > fence_log).astype(int)
    x["nfs_active"] = (x["NFS_IO_log10_MBps"] > -3.0).astype(int)
    loc, nfs = 10 ** x["local_IO_log10_MBps"], 10 ** x["NFS_IO_log10_MBps"]
    x["io_total_log10"] = np.log10(loc + nfs)
    x["local_io_share"] = loc / (loc + nfs)
    x["net_per_gb_log10"] = x["network_log10_MBps"] - x["log10_memory"]
    return x