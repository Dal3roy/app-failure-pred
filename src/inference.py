"""Turn raw job measurements into the model's feature matrix, using the artifacts fitted on TRAIN."""
import joblib
import numpy as np
import pandas as pd
from features import BASE, FEATURES, clean_ranges, engineer


def load_artifacts(path="models/preprocessor.joblib"):
    return joblib.load(path)


def prepare(records, art):
    """records: list of dicts (or DataFrame) with the 4 raw measurements. Missing keys -> NaN."""
    df = pd.DataFrame(records)
    for c in BASE:
        if c not in df:
            df[c] = np.nan
    df = df[BASE].apply(pd.to_numeric, errors="coerce")
    df = clean_ranges(df)
    df[BASE] = art["imputer"].transform(df[BASE])
    df = engineer(df, art["fence_log"])
    out = pd.DataFrame(art["scaler"].transform(df[art["cont"]]), columns=art["cont"], index=df.index)
    for b in art["bin"]:
        out[b] = df[b].values
    return out[FEATURES]
