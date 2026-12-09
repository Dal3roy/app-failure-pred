import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from features import (BASE, BIN, CONT, FEATURES, clean_ranges, engineer, map_label,
                      parse_mem, standardise_job_id)
from inference import prepare


# ---------- unit tests: single cleaning functions
@pytest.mark.parametrize("raw, expected", [
    ("44.4 GB", 44.4), ("44.4GB", 44.4), ("15.2", 15.2),
    ("1,024 MB", 1.0), ("7,788 MB", 7788 / 1024),
])
def test_parse_mem_units(raw, expected):
    assert parse_mem(raw) == pytest.approx(expected)


@pytest.mark.parametrize("bad", [None, np.nan, "", "abc", "12 TB"])
def test_parse_mem_unparseable_is_nan(bad):
    assert np.isnan(parse_mem(bad))


@pytest.mark.parametrize("raw", [" jobID12 ", "JOBID12", "job-12", "jobid12"])
def test_job_id_formats_are_standardised(raw):
    assert standardise_job_id(raw) == "jobID12"


def test_job_id_without_digits_is_none():
    assert standardise_job_id("unknown") is None


@pytest.mark.parametrize("raw, expected", [("ok", 0), ("OK", 0), (" Failed ", 1), ("yes", 1),
                                           ("no", 0), ("1.0", 1), ("False", 0), ("true", 1)])
def test_label_spellings(raw, expected):
    assert map_label(raw) == expected


@pytest.mark.parametrize("bad", ["maybe", None, np.nan, ""])
def test_label_unknown_is_nan(bad):
    assert np.isnan(map_label(bad))


# ---------- specific test cases: edge cases we found in the data
def test_sentinel_and_impossible_values_become_nan():
    df = pd.DataFrame({"memory_GB": [16.0, -16.0, 0.0, 115212.0],
                       "network_log10_MBps": [1.0, -999.0, 38.2, -3.0],
                       "local_IO_log10_MBps": [0.5, 0.5, 0.5, 0.5],
                       "NFS_IO_log10_MBps": [-3.0, -3.0, -3.0, -3.0]})
    out = clean_ranges(df)
    assert out["memory_GB"].isna().tolist() == [False, True, True, True]
    assert out["network_log10_MBps"].isna().tolist() == [False, True, True, False]  # -3.0 is a real reading


def test_nfs_floor_value_is_kept_and_flagged_inactive():
    df = pd.DataFrame({"memory_GB": [10.0, 10.0], "network_log10_MBps": [1.0, 1.0],
                       "local_IO_log10_MBps": [0.0, 0.0], "NFS_IO_log10_MBps": [-3.0, 0.5]})
    out = engineer(df, fence_log=2.0)
    assert out["nfs_active"].tolist() == [0, 1]


def test_high_memory_flag_uses_the_fence():
    df = pd.DataFrame({"memory_GB": [50.0, 500.0], "network_log10_MBps": [1.0, 1.0],
                       "local_IO_log10_MBps": [0.0, 0.0], "NFS_IO_log10_MBps": [0.0, 0.0]})
    out = engineer(df, fence_log=np.log10(159))
    assert out["is_high_memory"].tolist() == [0, 1]
    assert out["local_io_share"].between(0, 1).all()


# ---------- integration: raw record -> model-ready features (toy artifacts, no files needed)
@pytest.fixture(scope="module")
def artifacts():
    train = pd.DataFrame({"memory_GB": [8, 12, 15, 20, 40, 90],
                          "network_log10_MBps": [0.5, 1.0, 1.2, 1.5, 2.0, 2.5],
                          "local_IO_log10_MBps": [-1.0, -0.5, 0.0, 0.2, 0.5, 1.0],
                          "NFS_IO_log10_MBps": [-3.0, -3.0, -2.0, -1.0, 0.0, 1.0]})
    imp = SimpleImputer(strategy="median").fit(train[BASE])
    full = engineer(pd.DataFrame(imp.transform(train[BASE]), columns=BASE), fence_log=2.2)
    sc = StandardScaler().fit(full[CONT])
    return {"imputer": imp, "scaler": sc, "fence_log": 2.2, "cont": CONT, "bin": BIN}


def test_prepare_returns_model_columns_without_nan(artifacts):
    out = prepare([{"memory_GB": 16, "network_log10_MBps": 1.1,
                    "local_IO_log10_MBps": 0.1, "NFS_IO_log10_MBps": -3.0}], artifacts)
    assert list(out.columns) == FEATURES
    assert out.shape == (1, 9) and not out.isna().any().any()


def test_prepare_handles_missing_and_impossible_inputs(artifacts):
    out = prepare([{"memory_GB": None, "network_log10_MBps": -999, "local_IO_log10_MBps": 0.1},
                   {"memory_GB": -5, "network_log10_MBps": 99}], artifacts)
    assert out.shape == (2, 9) and not out.isna().any().any()