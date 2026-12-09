import json
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

@pytest.fixture(scope="module")
def data():
    tr = pd.read_csv("tests/fixtures/train.csv")
    te = pd.read_csv("tests/fixtures/test.csv")
    return tr.drop(columns="failed"), tr["failed"], te.drop(columns="failed"), te["failed"]

def test_no_missing_values(data):
    X_train, _, X_test, _ = data
    assert X_train.isna().sum().sum() == 0
    assert X_test.isna().sum().sum() == 0

def test_class_balance_preserved(data):
    _, y_train, _, y_test = data
    assert abs(y_train.mean() - y_test.mean()) < 0.01
    assert 0.05 < y_train.mean() < 0.12

def test_no_performance_regression(data):
    X_train, y_train, X_test, y_test = data
    model = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_train, y_train)
    p = model.predict_proba(X_test)[:, 1]
    base = json.load(open("tests/baseline_metrics.json"))
    assert average_precision_score(y_test, p) >= base["pr_auc"] - 0.02
    assert roc_auc_score(y_test, p) >= base["roc_auc"] - 0.02