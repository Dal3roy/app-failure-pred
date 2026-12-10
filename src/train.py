import argparse, json
import pandas as pd
import mlflow, mlflow.sklearn
from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_score, recall_score, f1_score)

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=["logreg", "gbm"], default="logreg")
parser.add_argument("--data-version", default="1")
args = parser.parse_args()

# --- connect: send MLflow tracking to the Azure ML workspace
cfg = json.load(open("config.json"))
ml_client = MLClient(DefaultAzureCredential(exclude_interactive_browser_credential=False),
                     cfg["subscription_id"], cfg["resource_group"], cfg["workspace"])
ws = ml_client.workspaces.get(cfg["workspace"])
mlflow.set_tracking_uri(ws.mlflow_tracking_uri)
mlflow.set_experiment("job-failure-prediction")

# --- data (local copy of the registered asset)
train = pd.read_csv("data/processed/train.csv")
test = pd.read_csv("data/processed/test.csv")
X_train, y_train = train.drop(columns="failed"), train["failed"]
X_test, y_test = test.drop(columns="failed"), test["failed"]

# --- model
if args.model == "logreg":
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
else:
    model = GradientBoostingClassifier(random_state=43)

with mlflow.start_run(run_name=f"{args.model}-data-v{args.data_version}"):
    mlflow.log_params({"model": args.model, "data_version": args.data_version,
                       "n_train": len(X_train), "n_features": X_train.shape[1]})
    mlflow.set_tag("data_asset", f"job-failure-train:{args.data_version}")

    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    metrics = {
        "roc_auc": roc_auc_score(y_test, proba),
        "pr_auc": average_precision_score(y_test, proba),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
    }
    mlflow.log_metrics(metrics)
    mlflow.sklearn.log_model(model, "model")
    print({k: round(v, 3) for k, v in metrics.items()})