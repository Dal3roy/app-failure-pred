"""Train the production model on the processed train split and save it for the API."""
import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

train = pd.read_csv("data/processed/train.csv")
test = pd.read_csv("data/processed/test.csv")
X, y = train.drop(columns="failed"), train["failed"]

# Use the SAME settings as the gbm in your train.py
model = GradientBoostingClassifier(random_state=43).fit(X, y)

p = model.predict_proba(test.drop(columns="failed"))[:, 1]
print("ROC-AUC", round(roc_auc_score(test["failed"], p), 3), "PR-AUC", round(average_precision_score(test["failed"], p), 3))

joblib.dump({"model": model, "features": list(X.columns), "version": "1"}, "models/model.joblib")
print("saved models/model.joblib")
