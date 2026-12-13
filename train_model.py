import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

np.random.seed(42)
N = 3000

sources = ["Website", "LinkedIn", "Google Ads", "Referral", "Cold Email", "Instagram"]
industries = ["SaaS", "E-Commerce", "EdTech", "FinTech", "Healthcare", "Retail"]
company_sizes = ["1-10", "11-50", "51-200", "200+"]

df = pd.DataFrame({
    "source": np.random.choice(sources, N, p=[0.25, 0.20, 0.18, 0.15, 0.12, 0.10]),
    "industry": np.random.choice(industries, N),
    "company_size": np.random.choice(company_sizes, N, p=[0.30, 0.35, 0.25, 0.10]),
    "website_visits": np.random.poisson(lam=6, size=N).clip(0, 30),
    "time_on_site_min": np.round(np.random.exponential(scale=8.0, size=N).clip(0.5, 45.0), 1),
    "emails_opened": np.random.poisson(lam=3, size=N).clip(0, 15),
    "demo_requested": np.random.binomial(1, 0.30, size=N),
    "budget_inr_k": np.random.choice([25, 50, 100, 250, 500, 1000], N, p=[0.15, 0.25, 0.25, 0.18, 0.12, 0.05]),
})

source_boost = df["source"].map({
    "Referral": 1.8, "LinkedIn": 1.2, "Website": 0.8,
    "Google Ads": 0.4, "Instagram": -0.2, "Cold Email": -0.9
})
size_boost = df["company_size"].map({"1-10": -0.5, "11-50": 0.3, "51-200": 0.8, "200+": 1.1})

# Realistic B2B buying intent with non-linear engagement interactions
engagement_interaction = 0.015 * df["website_visits"] * df["time_on_site_min"]
high_intent_combo = 1.4 * df["demo_requested"] * (df["budget_inr_k"] >= 250).astype(int)

logit = (
    -5.8
    + 0.28 * df["website_visits"]
    + 0.16 * df["time_on_site_min"]
    + 0.48 * df["emails_opened"]
    + 2.40 * df["demo_requested"]
    + 0.003 * df["budget_inr_k"]
    + engagement_interaction
    + high_intent_combo
    + source_boost
    + size_boost
    + np.random.normal(0, 0.45, N)
)

# Sharp sigmoid propensity + realistic market variance
prob = 1 / (1 + np.exp(-1.5 * logit))
df["converted"] = (np.random.rand(N) < prob).astype(int)
df.to_csv("data/leads_dataset.csv", index=False)

X = df.drop(columns=["converted"])
y = df["converted"]

cat_cols = ["source", "industry", "company_size"]
num_cols = ["website_visits", "time_on_site_min", "emails_opened", "demo_requested", "budget_inr_k"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

candidates = {
    "Logistic Regression": LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=250, max_depth=12, min_samples_split=4, class_weight="balanced", random_state=42
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.06, max_depth=4, subsample=0.85, random_state=42
    ),
}

comparison = []
best_name = None
best_auc = -1.0
best_pipeline = None
best_row = None

for name, clf in candidates.items():
    num_pipe = Pipeline([
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("scaler", StandardScaler()),
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    row = {
        "model": name,
        "accuracy": round(float(accuracy_score(y_test, y_pred) * 100), 2),
        "precision": round(float(precision_score(y_test, y_pred) * 100), 2),
        "recall": round(float(recall_score(y_test, y_pred) * 100), 2),
        "f1_score": round(float(f1_score(y_test, y_pred) * 100), 2),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
    }
    comparison.append(row)

    if row["roc_auc"] > best_auc:
        best_auc = row["roc_auc"]
        best_name = name
        best_pipeline = pipe
        best_row = row

metrics = {
    "best_model": best_name,
    "dataset_rows": int(N),
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "conversion_rate_pct": round(float(y.mean() * 100), 2),
    "accuracy": best_row["accuracy"],
    "precision": best_row["precision"],
    "recall": best_row["recall"],
    "f1_score": best_row["f1_score"],
    "roc_auc": best_row["roc_auc"],
    "model_comparison": comparison,
}

joblib.dump(best_pipeline, "models/lead_scorer.pkl")
with open("models/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(f"\n=== MODEL COMPARISON (Test Set: {len(X_test)} Leads) ===")
print(pd.DataFrame(comparison).to_string(index=False))
print(f"\nBest Model Selected (by ROC-AUC): {best_name} ({best_auc}) -> saved to models/lead_scorer.pkl")