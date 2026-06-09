"""
save_pipeline.py
Run this ONCE after training to bundle the full pipeline into one file.
Place this script in the same folder as your notebook / training script.

Usage:
    python save_pipeline.py
"""

import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.utils import resample
from sklearn.decomposition import PCA
from xgboost import XGBClassifier

# ─── 1. Load & clean ──────────────────────────────────────────────────────────
df = pd.read_csv("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX (1).csv")
df.columns = df.columns.str.strip()
df.replace([float("inf"), float("-inf")], float("nan"), inplace=True)
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)
df["Label"] = df["Label"].apply(lambda x: 0 if x == "BENIGN" else 1)
print("After cleaning:", df.shape)

# ─── 2. Feature selection ─────────────────────────────────────────────────────
X = df.drop("Label", axis=1)
y = df["Label"]
feature_names_all = list(X.columns)

fs = ExtraTreesClassifier(n_estimators=100, random_state=42)
fs.fit(X, y)
indices = np.argsort(fs.feature_importances_)[-30:]
X = X.iloc[:, indices]
selected_feature_names = list(X.columns)
print("Selected features:", selected_feature_names)

# ─── 3. Balance ───────────────────────────────────────────────────────────────
df_bal = pd.concat([X, y], axis=1)
majority  = df_bal[df_bal.Label == 0]
minority  = df_bal[df_bal.Label == 1]
minority_up = resample(minority, replace=True, n_samples=len(majority), random_state=42)
df_balanced = pd.concat([majority, minority_up])
X = df_balanced.drop("Label", axis=1)
y = df_balanced["Label"]

# ─── 4. Scale + PCA ───────────────────────────────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=20)
X_pca = pca.fit_transform(X_scaled)

# ─── 5. Train ─────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=42)

xgb = XGBClassifier(
    n_estimators=400,
    max_depth=10,
    learning_rate=0.03,
    subsample=0.9,
    colsample_bytree=0.9,
    gamma=0.1,
    random_state=42,
    n_jobs=-1,
)
xgb.fit(X_train, y_train)

y_pred = xgb.predict(X_test)
print("\n✅ Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ─── 6. Save pipeline ─────────────────────────────────────────────────────────
pipeline = {
    "model":           xgb,
    "scaler":          scaler,
    "pca":             pca,
    "feature_indices": indices,          # numpy array of column positions
    "feature_names":   selected_feature_names,
}

with open("backend/pipeline.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print("\n✅ Saved → backend/pipeline.pkl")
