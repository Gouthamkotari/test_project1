import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Paths
DATA_DIR = "../data"
MODEL_DIR = "../models"
os.makedirs(MODEL_DIR, exist_ok=True)

# Load dataset
X, y = [], []

print("🔍 Loading data...")

for file in os.listdir(DATA_DIR):
    if file.endswith(".csv"):
        df = pd.read_csv(os.path.join(DATA_DIR, file))

        if "static" in file:
            # All columns except last are features
            features = df.iloc[:, :-1].values
            labels = df.iloc[:, -1].values
        else:  # dynamic
            # Skip timestamp column
            features = df.iloc[:, 1:-1].values
            labels = df.iloc[:, -1].values

        X.extend(features)
        y.extend(labels)

X = np.array(X)
y = np.array(y)

print(f"📊 Dataset loaded. Shape: {X.shape}, Labels: {len(y)}")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train RandomForest
print("🚀 Training RandomForest model...")
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)

# Evaluate
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"✅ Accuracy: {acc:.2f}")
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred))

# Save model
model_path = os.path.join(MODEL_DIR, "gesture_rf.pkl")
joblib.dump(clf, model_path)
print(f"💾 Model saved at: {model_path}")
