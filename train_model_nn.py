# src/train_nn.py

import os
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import joblib

# ----------------------------
# Paths
# ----------------------------
DATA_DIR = "../data"
MODEL_DIR = "../models"
os.makedirs(MODEL_DIR, exist_ok=True)

# ----------------------------
# Load dataset
# ----------------------------
X, y = [], []

print("🔍 Loading data...")

for file in os.listdir(DATA_DIR):
    if file.endswith(".csv"):
        df = pd.read_csv(os.path.join(DATA_DIR, file))

        if "static" in file:
            features = df.iloc[:, :-1].values
            labels = df.iloc[:, -1].values
        else:  # dynamic (skip timestamp col)
            features = df.iloc[:, 1:-1].values
            labels = df.iloc[:, -1].values

        X.extend(features)
        y.extend(labels)

X = np.array(X)
y = np.array(y)

print(f"📊 Dataset loaded. Shape: {X.shape}, Labels: {len(y)}")

# ----------------------------
# Encode labels
# ----------------------------
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
num_classes = len(encoder.classes_)

joblib.dump(encoder, os.path.join(MODEL_DIR, "label_encoder.pkl"))

# ----------------------------
# Train/Test Split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# ----------------------------
# Build NN Model
# ----------------------------
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X.shape[1],)),
    tf.keras.layers.Dense(256, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(num_classes, activation="softmax")
])

model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

# ----------------------------
# Train
# ----------------------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=20,
    batch_size=32
)

# ----------------------------
# Evaluate
# ----------------------------
y_pred = model.predict(X_test).argmax(axis=1)
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=encoder.classes_))

# ----------------------------
# Save Keras Model
# ----------------------------
keras_path = os.path.join(MODEL_DIR, "gesture_model_nn.h5")
model.save(keras_path)
print(f"💾 Keras model saved at: {keras_path}")

# ----------------------------
# Convert to TFLite
# ----------------------------
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

tflite_path = os.path.join(MODEL_DIR, "gesture_model.tflite")
with open(tflite_path, "wb") as f:
    f.write(tflite_model)

print(f"📱 TFLite model saved at: {tflite_path}")
