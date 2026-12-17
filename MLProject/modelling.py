
import os

# Mencegah Matplotlib menggunakan GUI Tkinter
os.environ["MPLBACKEND"] = "Agg"

import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)

# Konfigurasi
data = "smoke_detection_iot_preprocessing.csv"
target = "Fire Alarm"

# Menggunakan MLflow Tracking lokal
mlflow.set_tracking_uri("file:./mlruns")

# Memuat dataset
df = pd.read_csv(data)

print("Dataset berhasil dimuat.")
print("Ukuran dataset:", df.shape)
print(df.head())

# Memastikan target tersedia
if target not in df.columns:
    raise ValueError(f"Kolom target '{target}' tidak ditemukan.")

# Memisahkan fitur dan target
X = df.drop(columns=[target])
y = df[target]

# Memastikan seluruh fitur numerik
if not all(pd.api.types.is_numeric_dtype(X[col]) for col in X.columns):
    raise ValueError("Masih terdapat fitur yang bukan numerik.")

# Memastikan target 0 dan 1
if not set(y.unique()).issubset({0, 1}):
    raise ValueError("Target harus memiliki label 0 dan 1.")

print("\nJumlah fitur:", X.shape[1])
print("\nDistribusi target:")
print(y.value_counts())

# Membagi dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

print("Jumlah data training:", len(X_train))
print("Jumlah data testing:", len(X_test))

# Build model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=1
)

# MLflow autolog
mlflow.sklearn.autolog(log_models=True)

# Melatih model
model.fit(X_train, y_train)

# Prediksi
y_pred = model.predict(X_test)

# Evaluasi
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("Hasil Evaluasi Model")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-Score : {f1:.4f}")
print("Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Training selesai. Periksa hasil pada MLflow UI.")
