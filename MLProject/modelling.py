import os
import pandas as pd
import mlflow
import mlflow.sklearn

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Konfigurasi direktori
BASE_DIR = Path(__file__).resolve().parent
data_path = BASE_DIR/"smoke_detection_iot_preprocessing.csv"
target = "Fire Alarm"

# Konfigurasi tracking
project_run_id = os.environ.get("MLFLOW_RUN_ID")

if not project_run_id:
    # Konfigurasi untuk eksekusi langsung di luar MLflow Project
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("Smoke-Detection-IoT")

# Mengaktifkan MLflow Autolog
mlflow.sklearn.autolog(log_models=True)

# Memuat dataset
df = pd.read_csv(data_path)

print("Dataset berhasil dimuat.")
print("Ukuran dataset:", df.shape)
print(df.head())

# Validasi target
if target not in df.columns:
    raise ValueError(f"Kolom target '{target}' tidak ditemukan.")

# Memisahkan fitur dan target
x = df.drop(columns=[target])
y = df[target]

# Validasi fitur numerik
if not all(pd.api.types.is_numeric_dtype(x[col]) for col in x.columns):
    raise ValueError("Masih terdapat fitur yang bukan numerik.")

# Validasi target biner
if not set(y.unique()).issubset({0, 1}):
    raise ValueError("Target harus berlabel 0 dan 1.")

print("Jumlah fitur:", x.shape[1])
print("Distribusi target:")
print(y.value_counts())

# Membagi dataset
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Jumlah data training:", len(x_train))
print("Jumlah data testing:", len(x_test))

# Membangun model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Menggunakan run dari MLflow Project jika tersedia.
if project_run_id:
    run_context = mlflow.start_run(run_id=project_run_id)
else:
    run_context = mlflow.start_run(
        run_name="RandomForest-Baseline"
    )

with run_context:

    # Melatih model
    model.fit(x_train, y_train)

    # Prediksi
    y_pred = model.predict(x_test)

    # Evaluasi
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print("\nHasil Evaluasi Model")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")

    # Logging metrik pengujian
    mlflow.log_metric("test_accuracy", accuracy)
    mlflow.log_metric("test_precision", precision)
    mlflow.log_metric("test_recall", recall)
    mlflow.log_metric("test_f1_score", f1)

    # Menyiapkan direktori artifact
    artifact_dir = BASE_DIR/"artifacts"
    artifact_dir.mkdir(exist_ok=True)

    # Classification report
    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    report_path = artifact_dir/"classification_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    cm_df = pd.DataFrame(
        cm,
        index=["Actual_0", "Actual_1"],
        columns=["Predicted_0", "Predicted_1"]
    )

    cm_path = artifact_dir/"confusion_matrix.csv"
    cm_df.to_csv(cm_path)

    print("Classification Report:")
    print(report)

    print("Confusion Matrix:")
    print(cm)

    # Logging artifact
    mlflow.log_artifact(str(report_path))
    mlflow.log_artifact(str(cm_path))

    print("Metrik dan artifact berhasil dicatat.")

print("Training selesai.")
