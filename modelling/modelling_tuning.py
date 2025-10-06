import mlflow
from mlflow.data import from_pandas
import mlflow.sklearn
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, log_loss
)
import numpy as np
import json
import joblib
import os

import yaml
from mlflow.utils.environment import _mlflow_conda_env

# Set MLflow connection
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Car_Evaluation_Experiment_Tuning_2")

test_dataset_path = '../preprocessing/car_evaluation_preprocessed/test.csv'
train_dataset_path = '../preprocessing/car_evaluation_preprocessed/train_resampled.csv'

# Load dataset
test_data = pd.read_csv(test_dataset_path)
train_data = pd.read_csv(train_dataset_path)

# Mapping label numerik ke kategorikal
label_mapping = {3: "vgood", 2: "good", 1: "acc", 0: "unacc"}

X_train = train_data.drop('class', axis=1)
y_train = train_data['class']
X_test = test_data.drop('class', axis=1)
y_test = test_data['class']

print("Memulai pelatihan model...")

input_example = X_train[0:5]

n_estimators_range = np.linspace(100, 200, 10, dtype=int)
max_depth_range = np.linspace(20, 100, 10, dtype=int)

best_accuracy = 0
best_params = {}
count = 1

for n_estimators in n_estimators_range:
    for max_depth in max_depth_range:
        print(f"Training model ke-{count} | n_estimators={n_estimators}, max_depth={max_depth}")

        with mlflow.start_run(run_name=f"Eksperimen {count}_n{n_estimators}_d{max_depth}") as run:

            mlflow.log_artifact(train_dataset_path, artifact_path="datasets/train")
            mlflow.log_artifact(test_dataset_path, artifact_path="datasets/test")

            model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)

            metrics = {
                "accuracy": accuracy_score(y_test, y_pred),
                "precision_weighted": precision_score(y_test, y_pred, average="weighted"),
                "recall_weighted": recall_score(y_test, y_pred, average="weighted"),
                "f1_weighted": f1_score(y_test, y_pred, average="weighted")
            }

            for key, value in metrics.items():
                mlflow.log_metric(key, value)

            # Extra metric
            try:
                y_test_proba = model.predict_proba(X_test)
                logloss = log_loss(y_test, y_test_proba)
                mlflow.log_metric("log_loss", logloss)
            except:
                pass


            model_pkl_path = "model.pkl"
            joblib.dump(model, model_pkl_path)
            mlflow.log_artifact(model_pkl_path, artifact_path="model")

            with open("requirements.txt", "w") as f:
                f.write("scikit-learn\npandas\nnumpy\nmatplotlib\nseaborn\njoblib\n")
            mlflow.log_artifact("requirements.txt", artifact_path="model")

            estimator_html_path = "estimator.html"
            with open(estimator_html_path, "w") as f:
                f.write("<html><body><h2>Estimator Summary</h2>")

                # Convert semua param ke tipe JSON-friendly
                params = {k: (int(v) if isinstance(v, (np.integer,)) else
                            float(v) if isinstance(v, (np.floating,)) else
                            str(v))
                        for k, v in model.get_params().items()}

                f.write("<pre>" + json.dumps(params, indent=4) + "</pre>")
                f.write("</body></html>")

            mlflow.log_artifact(estimator_html_path)

            mlflow.log_artifact("MLmodel", artifact_path="model")

            conda_env = _mlflow_conda_env(
                additional_pip_deps=[
                    "scikit-learn", "pandas", "numpy", "matplotlib", "seaborn", "joblib"
                ]
            )
            conda_path = "conda.yaml"
            with open(conda_path, "w") as f:
                f.write(yaml.dump(conda_env, default_flow_style=False))
            mlflow.log_artifact(conda_path, artifact_path="model")

            # 1️⃣1️⃣ Simpan python_env.yaml
            python_env_content = {
                "dependencies": [
                    "python=3.8",
                    "pip",
                    {
                        "pip": ["scikit-learn", "pandas", "numpy", "matplotlib", "seaborn", "joblib"]
                    }
                ]
            }
            python_env_path = "python_env.yaml"
            with open(python_env_path, "w") as f:
                yaml.dump(python_env_content, f)
            mlflow.log_artifact(python_env_path, artifact_path="model")

            y_test_cat = y_test.map(label_mapping)
            y_pred_cat = pd.Series(y_pred).map(label_mapping)

            cm = confusion_matrix(y_test_cat, y_pred_cat)
            cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            cm_df = pd.DataFrame(cm_normalized, index=label_mapping.values(), columns=label_mapping.values())
            plt.figure(figsize=(5, 4))
            sns.heatmap(cm_df, annot=True, fmt=".2f", cmap="Blues")
            plt.title("Confusion Matrix (Normalized)\n")
            plt.xlabel("Predicted")
            plt.ylabel("Actual")
            cm_image_path = "confusion_matrix.png"
            plt.savefig(cm_image_path)
            mlflow.log_artifact(cm_image_path)
            plt.close()

            metric_info_path = "metric_info.json"
            with open(metric_info_path, "w") as f:
                json.dump(metrics, f, indent=4)
            mlflow.log_artifact(metric_info_path)

            if metrics["accuracy"] > best_accuracy:
                best_accuracy = metrics["accuracy"]
                best_params = {"n_estimators": n_estimators, "max_depth": max_depth}
                mlflow.sklearn.log_model(
                    sk_model=model,
                    artifact_path="best_model",
                    input_example=input_example
                )

        count += 1

print("✅ Selesai! Artifact manual sudah disimpan seperti struktur yang kamu mau.")
