
import mlflow
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

try:
    from .preprocessing import load_data
except ImportError:
    from preprocessing import load_data


# 1. Load dataset
X, y = load_data("dataset/online_shoppers_intention.csv")


# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 3. Load trained model
model = joblib.load("models/best_model.pkl")


# 4. Make predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]


# 5. Set MLflow experiment
mlflow.set_experiment("Ecommerce-Purchase-Prediction")


# 6. Start MLflow run
with mlflow.start_run():

    # Log model information
    mlflow.log_param("model_type", "RandomForestClassifier")
    mlflow.log_param("test_size", 0.2)
    mlflow.log_param("random_state", 42)
    mlflow.log_param("cross_validation_folds", 5)

    # Log evaluation metrics
    mlflow.log_metric("accuracy", accuracy_score(y_test, y_pred))
    mlflow.log_metric(
        "precision",
        precision_score(y_test, y_pred)
    )
    mlflow.log_metric(
        "recall",
        recall_score(y_test, y_pred)
    )
    mlflow.log_metric(
        "f1_score",
        f1_score(y_test, y_pred)
    )
    mlflow.log_metric(
        "roc_auc",
        roc_auc_score(y_test, y_prob)
    )

    # Log trained model file
    mlflow.log_artifact(
        "models/best_model.pkl",
        artifact_path="model"
    )

    # Log evaluation graphs
    mlflow.log_artifact(
        "outputs/visualizations/confusion_matrix.png"
    )
    mlflow.log_artifact(
        "outputs/visualizations/roc_curve.png"
    )

    print("MLflow tracking completed successfully!")

print("Experiment name: Ecommerce-Purchase-Prediction")
