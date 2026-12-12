"""
Train the e-commerce purchase prediction model.

Steps:
1. Load the dataset and remove duplicate rows
2. Stratified 80/20 train/test split (test set is held out until the end)
3. Pipeline = ColumnTransformer preprocessing + classifier
4. GridSearchCV (5-fold stratified CV) over Logistic Regression,
   Random Forest and SVC, scored on F1 (purchase class is ~15% of data)
5. Evaluate the best pipeline once on the held-out test set
6. Track everything in MLflow: one parent run for the search, one nested
   run per hyperparameter candidate, metrics, plots and the final model

Run from the project root:
    python src/train.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save plots to files without opening windows
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
import seaborn as sns
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

try:
    from .preprocessing import create_preprocessor, load_data
except ImportError:
    from preprocessing import create_preprocessor, load_data


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "dataset" / "online_shoppers_intention.csv"
MODEL_PATH = ROOT / "models" / "best_model.pkl"
OUTPUT_DIR = ROOT / "outputs"
PLOT_DIR = OUTPUT_DIR / "visualizations"

EXPERIMENT_NAME = "Ecommerce-Purchase-Prediction"
REGISTERED_MODEL_NAME = "ecommerce-purchase-classifier"
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"

TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5
SCORING = "f1"


def build_search():
    """Return the GridSearchCV object wrapping the full pipeline."""
    pipeline = Pipeline(steps=[
        ("preprocessor", create_preprocessor()),
        ("classifier", RandomForestClassifier(random_state=RANDOM_STATE)),
    ])

    # The "classifier" step itself is a hyperparameter, so one search
    # compares three different model families.
    param_grid = [
        {
            "classifier": [LogisticRegression(max_iter=1000, class_weight="balanced")],
            "classifier__C": [0.1, 1, 10],
        },
        {
            "classifier": [RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced")],
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [10, 20, None],
        },
        {
            "classifier": [SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE)],
            "classifier__C": [0.1, 1, 10],
            "classifier__kernel": ["rbf", "linear"],
        },
    ]

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    return GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=SCORING,
        cv=cv,
        n_jobs=-1,
        verbose=1,
        return_train_score=True,
    )


def readable_params(params):
    """Turn GridSearch params into MLflow-friendly strings."""
    clean = {}
    for key, value in params.items():
        name = key.replace("classifier__", "")
        if key == "classifier":
            name, value = "model", type(value).__name__
        clean[name] = str(value)
    return clean


def log_candidates(search):
    """Log every hyperparameter combination as a nested MLflow run."""
    results = search.cv_results_
    for i, params in enumerate(results["params"]):
        clean = readable_params(params)
        run_name = f"{clean['model']}-{i:02d}"
        with mlflow.start_run(run_name=run_name, nested=True):
            mlflow.log_params(clean)
            mlflow.log_metrics({
                "cv_f1_mean": results["mean_test_score"][i],
                "cv_f1_std": results["std_test_score"][i],
                "train_f1_mean": results["mean_train_score"][i],
                "fit_time_sec": results["mean_fit_time"][i],
            })
            mlflow.set_tag("rank", int(results["rank_test_score"][i]))


def save_plots(y_test, y_pred, y_prob, auc):
    """Save confusion matrix and ROC curve; return their paths."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    labels = ["No Purchase", "Purchase"]

    cm_path = PLOT_DIR / "confusion_matrix.png"
    plt.figure(figsize=(7, 5))
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.title("Confusion Matrix (held-out test set)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(cm_path)
    plt.close()

    roc_path = PLOT_DIR / "roc_curve.png"
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"ROC-AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random baseline")
    plt.title("ROC Curve (held-out test set)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(roc_path)
    plt.close()

    return cm_path, roc_path


def main():
    # 1. Load data
    X, y = load_data(DATA_PATH)
    print(f"Dataset after removing duplicates: {X.shape[0]} rows, {X.shape[1]} features")

    # 2. Hold out the test set before any tuning
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # 3. MLflow setup
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    search = build_search()

    with mlflow.start_run(run_name="grid-search") as parent_run:
        # Run-level settings
        mlflow.log_params({
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "cv_folds": CV_FOLDS,
            "scoring": SCORING,
            "n_train_rows": len(X_train),
            "n_test_rows": len(X_test),
            "positive_rate_train": round(float(y_train.mean()), 4),
        })
        mlflow.log_input(
            mlflow.data.from_pandas(X_train.assign(Revenue=y_train.values),
                                    source=str(DATA_PATH), targets="Revenue",
                                    name="online_shoppers_train"),
            context="training",
        )

        # 4. Cross-validated hyperparameter search (training data only)
        print("Running GridSearchCV...")
        search.fit(X_train, y_train)
        log_candidates(search)

        best_model = search.best_estimator_
        best_params = readable_params(search.best_params_)
        print("\nBest parameters:", best_params)
        print(f"Best CV F1: {search.best_score_:.4f}")

        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metric("best_cv_f1", search.best_score_)

        # 5. One-time evaluation on the held-out test set
        y_pred = best_model.predict(X_test)
        y_prob = best_model.predict_proba(X_test)[:, 1]
        test_metrics = {
            "test_accuracy": accuracy_score(y_test, y_pred),
            "test_precision": precision_score(y_test, y_pred),
            "test_recall": recall_score(y_test, y_pred),
            "test_f1": f1_score(y_test, y_pred),
            "test_roc_auc": roc_auc_score(y_test, y_prob),
        }
        mlflow.log_metrics(test_metrics)

        report = classification_report(y_test, y_pred, target_names=["No Purchase", "Purchase"])
        print("\nClassification report (held-out test set):\n", report)
        for name, value in test_metrics.items():
            print(f"{name}: {value:.4f}")

        # 6. Artifacts: plots, report, CV table, metrics file
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        cm_path, roc_path = save_plots(y_test, y_pred, y_prob, test_metrics["test_roc_auc"])

        report_path = OUTPUT_DIR / "classification_report.txt"
        report_path.write_text(report)

        cv_path = OUTPUT_DIR / "cv_results.csv"
        cv_table = pd.DataFrame(search.cv_results_)
        cv_table["params"] = cv_table["params"].map(lambda p: json.dumps(readable_params(p)))
        cv_table = cv_table[["rank_test_score", "params", "mean_test_score",
                             "std_test_score", "mean_train_score", "mean_fit_time"]]
        cv_table.sort_values("rank_test_score").to_csv(cv_path, index=False)

        metrics_path = OUTPUT_DIR / "metrics.json"
        metrics_path.write_text(json.dumps({
            "best_params": best_params,
            "best_cv_f1": search.best_score_,
            **test_metrics,
        }, indent=2))

        for path in [cm_path, roc_path]:
            mlflow.log_artifact(str(path), artifact_path="plots")
        for path in [report_path, cv_path, metrics_path]:
            mlflow.log_artifact(str(path), artifact_path="reports")

        # 7. Save a copy for the Streamlit app and FastAPI backend
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_model, MODEL_PATH)
        print(f"\nModel saved to {MODEL_PATH}")

        # 8. Log and register the whole pipeline as an MLflow model.
        # cloudpickle is used because we trained this model ourselves;
        # MLflow's default (skops) rejects tree-based models as "untrusted".
        signature = infer_signature(X_train, best_model.predict(X_train))
        mlflow.sklearn.log_model(
            best_model,
            name="model",
            signature=signature,
            input_example=X_train.head(3),
            registered_model_name=REGISTERED_MODEL_NAME,
            serialization_format="cloudpickle",
        )

        print(f"MLflow run id: {parent_run.info.run_id}")
        print("View results with: mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    main()
