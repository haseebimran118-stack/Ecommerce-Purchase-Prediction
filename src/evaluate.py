
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)

try:
    from .preprocessing import load_data
except ImportError:
    from preprocessing import load_data


Path("outputs/visualizations").mkdir(parents=True, exist_ok=True)

# 1. Load dataset
X, y = load_data("dataset/online_shoppers_intention.csv")


# 2. Split dataset (same split used during training)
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


# 5. Display evaluation metrics
print("CLASSIFICATION REPORT")
print(classification_report(y_test, y_pred))

print("ROC-AUC SCORE:")
print(roc_auc_score(y_test, y_prob))


# 6. Create confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Purchase", "Purchase"],
    yticklabels=["No Purchase", "Purchase"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("outputs/visualizations/confusion_matrix.png")
plt.show()


# 7. Create ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(7, 5))
plt.plot(
    fpr,
    tpr,
    label=f"ROC-AUC = {roc_auc_score(y_test, y_prob):.3f}"
)

plt.plot([0, 1], [0, 1], linestyle="--")

plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()

plt.savefig("outputs/visualizations/roc_curve.png")
plt.show()


print("Evaluation completed successfully!")

# Save held-out test results
report = classification_report(
    y_test,
    y_pred,
    output_dict=True
)

results = {
    "classification_report": report,
    "roc_auc_score": float(
        roc_auc_score(y_test, y_prob)
    )
}

Path("outputs").mkdir(parents=True, exist_ok=True)

with open("outputs/test_results.json", "w") as f:
    json.dump(results, f, indent=4)

print("Test results saved successfully!")