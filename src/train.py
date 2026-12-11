
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import classification_report, roc_auc_score

try:
    from .preprocessing import load_data, create_preprocessor
except ImportError:
    from preprocessing import load_data, create_preprocessor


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


# 3. Create preprocessing pipeline
preprocessor = create_preprocessor()


# 4. Create machine learning pipeline
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42))
])


# 5. Define hyperparameters
param_grid = [
    {
        "classifier": [LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )],
        "classifier__C": [0.1, 1, 10]
    },
    {
        "classifier": [RandomForestClassifier(
            random_state=42,
            class_weight="balanced"
        )],
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [10, 20, None]
    },
    {
        "classifier": [SVC(
            probability=True,
            class_weight="balanced"
        )],
        "classifier__C": [0.1, 1, 10],
        "classifier__kernel": ["rbf", "linear"]
    }
]


# 6. Stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 7. Grid Search
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    verbose=2
)


# 8. Train models
print("Model training started...")

grid_search.fit(X_train, y_train)


# 9. Display best model
print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Cross Validation F1 Score:")
print(grid_search.best_score_)


# 10. Test evaluation
best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Test ROC-AUC:", roc_auc_score(y_test, y_prob))


# 11. Save model
import joblib

joblib.dump(best_model, "models/best_model.pkl")

print("\nBest model saved successfully!")
