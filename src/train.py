"""Iris flower classification: compare models, evaluate on a held-out test set.

Usage: python src/train.py
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
(ROOT / "reports").mkdir(exist_ok=True)

iris = load_iris(as_frame=True)
X, y = iris.data, iris.target
names = list(iris.target_names)

# EDA plots
df = iris.frame.copy()
df["species"] = df["target"].map(dict(enumerate(names)))
pd.plotting.scatter_matrix(df[iris.feature_names], c=y, figsize=(9, 9), diagonal="hist")
plt.suptitle("Iris feature pair plot (colour = species)")
plt.savefig(ROOT / "reports" / "pairplot.png", dpi=130)
plt.close()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "SVM": make_pipeline(StandardScaler(), SVC()),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

rows = []
for name, model in models.items():
    cv = cross_val_score(model, X_train, y_train, cv=5).mean()
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    rows.append({"model": name, "cv_accuracy": round(cv, 4), "test_accuracy": round(acc, 4)})
    print(f"{name}: CV {cv:.3f}  test {acc:.3f}")

results = pd.DataFrame(rows).sort_values("cv_accuracy", ascending=False)
results.to_csv(ROOT / "reports" / "metrics.csv", index=False)

best_name = results.iloc[0]["model"]
best = models[best_name]
pred = best.predict(X_test)
print(f"\nBest model (by cross-validation): {best_name}\n")
report = classification_report(y_test, pred, target_names=names)
print(report)
(ROOT / "reports" / "classification_report.txt").write_text(f"{best_name}\n\n{report}")

fig, ax = plt.subplots(figsize=(5, 4.5))
ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=names, ax=ax, colorbar=False)
ax.set_title(f"Confusion matrix - {best_name}")
fig.tight_layout()
fig.savefig(ROOT / "reports" / "confusion_matrix.png", dpi=140)
plt.close(fig)

joblib.dump({"model": best, "classes": names}, ROOT / "reports" / "iris_model.joblib")
