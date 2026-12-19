"""Predict the species of one flower.

Usage: python src/predict.py 5.1 3.5 1.4 0.2
(sepal length, sepal width, petal length, petal width, all in cm)
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

if len(sys.argv) != 5:
    sys.exit(__doc__)

saved = joblib.load(Path(__file__).resolve().parent.parent / "reports" / "iris_model.joblib")
cols = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
row = pd.DataFrame([[float(v) for v in sys.argv[1:]]], columns=cols)
print("Predicted species:", saved["classes"][int(saved["model"].predict(row)[0])])
