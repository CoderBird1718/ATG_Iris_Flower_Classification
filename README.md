# ATG_Iris_Flower_Classification

Classifies Iris flowers (setosa, versicolor, virginica) from four measurements: sepal length, sepal width, petal length and petal width. Built for the AI Tech Gen Technologies Data Science internship (Task 1).

## Dataset
The classic Iris dataset (150 samples, 3 balanced classes of 50), loaded with `sklearn.datasets.load_iris`, so no download is needed.

## Approach
1. Explore the data with a feature pair plot.
2. Stratified 80/20 train/test split (120 train, 30 test).
3. Compare five models with 5-fold cross-validation on the training set: Logistic Regression, KNN, SVM, Decision Tree, Random Forest (scaling inside a pipeline where needed).
4. Pick the best model by cross-validation, then evaluate once on the untouched test set.

## Results

| Model | CV accuracy | Test accuracy |
|---|---|---|
| KNN | 0.9667 | 0.9333 |
| SVM | 0.9667 | 0.9667 |
| Logistic Regression | 0.9583 | 0.9333 |
| Random Forest | 0.9500 | 0.9000 |
| Decision Tree | 0.9417 | 0.9333 |

The script picks KNN (best cross-validation score, tied with SVM). On the 30-flower test set it gets 93% accuracy: setosa is classified perfectly, and the only mistakes are between versicolor and virginica. Details are in `reports/classification_report.txt`.

![Pair plot](reports/pairplot.png)
![Confusion matrix](reports/confusion_matrix.png)

## Insights
- Petal length and petal width separate the species far better than sepal measurements.
- Setosa is perfectly separable; versicolor and virginica overlap slightly.
- All five models reach 90-97%. With only 30 test flowers, one flower is 3.3 percentage points, so small differences between models are not meaningful.

## Run it
```bash
pip install -r requirements.txt
python src/train.py
python src/predict.py 5.1 3.5 1.4 0.2
```

## Project structure
```
src/train.py     EDA, model comparison, evaluation
src/predict.py   predict one flower from the command line
reports/         metrics, plots, saved model
```

## Tech
Python, pandas, scikit-learn, matplotlib.
