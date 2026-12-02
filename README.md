# Breast Cancer Diagnosis: Comparing Classification Algorithms

Seven classic classifiers trained on the same data and compared with
precision, recall and F1 (positive class = malignant).

## Run
```bash
pip install -r requirements.txt
python classify.py
```
Outputs (in `outputs/`): result tables (`results_test.csv`, `results_cv.csv`) and
charts (`metrics_test.png`, `metrics_cv.png`, `confusion_matrices.png`).

## Method
- Dataset: Wisconsin Breast Cancer (569 patients, 30 features), built into scikit-learn.
- Stratified 80/20 train/test split + 5-fold stratified cross-validation.
- Models: Logistic Regression, KNN, SVM (RBF), Naive Bayes, Decision Tree,
  Random Forest, Gradient Boosting. Scale-sensitive models use a StandardScaler
  inside a pipeline, so scaling is fitted on training folds only (no leakage).
- Metrics: precision, recall, F1. Recall matters most here (a missed cancer is the costliest error).


