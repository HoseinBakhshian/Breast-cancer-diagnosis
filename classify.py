"""
Breast cancer diagnosis: comparing classification algorithms
============================================================

What this script does:
  1. Loads the breast cancer dataset (built into scikit-learn, no download needed).
  2. Splits it into train / test sets (stratified, so both keep the same class ratio).
  3. Trains 7 classic classification algorithms on exactly the same data.
  4. Evaluates each one with precision, recall and F1 (positive class = malignant).
  5. Also runs 5-fold cross-validation, because the test set is small.
  6. Saves a results table and charts into the "outputs" folder.

Run it:
  python classify.py
"""

import os

import matplotlib

matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42
OUTPUT_DIR = "outputs"


# ----------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------
def load_data():
    """In scikit-learn, target 0 = malignant and 1 = benign.
    We flip it so that 1 = malignant. Then "positive" means "has cancer",
    and recall answers: "what share of real cancers did we catch?"."""
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = (data.target == 0).astype(int)  # 1 = malignant, 0 = benign
    return X, y


# ----------------------------------------------------------------------
# 2. Models
# ----------------------------------------------------------------------
def get_models():
    """Models that depend on feature scale (distances, gradients) get a StandardScaler.
    Tree-based models and Naive Bayes do not need it."""
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=SEED)),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    }


# ----------------------------------------------------------------------
# 3. Plots
# ----------------------------------------------------------------------
def plot_metrics(results, title, path):
    """Grouped bar chart: precision, recall and F1 for every model."""
    metrics = ["Precision", "Recall", "F1"]
    x = np.arange(len(results))
    width = 0.26

    plt.figure(figsize=(11, 5))
    for i, metric in enumerate(metrics):
        plt.bar(x + (i - 1) * width, results[metric], width, label=metric)
    plt.xticks(x, results["Model"], rotation=20, ha="right")
    lowest = results[metrics].to_numpy().min()
    plt.ylim(max(0.0, lowest - 0.05), 1.06)  # zoomed in so the differences are visible
    plt.ylabel("Score")
    plt.title(title)
    plt.legend(loc="upper center", ncol=3)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_confusion_matrices(matrices, path):
    n = len(matrices)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows))
    axes = axes.ravel()
    for ax, (name, cm) in zip(axes, matrices.items()):
        ax.imshow(cm, cmap="Blues")
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, value, ha="center", va="center",
                    color="white" if value > cm.max() / 2 else "black", fontsize=14)
        ax.set_xticks([0, 1], ["Benign", "Malignant"])
        ax.set_yticks([0, 1], ["Benign", "Malignant"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(name, fontsize=10)
    for ax in axes[n:]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ----------------------------------------------------------------------
# 4. Main
# ----------------------------------------------------------------------
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    X, y = load_data()
    print(f"Dataset: {X.shape[0]} patients, {X.shape[1]} features")
    print(f"Malignant: {y.sum()} ({y.mean():.0%}), Benign: {(1 - y).sum()} ({1 - y.mean():.0%})\n")

    # stratify=y keeps the malignant/benign ratio the same in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    models = get_models()
    test_rows, cv_rows, matrices = [], [], {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    for name, model in models.items():
        # --- A) train on the training set, evaluate on the held-out test set ---
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        matrices[name] = confusion_matrix(y_test, pred)
        test_rows.append({
            "Model": name,
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "Missed cancers (FN)": fn,
            "False alarms (FP)": fp,
        })

        # --- B) 5-fold cross-validation on ALL data (more reliable than one split) ---
        scores = cross_validate(model, X, y, cv=cv, scoring=["precision", "recall", "f1"])
        cv_rows.append({
            "Model": name,
            "Precision": scores["test_precision"].mean(),
            "Recall": scores["test_recall"].mean(),
            "F1": scores["test_f1"].mean(),
            "F1 std": scores["test_f1"].std(),
        })
        print(f"done: {name}")

    test_results = pd.DataFrame(test_rows).sort_values("F1", ascending=False).reset_index(drop=True)
    cv_results = pd.DataFrame(cv_rows).sort_values("F1", ascending=False).reset_index(drop=True)

    pd.set_option("display.width", 120)
    print(f"\n=== Test set results ({len(y_test)} patients, positive class = malignant) ===")
    print(test_results.round(3).to_string(index=False))
    print("\n=== 5-fold cross-validation results (mean over folds) ===")
    print(cv_results.round(3).to_string(index=False))

    test_results.round(4).to_csv(os.path.join(OUTPUT_DIR, "results_test.csv"), index=False)
    cv_results.round(4).to_csv(os.path.join(OUTPUT_DIR, "results_cv.csv"), index=False)
    plot_metrics(test_results, "Test set: precision, recall and F1",
                 os.path.join(OUTPUT_DIR, "metrics_test.png"))
    plot_metrics(cv_results, "5-fold cross-validation: precision, recall and F1",
                 os.path.join(OUTPUT_DIR, "metrics_cv.png"))
    plot_confusion_matrices(matrices, os.path.join(OUTPUT_DIR, "confusion_matrices.png"))

    best = cv_results.iloc[0]
    print(f"\nBest model by cross-validated F1: {best['Model']} (F1 = {best['F1']:.3f})")
    print(f"Saved tables and charts in '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    main()
