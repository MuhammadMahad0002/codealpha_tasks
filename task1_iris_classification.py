"""
===========================================================================
 TASK 1 : Iris Flower Classification
===========================================================================
Goal:
  Use measurements of Iris flowers (sepal length/width, petal length/width)
  as features and train a machine learning model to classify the species
  (setosa, versicolor, virginica).

This script:
  1. Loads the classic Iris dataset from scikit-learn (no download needed).
  2. Explores the data (feature distribution, class balance).
  3. Splits data into train / test sets.
  4. Trains several classifiers:
       - Logistic Regression
       - Support Vector Machine (RBF kernel)
       - Random Forest
       - K-Nearest Neighbors
  5. Evaluates accuracy, classification report and confusion matrix.
  6. Saves visualizations to plots/ and prints a summary.
===========================================================================
"""

import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

def _get_base_dir():
    """Absolute base dir that works both as script and inside a notebook."""
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except NameError:  # __file__ is not defined in Jupyter
        return os.getcwd()


BASE_DIR = _get_base_dir()
OUTPUT_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")

# --------------------------------------------------------------------------
# 1) LOAD DATA
#    The Iris dataset ships with scikit-learn, so no CSV/Kaggle login is
#    required. It contains 150 samples (50 per species) with 4 features.
# --------------------------------------------------------------------------
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = [iris.target_names[i] for i in iris.target]
df["target"] = iris.target

print("=" * 70)
print("IRIS FLOWER CLASSIFICATION")
print("=" * 70)
print("\n[1] Dataset shape:", df.shape)
print("\n[2] First 5 rows:")
print(df.head())
print("\n[3] Class balance:")
print(df["species"].value_counts())
print("\n[4] Feature statistics:")
print(df.describe().T)
# --------------------------------------------------------------------------
# 2) EXPLORATORY VISUALISATION
# --------------------------------------------------------------------------
# Pairplot coloured by species
fig_pair = sns.pairplot(df, hue="species", diag_kind="kde", markers=["o", "s", "D"])
fig_pair.fig.suptitle("Iris feature pairplot by species", y=1.02)
fig_pair.savefig(os.path.join(OUTPUT_DIR, "task1_pairplot.png"), bbox_inches="tight")
plt.close()
print("\n[5] Saved pairplot -> plots/task1_pairplot.png")

# Correlation heatmap
plt.figure(figsize=(8, 6))
corr = df.iloc[:, :4].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature correlation heatmap")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "task1_correlation.png"), bbox_inches="tight")
plt.close()
print("[6] Saved correlation heatmap -> plots/task1_correlation.png")

# --------------------------------------------------------------------------
# 3) SPLIT TRAIN / TEST
# --------------------------------------------------------------------------
X = iris.data
y = iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"\n[7] Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# Feature scaling helps distance/regularisation-based models (SVM, LR, KNN)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# --------------------------------------------------------------------------
# 4) BUILD & EVALUATE MULTIPLE MODELS
# --------------------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Support Vector Machine (RBF)": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
}

print("\n[8] Model evaluation on test set:")
print("-" * 70)

results = {}

for name, model in models.items():
    # Standardised features are used for LR, SVM and KNN; Random Forest
    # works fine either way but the scaler preserves feature ranges.
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc

    cm = confusion_matrix(y_test, y_pred)
    print(f"\n*** {name} - Accuracy: {acc:.4f} ***")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))

    # Confusion matrix heatmap per model
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=iris.target_names, yticklabels=iris.target_names)
    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR,
                             f"task1_cm_{name.replace(' ', '_').replace('(', '').replace(')', '')}.png"),
                bbox_inches="tight")
    plt.close()

# --------------------------------------------------------------------------
# 5) SUMMARY
# --------------------------------------------------------------------------
print("\n\n" + "=" * 70)
print("SUMMARY - MODEL ACCURACY COMPARISON")
print("=" * 70)
best_model = max(results, key=results.get)
for name, acc in results.items():
    bar = "#" * int(acc * 50)
    print(f"{name:<36} {acc:.4f}  {bar}")
print(f"\nBest model: {best_model} with accuracy {results[best_model]:.4f}")

# --------------------------------------------------------------------------
# 6) DEMO: predict one new sample (first test row)
# --------------------------------------------------------------------------
sample = X_test_sc[0].reshape(1, -1)
pred = models[best_model].predict(sample)[0]
print(f"\n[Demo] Best model ({best_model}) predicts test sample as "
      f"'{iris.target_names[pred]}'.")
print("\nDone. Inspect plots in the 'plots' folder.\n")
