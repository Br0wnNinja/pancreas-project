from pathlib import Path

import scanpy as sc
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)


# STEP 1: Load the processed dataset

DATA = Path("data")
RESULTS = Path("results")

RESULTS.mkdir(exist_ok=True)

adata = sc.read_h5ad(DATA / "pancreas_processed.h5ad")

print("Loaded dataset:")
print(adata)


# STEP 2: Define features, labels, and donors

X = adata.X

y = adata.obs["cell_type"].to_numpy()

donors = adata.obs["donor"].to_numpy()

cell_types = ["alpha", "beta", "delta"]

unique_donors = sorted(set(donors))

print("\nNumber of cells:", X.shape[0])
print("Number of genes:", X.shape[1])
print("Donors:", unique_donors)


# STEP 3: Prepare containers for results

results = []

all_true = []
all_pred = []

predictions = []


# STEP 4: Leave-one-donor-out cross-validation

for test_donor in unique_donors:

    print(f"\nTesting on {test_donor}")

    train_mask = donors != test_donor
    test_mask = donors == test_donor

    X_train = X[train_mask]
    X_test = X[test_mask]

    y_train = y[train_mask]
    y_test = y[test_mask]

    print("Training cells:", X_train.shape[0])
    print("Testing cells:", X_test.shape[0])


    # STEP 5: Train the model

    model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)


    # STEP 6: Make predictions

    y_pred = model.predict(X_test)


    # STEP 7: Evaluate the model

    accuracy = accuracy_score(y_test, y_pred)

    balanced_accuracy = balanced_accuracy_score(
        y_test, y_pred
    )

    macro_f1 = f1_score(
        y_test,
        y_pred,
        labels=cell_types,
        average="macro",
        zero_division=0
    )

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Balanced accuracy: {balanced_accuracy:.4f}")
    print(f"Macro F1-score: {macro_f1:.4f}")

    print(classification_report(
        y_test,
        y_pred,
        labels=cell_types,
        zero_division=0
    ))

    results.append({
        "donor": test_donor,
        "training_cells": len(y_train),
        "testing_cells": len(y_test),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1
    })

    all_true.extend(y_test)
    all_pred.extend(y_pred)

    predictions.append(pd.DataFrame({
        "cell_id": adata.obs_names[test_mask],
        "donor": test_donor,
        "actual": y_test,
        "predicted": y_pred
    }))


    # STEP 8: Create a confusion matrix for each donor

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        labels=cell_types,
        cmap="Blues",
        values_format="d"
    )

    plt.title(f"Confusion Matrix - {test_donor}")
    plt.tight_layout()

    plt.savefig(
        RESULTS / f"confusion_matrix_{test_donor}.png",
        dpi=300
    )

    plt.close()


# STEP 9: Save donor-level results

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULTS / "donor_performance.csv",
    index=False
)

pd.concat(predictions, ignore_index=True).to_csv(
    RESULTS / "cell_predictions.csv",
    index=False
)

print("\nPerformance by donor:")
print(results_df.to_string(index=False))

print("\nMean accuracy:")
print(results_df["accuracy"].mean())

print("\nMean macro F1-score:")
print(results_df["macro_f1"].mean())


# STEP 10: Generate the combined confusion matrix

ConfusionMatrixDisplay.from_predictions(
    all_true,
    all_pred,
    labels=cell_types,
    cmap="Blues",
    values_format="d"
)

plt.title("Leave-One-Donor-Out Classification")
plt.tight_layout()

plt.savefig(
    RESULTS / "confusion_matrix_combined.png",
    dpi=300
)

plt.close()

print("\nOverall classification report:")

print(classification_report(
    all_true,
    all_pred,
    labels=cell_types,
    zero_division=0
))

print("\nTraining and evaluation complete!")