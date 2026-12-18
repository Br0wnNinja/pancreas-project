from pathlib import Path

import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from marker_ablation import normalize_without_markers

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)


# STEP 1: Load the processed dataset

DATA = Path("data")
RESULTS = Path("results")

RESULTS.mkdir(exist_ok=True)

adata = sc.read_h5ad(DATA / "pancreas_processed.h5ad")

X = adata.X
y = adata.obs["cell_type"].to_numpy()
donors = adata.obs["donor"].to_numpy()
genes = adata.var_names.to_numpy()

cell_types = ["alpha", "beta", "delta"]
unique_donors = sorted(set(donors))


# STEP 2: Define feature sets, preserving the original three comparisons.

markers = ["INS", "GCG", "SST"]

missing = set(markers) - set(genes)

if missing:
    raise ValueError(f"Missing marker genes: {missing}")

marker_mask = np.isin(genes, markers)

feature_sets = {
    "All genes": X,
    "Markers only": X[:, marker_mask],
    "Without markers (after norm.)": X[:, ~marker_mask],
    "Without markers (before norm.)": normalize_without_markers(adata, markers),
}

results = []
summary = []


# STEP 3: Loop through the four experiments

for model_name, X_selected in feature_sets.items():

    print("\n" + "=" * 50)
    print(f"MODEL: {model_name}")
    print("=" * 50)

    print("Number of genes:", X_selected.shape[1])

    all_true = []
    all_pred = []


    # STEP 4: Leave-one-donor-out validation

    for test_donor in unique_donors:

        train_mask = donors != test_donor
        test_mask = donors == test_donor

        X_train = X_selected[train_mask]
        X_test = X_selected[test_mask]

        y_train = y[train_mask]
        y_test = y[test_mask]


        # STEP 5: Train the classifier

        model = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        )

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)


        # STEP 6: Calculate performance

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

        print(f"\nTesting on {test_donor}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Balanced accuracy: {balanced_accuracy:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")

        results.append({
            "model": model_name,
            "donor": test_donor,
            "number_of_genes": X_selected.shape[1],
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "macro_f1": macro_f1
        })

        all_true.extend(y_test)
        all_pred.extend(y_pred)


    # STEP 7: Calculate combined performance

    summary.append({
        "model": model_name,
        "number_of_genes": X_selected.shape[1],
        "overall_accuracy": accuracy_score(
            all_true, all_pred
        ),
        "overall_balanced_accuracy": balanced_accuracy_score(
            all_true, all_pred
        ),
        "overall_macro_f1": f1_score(
            all_true,
            all_pred,
            labels=cell_types,
            average="macro",
            zero_division=0
        )
    })


# STEP 8: Save experiment results

results_df = pd.DataFrame(results)
summary_df = pd.DataFrame(summary)

results_df.to_csv(
    RESULTS / "model_comparison_by_donor.csv",
    index=False
)

summary_df.to_csv(
    RESULTS / "model_comparison_summary.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON:")
print(summary_df.to_string(index=False))


# STEP 9: Plot overall model performance

positions = np.arange(len(summary_df))
width = 0.25

fig, ax = plt.subplots(figsize=(10, 6))

metrics = [
    ("overall_accuracy", "Accuracy", "steelblue"),
    (
        "overall_balanced_accuracy",
        "Balanced Accuracy",
        "darkorange"
    ),
    ("overall_macro_f1", "Macro F1", "mediumpurple")
]

for i, (column, label, color) in enumerate(metrics):

    bars = ax.bar(
        positions + (i - 1) * width,
        summary_df[column] * 100,
        width,
        label=label,
        color=color
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3,
        fontsize=9
    )

ax.set_xticks(positions)
ax.set_xticklabels(summary_df["model"].str.replace(" (", "\n(", regex=False))
ax.set_ylabel("Performance (%)")
ax.set_title("Pancreatic Cell Classification: Feature Ablation")
ax.set_ylim(0, 110)
ax.legend(loc="lower center")
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    RESULTS / "model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# STEP 10: Plot performance across individual donors

fig, ax = plt.subplots(figsize=(10, 6))

for model_name in feature_sets:

    subset = results_df[
        results_df["model"] == model_name
    ]

    ax.plot(
        subset["donor"],
        subset["macro_f1"] * 100,
        marker="o",
        linewidth=2,
        label=model_name
    )

ax.set_title("Model Generalization Across Held-Out Donors")
ax.set_xlabel("Held-Out Donor")
ax.set_ylabel("Macro F1 (%)")
ax.set_ylim(0, 105)
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    RESULTS / "model_comparison_by_donor.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nModel comparison complete!")
