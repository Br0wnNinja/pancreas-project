from pathlib import Path

import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression


# STEP 1: Load processed data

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


# STEP 2: Store coefficients for each cell type

coefficients = {
    cell_type: []
    for cell_type in cell_types
}


# STEP 3: Retrain the four models

for test_donor in unique_donors:

    print(f"Training without {test_donor}...")

    train_mask = donors != test_donor

    X_train = X[train_mask]
    y_train = y[train_mask]

    model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)


    # STEP 4: Extract gene coefficients

    for cell_type in cell_types:

        class_index = list(model.classes_).index(cell_type)

        weights = model.coef_[class_index]

        coefficients[cell_type].append(weights)


# STEP 5: Average coefficients across all four models

rankings = []

for cell_type in cell_types:

    fold_weights = np.stack(coefficients[cell_type])

    mean_weights = np.mean(fold_weights, axis=0)

    std_weights = np.std(fold_weights, axis=0)

    gene_table = pd.DataFrame({
        "gene": genes,
        "cell_type": cell_type,
        "mean_coefficient": mean_weights,
        "std_coefficient": std_weights
    })

    gene_table = gene_table.sort_values(
        "mean_coefficient",
        ascending=False
    ).reset_index(drop=True)

    gene_table["rank"] = gene_table.index + 1

    rankings.append(gene_table)

    print(f"\nTop 10 genes for {cell_type} cells:")

    print(gene_table.head(10).to_string(index=False))


# STEP 6: Save all gene rankings

importance_df = pd.concat(
    rankings,
    ignore_index=True
)

importance_df.to_csv(
    RESULTS / "gene_importance.csv",
    index=False
)


# STEP 7: Plot the top 10 genes for each cell type

colors = {
    "alpha": "darkorange",
    "beta": "steelblue",
    "delta": "mediumpurple"
}

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 6)
)

for ax, cell_type in zip(axes, cell_types):

    top_genes = importance_df[
        importance_df["cell_type"] == cell_type
    ].head(10)

    ax.barh(
        top_genes["gene"],
        top_genes["mean_coefficient"],
        color=colors[cell_type],
        xerr=top_genes["std_coefficient"],
        capsize=3
    )

    ax.invert_yaxis()

    ax.set_title(f"{cell_type.capitalize()} Cells")

    ax.set_xlabel("Mean logistic regression coefficient")


fig.suptitle(
    "Top Predictive Genes Across Four Training Folds",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    RESULTS / "top_predictive_genes.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# STEP 8: Check known biological markers

known_markers = {
    "alpha": "GCG",
    "beta": "INS",
    "delta": "SST"
}

print("\nKnown biological marker rankings:")

for cell_type, gene in known_markers.items():

    marker = importance_df[
        (importance_df["cell_type"] == cell_type) &
        (importance_df["gene"] == gene)
    ]

    print(marker.to_string(index=False))


print("\nGene importance analysis complete!")