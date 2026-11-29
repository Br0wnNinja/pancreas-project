from pathlib import Path
from urllib.request import urlretrieve

import scanpy as sc
import pandas as pd
import anndata as ad
import numpy as np
from scipy.sparse import csr_matrix


# STEP 1: Create project folders

DATA = Path("data")
RESULTS = Path("results")

DATA.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)


# STEP 2: Download the four human donor datasets

samples = {
    "human1": "GSM2230757",
    "human2": "GSM2230758",
    "human3": "GSM2230759",
    "human4": "GSM2230760"
}

for donor, accession in samples.items():

    filename = f"{accession}_{donor}_umifm_counts.csv.gz"

    url = (
        "https://ftp.ncbi.nlm.nih.gov/geo/samples/"
        f"GSM2230nnn/{accession}/suppl/{filename}"
    )

    path = DATA / filename

    if not path.exists():
        print(f"Downloading {donor}...")
        urlretrieve(url, path)

    print(f"{donor} ready")


# STEP 3: Define a function to load each donor

def load_donor(donor, accession):

    path = DATA / f"{accession}_{donor}_umifm_counts.csv.gz"

    chunks = []

    for df in pd.read_csv(path, chunksize=256):

        obs = pd.DataFrame({
            "cell_type": df["assigned_cluster"].to_numpy(),
            "donor": donor
        })

        obs.index = donor + "_" + df.iloc[:, 0].astype(str)

        genes = df.columns[3:]

        X = csr_matrix(
            df.iloc[:, 3:].to_numpy(dtype=np.float32)
        )

        var = pd.DataFrame(index=genes)

        chunk = ad.AnnData(
            X=X,
            obs=obs,
            var=var
        )

        chunks.append(chunk)

    return ad.concat(chunks)


# STEP 4: Load and combine all four donors

datasets = []

for donor, accession in samples.items():

    print(f"Loading {donor}...")

    donor_data = load_donor(donor, accession)

    datasets.append(donor_data)

    print(donor, donor_data.shape)

adata = ad.concat(datasets)

print("\nCombined dataset:")
print(adata)


# STEP 5: Filter for alpha, beta, and delta cells

target_types = ["alpha", "beta", "delta"]

adata = adata[
    adata.obs["cell_type"].isin(target_types)
].copy()

print("\nFiltered dataset:")
print(adata)

print("\nCells per cell type:")
print(adata.obs["cell_type"].value_counts())

print("\nCells per donor and cell type:")
print(pd.crosstab(
    adata.obs["donor"],
    adata.obs["cell_type"]
))


# STEP 6: Normalize gene expression

# Preserve original counts
adata.layers["counts"] = adata.X.copy()

# Normalize total counts per cell
sc.pp.normalize_total(adata, target_sum=10000)

# Log transformation
sc.pp.log1p(adata)


# STEP 7: Plot gene expression by cell type

markers = ["INS", "GCG", "SST"]

plot = sc.pl.dotplot(
    adata,
    var_names=markers,
    groupby="cell_type",
    categories_order=["alpha", "beta", "delta"],
    use_raw=False,
    return_fig=True
)

plot.savefig(
    RESULTS / "marker_expression_by_cell_type.png",
    dpi=300
)

print("\nSaved marker expression by cell type.")


# STEP 8: Plot gene expression by donor and cell type

adata.obs["donor_cell_type"] = (
    adata.obs["donor"].astype(str)
    + " | "
    + adata.obs["cell_type"].astype(str)
)

order = [
    f"{donor} | {cell}"
    for donor in samples
    for cell in target_types
]

order = [
    group for group in order
    if group in adata.obs["donor_cell_type"].values
]

plot = sc.pl.dotplot(
    adata,
    var_names=markers,
    groupby="donor_cell_type",
    categories_order=order,
    use_raw=False,
    return_fig=True
)

plot.savefig(
    RESULTS / "marker_expression_by_donor.png",
    dpi=300
)

print("Saved marker expression by donor.")


# STEP 9: Save the processed dataset

adata.write_h5ad(DATA / "pancreas_processed.h5ad")

print("\nData exploration complete!")