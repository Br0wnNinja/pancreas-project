# Pancreatic Cell Classification Using Single-Cell RNA Sequencing

## Overview

This project investigates whether machine learning can accurately
classify human pancreatic alpha, beta, and delta cells using
single-cell RNA sequencing (scRNA-seq) data from previously
unseen human donors.

Using Python, Scanpy, and scikit-learn, this project implements
a reproducible bioinformatics pipeline that combines gene
expression analysis, supervised machine learning, donor-wise
cross-validation, model interpretability, and feature ablation.

The all-gene classifier achieved 99.36% accuracy across
5,452 pancreatic endocrine cells from four human donors.

## Research Questions

1. Can gene expression distinguish pancreatic alpha, beta,
   and delta cells across unseen human donors?
2. Does the classifier recover established biological
   marker genes?
3. Can pancreatic cell types still be classified accurately
   after removing their canonical hormone marker features?

## Dataset

- Source: Baron et al. (2016)
- NCBI GEO accession: GSE84133
- Species: Homo sapiens
- Human donors: 4
- Sequencing technology: inDrop scRNA-seq
- Endocrine cells analyzed: 5,452

Dataset:
https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84133

### Cell Type Distribution

| Cell Type | Number of Cells | Primary Marker |
|---|---:|---|
| Alpha | 2,326 | GCG |
| Beta | 2,525 | INS |
| Delta | 601 | SST |
| Total | 5,452 | |

## Technologies

- Python 3.12
- Scanpy
- AnnData
- NumPy
- Pandas
- SciPy
- scikit-learn
- Matplotlib

## Methodology

### 1. Data Acquisition and Preprocessing

- Automatically download four human donor datasets from NCBI.
- Construct sparse gene expression matrices.
- Combine donor datasets using AnnData.
- Filter for alpha, beta, and delta cells.
- Preserve original gene expression counts.
- Normalize total expression to 10,000 counts per cell.
- Apply log1p transformation.

### 2. Exploratory Gene Expression Analysis

Canonical hormone marker expression was visualized across
pancreatic cell types and individual donors.

![Gene expression by cell type](results/marker_expression_by_cell_type.png)

![Gene expression by donor](results/marker_expression_by_donor.png)

The expression patterns were consistent with established
pancreatic biology, including elevated INS expression in
beta cells and elevated GCG expression in alpha cells.

### 3. Machine Learning

A logistic regression classifier was trained using normalized
gene expression as input features and researcher-provided
cell type annotations as target labels.

Class weighting was applied to account for differences
in cell type abundance.

### 4. Leave-One-Donor-Out Cross-Validation

Instead of randomly splitting individual cells, each model
was trained on three human donors and evaluated on the
remaining donor.

| Fold | Training Donors | Testing Donor |
|---|---|---|
| 1 | Human 2, 3, 4 | Human 1 |
| 2 | Human 1, 3, 4 | Human 2 |
| 3 | Human 1, 2, 4 | Human 3 |
| 4 | Human 1, 2, 3 | Human 4 |

This approach prevents cells from the same individual from
appearing in both training and testing sets within a fold.

## Results

### Overall Classification Performance

| Metric | Result |
|---|---:|
| Overall Accuracy | 99.36% |
| Balanced Accuracy | 99.06% |
| Macro F1-Score | 99.02% |
| Correct Predictions | 5,417 |
| Incorrect Predictions | 35 |

![Combined confusion matrix](results/confusion_matrix_combined.png)

### Performance Across Held-Out Donors

| Donor | Test Cells | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Human 1 | 1,322 | 99.24% | 98.95% |
| Human 2 | 1,172 | 99.83% | 99.75% |
| Human 3 | 2,078 | 99.13% | 98.17% |
| Human 4 | 880 | 99.43% | 99.23% |

Delta cells had the lowest recall, potentially reflecting
differences in cell type abundance and expression patterns.

## Gene Importance Analysis

Logistic regression coefficients were averaged across the
four training folds to identify consistently predictive genes.

![Top predictive genes](results/top_predictive_genes.png)

The highest-ranked genes for each cell type were:

| Alpha Cells | Beta Cells | Delta Cells |
|---|---|---|
| GCG | INS | SST |
| TTR | IAPP | RBP4 |
| ALDH1A1 | ADCYAP1 | AQP3 |
| TM4SF4 | HADH | S100A6 |
| CLU | DLK1 | SEC11C |

The canonical hormone marker for each cell type ranked first
in the corresponding classifier coefficient ranking.

This demonstrates agreement between the learned classification
patterns and established pancreatic biology.

The error bars represent the standard deviation of coefficients
across training folds, rather than confidence intervals.

## Feature Ablation Experiment

The table and figures below compare four feature sets using the same
classifier and leave-one-donor-out splits. In the original
marker-free run, INS, GCG, and SST were removed **after** total-count
normalization, so their counts still affected how the other genes were scaled.

The pipeline now also runs a fourth comparison: it removes INS, GCG, and SST
from raw counts first, then scales the remaining counts to 10,000 per cell
and applies log1p. That run uses the same cells, donor splits, and classifier
as the original comparison. Run `python reproduce.py` to regenerate the
comparison figures and CSVs.

| Feature Set | Accuracy | Balanced Accuracy | Macro F1 |
|---|---:|---:|---:|
| All Genes | 99.36% | 99.06% | 99.02% |
| INS, GCG, SST Only | 98.62% | 98.31% | 97.97% |
| Without INS, GCG, SST (removed after normalization) | 99.30% | 99.15% | 98.87% |
| Without INS, GCG, SST (removed before normalization) | 99.41% | 99.03% | 99.00% |

![Model comparison](results/model_comparison.png)

![Donor-wise model comparison](results/model_comparison_by_donor.png)

### Key Findings

- Three canonical hormone marker features achieved 98.62%
  classification accuracy.
- Removing the markers after normalization reduced accuracy by 0.06
  percentage points. Removing them before normalization gave 99.41%
  accuracy versus 99.36% for all genes. Balanced accuracy was slightly
  lower, and four donors are not enough to establish a performance gain.
- Broader gene expression patterns remained highly predictive
  of pancreatic cell identity.
- All three feature sets performed well across the four
  held-out donors.

## Reproducing the Results

Python 3.12 is recommended.

Clone or download this repository, then open a terminal
inside the project directory.

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Reproduce the entire analysis with one command:

```bash
python reproduce.py
```

The pipeline automatically:

1. Downloads the human pancreas datasets.
2. Preprocesses gene expression data.
3. Generates marker expression plots.
4. Trains and evaluates the classifiers.
5. Generates confusion matrices.
6. Calculates gene coefficient rankings.
7. Performs feature ablation experiments.

All generated figures and evaluation metrics are saved in the `results/`
directory. If the processed dataset already exists, rerun just the feature
comparison with `python model_comparison.py`. Run the preprocessing regression
tests with `python -m unittest discover -s tests`.

## Repository Structure

```text
pancreas-project/
├── explore.py
├── train.py
├── gene_importance.py
├── model_comparison.py
├── marker_ablation.py
├── tests/
├── reproduce.py
├── requirements.txt
├── .gitignore
├── README.md
└── results/
```

| File | Purpose |
|---|---|
| explore.py | Data acquisition, preprocessing and visualization |
| train.py | Classification and donor-wise validation |
| gene_importance.py | Model coefficient analysis |
| model_comparison.py | Feature ablation experiments |
| marker_ablation.py | Raw-count marker removal and normalization |
| reproduce.py | Complete reproducibility pipeline |
| requirements.txt | Python dependency versions |

## Limitations

- Only four human donors from a single study were evaluated.
- Generalization across independent datasets and sequencing
  technologies has not been established.
- The classifier predicts existing researcher-provided labels
  rather than independently discovering cell types.
- Predictive gene coefficients do not establish biological
  causation.
- The original marker-free result used post-normalization removal; the
  new pre-normalization run is reported separately.
- The classification task is restricted to three known
  pancreatic endocrine cell types.

## Future Work

- Validate the classifier on independent pancreas datasets.
- Compare logistic regression with alternative classifiers.
- Investigate misclassified cells and donor-specific variation.
- Extend classification to additional pancreatic cell types.
- Explore dimensionality reduction and UMAP visualization.

## Reference

Baron, M., et al. (2016). A Single-Cell Transcriptomic Map
of the Human and Mouse Pancreas Reveals Inter- and
Intra-cell Population Structure. Cell Systems, 3(4),
346–360.e4.

https://doi.org/10.1016/j.cels.2016.08.011

## Author

Zuhair Rassiwala Computer Engineering Student | Bioinformatics Minor

University of California, Santa Cruz

Expected Graduation: June 2028

Independent computational biology and machine learning
portfolio project.
