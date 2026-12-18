"""Preprocessing for the strictly marker-free feature set."""

import anndata as ad
import scanpy as sc


def normalize_without_markers(adata, markers):
    """Return non-marker features scaled from raw counts, without changing adata."""
    if "counts" not in adata.layers:
        raise ValueError("Missing raw counts layer; regenerate it with python explore.py.")

    mask = ~adata.var_names.isin(markers)
    if not mask.any():
        raise ValueError("No genes remain after removing markers.")

    # Subset before calculating each cell's total so marker counts cannot
    # affect any of the remaining features through the scaling denominator.
    marker_free = ad.AnnData(X=adata.layers["counts"][:, mask].copy())
    sc.pp.normalize_total(marker_free, target_sum=10_000)
    sc.pp.log1p(marker_free)
    return marker_free.X
