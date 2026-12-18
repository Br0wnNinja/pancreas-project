import unittest

import anndata as ad
import numpy as np
from scipy.sparse import csr_matrix

from marker_ablation import normalize_without_markers


class MarkerAblationTests(unittest.TestCase):
    def test_marker_counts_do_not_affect_remaining_features(self):
        # These cells have identical non-marker counts and different marker counts.
        counts = np.array([[2, 1000, 6, 2000, 3000], [2, 0, 6, 0, 0]], dtype=np.float32)
        adata = ad.AnnData(X=csr_matrix(np.full_like(counts, 7)))
        adata.var_names = ["GeneA", "INS", "GeneB", "GCG", "SST"]
        adata.layers["counts"] = csr_matrix(counts)

        features = normalize_without_markers(adata, ["INS", "GCG", "SST"])

        expected = np.log1p([[2500, 7500], [2500, 7500]])
        np.testing.assert_allclose(features.toarray(), expected, rtol=1e-6)
        np.testing.assert_array_equal(adata.layers["counts"].toarray(), counts)
        np.testing.assert_array_equal(adata.X.toarray(), np.full_like(counts, 7))

    def test_missing_raw_counts_cannot_fall_back_to_normalized_values(self):
        adata = ad.AnnData(X=np.array([[2.0, 5.0]]))
        adata.var_names = ["GeneA", "INS"]
        with self.assertRaisesRegex(ValueError, "Missing raw counts"):
            normalize_without_markers(adata, ["INS"])


if __name__ == "__main__":
    unittest.main()
