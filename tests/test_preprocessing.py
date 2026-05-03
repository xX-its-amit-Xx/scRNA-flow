"""Unit tests for normalization, log-transform, and HVG selection."""

from __future__ import annotations

import numpy as np
import pytest

from scrna_flow import preprocessing, qc


def test_normalize_caches_raw_counts(synthetic_adata):
    """After normalize_and_log, the original counts must be stashed losslessly
    in layers['counts'] for downstream consumers (e.g. seurat_v3 HVG, marker
    plotting on raw counts)."""
    raw = synthetic_adata.X.copy()
    params = preprocessing.NormalizationParams()
    preprocessing.normalize_and_log(synthetic_adata, params)
    np.testing.assert_array_equal(synthetic_adata.layers["counts"], raw)


def test_log_transform_applied(synthetic_adata):
    """Scanpy stores the log1p base in adata.uns['log1p'] when log1p runs;
    using that marker is more robust than reasoning about value bounds."""
    params = preprocessing.NormalizationParams()
    preprocessing.normalize_and_log(synthetic_adata, params)
    assert "log1p" in synthetic_adata.uns
    # And the matrix must remain non-negative (log1p of non-negative input).
    assert (np.asarray(synthetic_adata.X) >= 0).all()


def test_normalize_total_brings_libraries_close_to_target(synthetic_factory):
    """After normalize_total but BEFORE log1p, every cell's row sum should
    equal target_sum to within floating-point tolerance."""
    import scanpy as sc

    adata = synthetic_factory(n_cells=40, n_genes=20)
    target = 5e3
    sc.pp.normalize_total(adata, target_sum=target)
    row_sums = np.asarray(adata.X.sum(axis=1)).ravel()
    np.testing.assert_allclose(row_sums, target, rtol=1e-4)


def test_select_highly_variable_genes_marks_subset(synthetic_factory):
    # Need a slightly larger gene set so HVG selection has room to work.
    adata = synthetic_factory(n_cells=200, n_genes=80, seed=7)
    params = preprocessing.NormalizationParams(n_top_genes=20)
    preprocessing.normalize_and_log(adata, params)
    preprocessing.select_highly_variable_genes(adata, params)

    assert "highly_variable" in adata.var.columns
    n_hvg = int(adata.var["highly_variable"].sum())
    # Scanpy may return slightly fewer than requested if ties / cutoffs apply.
    assert 1 <= n_hvg <= 20
    # AnnData should not have been subset — full gene set still present.
    assert adata.n_vars == 80


def test_preprocess_runs_end_to_end(synthetic_factory):
    adata = synthetic_factory(n_cells=120, n_genes=60, seed=3)
    params = preprocessing.NormalizationParams(target_sum=1e4, n_top_genes=15)
    preprocessing.preprocess(adata, params)
    assert "highly_variable" in adata.var.columns
    assert "log1p" in adata.uns


@pytest.mark.parametrize("target_sum", [1e3, 1e4, 5e4])
def test_normalization_target_sum_parameter_accepted(synthetic_factory, target_sum):
    adata = synthetic_factory(n_cells=30, n_genes=15)
    params = preprocessing.NormalizationParams(target_sum=target_sum)
    preprocessing.normalize_and_log(adata, params)
    # No assertion on exact values — we just verify the parameter is wired
    # through and the call returns without error.
    assert adata.X is not None


def test_preprocess_with_scale_zero_centers_gene_means(synthetic_factory):
    """When --scale is on, every gene should end up close to zero mean."""
    adata = synthetic_factory(n_cells=200, n_genes=50, seed=11)
    params = preprocessing.NormalizationParams(n_top_genes=20, scale=True)
    preprocessing.preprocess(adata, params)
    means = np.asarray(adata.X).mean(axis=0)
    np.testing.assert_allclose(means, 0.0, atol=1e-5)


def test_seurat_v3_hvg_uses_cached_counts_layer(synthetic_factory):
    """seurat_v3 expects raw counts; we stash them in layers['counts'] during
    normalize_and_log, so HVG selection should succeed with that flavor."""
    adata = synthetic_factory(n_cells=200, n_genes=80, seed=2)
    params = preprocessing.NormalizationParams(
        n_top_genes=15, hvg_flavor="seurat_v3",
    )
    preprocessing.normalize_and_log(adata, params)
    preprocessing.select_highly_variable_genes(adata, params)
    assert "highly_variable" in adata.var.columns
    assert int(adata.var["highly_variable"].sum()) >= 1


def test_seurat_v3_without_counts_layer_raises(synthetic_factory):
    """Calling seurat_v3 HVG without the counts layer cached must error
    cleanly rather than letting Scanpy fail with an opaque traceback."""
    adata = synthetic_factory(n_cells=50, n_genes=20)
    params = preprocessing.NormalizationParams(hvg_flavor="seurat_v3")
    # Skip normalize_and_log so layers['counts'] is never populated.
    with pytest.raises(RuntimeError, match="seurat_v3"):
        preprocessing.select_highly_variable_genes(adata, params)
