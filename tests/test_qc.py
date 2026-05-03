"""Unit tests for the QC module.

Covers:
- Mitochondrial / ribosomal gene flagging by symbol prefix and by explicit
  custom-gene list.
- The Ensembl-ID warning users get when prefix matching silently flags zero
  mitochondrial genes.
- Per-cell QC metric computation (totals, gene counts, % mito, % ribo).
- Filter logic for min/max genes, max mito %, and min cells.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from scrna_flow import qc


def test_mitochondrial_genes_flagged_by_default_prefixes(synthetic_adata):
    qc.annotate_mito_genes(synthetic_adata)
    mt_mask = synthetic_adata.var["mt"].to_numpy()
    flagged = synthetic_adata.var_names[mt_mask].tolist()
    # The synthetic builder names the first genes MT-GENE0..3
    assert flagged == ["MT-GENE0", "MT-GENE1", "MT-GENE2", "MT-GENE3"]


def test_mitochondrial_genes_respect_custom_prefix(synthetic_factory):
    adata = synthetic_factory(mito_prefix="mt-", n_mito_genes=2)
    # Default prefixes include "mt-" too; ensure detection still works.
    qc.annotate_mito_genes(adata)
    assert int(adata.var["mt"].sum()) == 2


def test_ribosomal_gene_flagging(synthetic_adata):
    qc.annotate_ribo_genes(synthetic_adata)
    assert int(synthetic_adata.var["ribo"].sum()) == 4


def test_compute_qc_metrics_adds_expected_columns(synthetic_adata):
    qc.compute_qc_metrics(synthetic_adata)
    for col in ("n_genes_by_counts", "total_counts", "pct_counts_mt", "pct_counts_ribo"):
        assert col in synthetic_adata.obs.columns
    # Sanity: percentages are within [0, 100]
    assert (synthetic_adata.obs["pct_counts_mt"] >= 0).all()
    assert (synthetic_adata.obs["pct_counts_mt"] <= 100).all()
    # Sanity: total counts equals row sums of the matrix
    expected_totals = np.asarray(synthetic_adata.X.sum(axis=1)).ravel()
    np.testing.assert_allclose(
        synthetic_adata.obs["total_counts"].to_numpy(),
        expected_totals,
        rtol=1e-5,
    )


def test_compute_qc_metrics_handles_no_mito_genes(synthetic_factory):
    adata = synthetic_factory(n_mito_genes=0, n_ribo_genes=0)
    qc.compute_qc_metrics(adata)
    # The QC pipeline guarantees these columns exist even if no MT/ribo genes
    # are present, so downstream filters always have something to look at.
    assert "pct_counts_mt" in adata.obs.columns
    assert "pct_counts_ribo" in adata.obs.columns
    assert (adata.obs["pct_counts_mt"] == 0).all()


def test_apply_qc_filters_min_genes_drops_low_cells(synthetic_factory):
    adata = synthetic_factory(n_cells=50, n_genes=30, seed=42)
    qc.compute_qc_metrics(adata)

    # Force-zero out the first 5 cells so they fall below min_genes.
    adata.X[:5, :] = 0
    qc.compute_qc_metrics(adata)

    params = qc.QCFilterParams(min_genes=1, max_genes=None, max_mito_pct=None, min_cells=0)
    filtered, report = qc.apply_qc_filters(adata, params)
    assert filtered.n_obs == 45
    assert report.cells_removed["min_genes<1"] == 5


def test_apply_qc_filters_max_mito_pct(synthetic_factory):
    adata = synthetic_factory(n_cells=20, n_genes=10, n_mito_genes=2, n_ribo_genes=0)
    qc.compute_qc_metrics(adata)
    # Inject an artificial high-mito cell.
    adata.obs.loc[adata.obs_names[0], "pct_counts_mt"] = 99.0

    params = qc.QCFilterParams(min_genes=0, max_mito_pct=20.0, min_cells=0)
    filtered, report = qc.apply_qc_filters(adata, params)
    assert filtered.n_obs == 19
    assert report.cells_removed["max_mito_pct>20.0"] == 1


def test_apply_qc_filters_max_genes(synthetic_factory):
    adata = synthetic_factory(n_cells=20, n_genes=10)
    qc.compute_qc_metrics(adata)
    # Force one cell to have all genes detected -> should be filtered out.
    adata.obs.loc[adata.obs_names[0], "n_genes_by_counts"] = 10_000

    params = qc.QCFilterParams(min_genes=0, max_genes=100, min_cells=0)
    filtered, report = qc.apply_qc_filters(adata, params)
    assert filtered.n_obs == 19
    assert report.cells_removed["max_genes>100"] == 1


def test_apply_qc_filters_min_cells_drops_rare_genes(synthetic_factory):
    adata = synthetic_factory(n_cells=30, n_genes=20, seed=1)
    qc.compute_qc_metrics(adata)
    # Make gene 0 expressed in zero cells -> should be filtered when min_cells>=1
    adata.X[:, 0] = 0

    params = qc.QCFilterParams(min_genes=0, min_cells=1)
    filtered, report = qc.apply_qc_filters(adata, params)
    assert filtered.n_vars == 19
    # min_genes=0 short-circuits the cell filter, so no cell filter key is added.
    assert not any(k.startswith("min_genes<") for k in report.cells_removed)
    # Gene-level filter recorded its 1-gene removal under the expected key.
    assert report.genes_removed["min_cells<1"] == 1


def test_qc_filter_report_dict_roundtrip(synthetic_adata):
    qc.compute_qc_metrics(synthetic_adata)
    _, report = qc.apply_qc_filters(synthetic_adata, qc.QCFilterParams())
    payload = report.as_dict()
    assert {"n_cells_before", "n_cells_after", "cells_removed", "genes_removed"} <= payload.keys()


def test_qc_filter_does_not_mutate_original(synthetic_adata):
    qc.compute_qc_metrics(synthetic_adata)
    n_before = synthetic_adata.n_obs
    _, _ = qc.apply_qc_filters(synthetic_adata, qc.QCFilterParams(min_genes=1, min_cells=1))
    # Original AnnData should still have its full cell complement.
    assert synthetic_adata.n_obs == n_before


def test_ensembl_id_var_names_warn_about_zero_mito(synthetic_factory, caplog):
    """When no mito genes are flagged AND var_names look like Ensembl IDs,
    the user gets a loud warning pointing at the actual cause."""
    adata = synthetic_factory(n_mito_genes=0, n_ribo_genes=0, n_cells=20, n_genes=10)
    # Replace var_names with Ensembl-looking IDs so the heuristic fires.
    adata.var_names = [f"ENSG{i:011d}" for i in range(adata.n_vars)]

    with caplog.at_level(logging.WARNING, logger="scrna_flow.qc"):
        qc.annotate_mito_genes(adata)

    assert any("Ensembl" in r.getMessage() for r in caplog.records), \
        f"expected Ensembl-ID warning, got: {[r.getMessage() for r in caplog.records]}"


def test_annotate_mito_genes_with_custom_list(synthetic_factory):
    """The custom_genes escape hatch flags exactly the listed genes by name."""
    adata = synthetic_factory(n_mito_genes=0, n_ribo_genes=0, n_cells=10, n_genes=8)
    qc.annotate_mito_genes(adata, custom_genes=["GENE0000", "GENE0003"])
    flagged = adata.var_names[adata.var["mt"].to_numpy()].tolist()
    assert sorted(flagged) == ["GENE0000", "GENE0003"]


def test_no_mito_warning_when_genes_found(synthetic_adata, caplog):
    """When the prefix DOES match genes, no warning should fire."""
    with caplog.at_level(logging.WARNING, logger="scrna_flow.qc"):
        qc.annotate_mito_genes(synthetic_adata)
    assert not any(r.levelno >= logging.WARNING for r in caplog.records)
