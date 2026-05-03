"""Shared pytest fixtures for the scRNA-Flow test suite."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest


def _make_synthetic_counts(
    n_cells: int = 60,
    n_genes: int = 40,
    *,
    seed: int = 0,
    mito_prefix: str = "MT-",
    ribo_prefixes: tuple[str, ...] = ("RPS", "RPL"),
    n_mito_genes: int = 4,
    n_ribo_genes: int = 4,
) -> ad.AnnData:
    """Build a small synthetic AnnData object with known mito/ribo genes.

    Counts are Poisson-distributed so QC metrics are realistic but cheap to
    compute. The first ``n_mito_genes`` are named with the mitochondrial
    prefix and the next ``n_ribo_genes`` with ribosomal prefixes.
    """
    rng = np.random.default_rng(seed)
    counts = rng.poisson(lam=2.0, size=(n_cells, n_genes)).astype(np.float32)

    var_names: list[str] = []
    for i in range(n_mito_genes):
        var_names.append(f"{mito_prefix}GENE{i}")
    for i in range(n_ribo_genes):
        prefix = ribo_prefixes[i % len(ribo_prefixes)]
        var_names.append(f"{prefix}GENE{i}")
    n_normal = n_genes - len(var_names)
    var_names.extend(f"GENE{i:04d}" for i in range(n_normal))

    obs = pd.DataFrame(index=[f"cell_{i:04d}" for i in range(n_cells)])
    var = pd.DataFrame(index=var_names)
    return ad.AnnData(X=counts, obs=obs, var=var)


@pytest.fixture
def synthetic_adata() -> ad.AnnData:
    """Default synthetic dataset used across tests."""
    return _make_synthetic_counts()


@pytest.fixture
def synthetic_factory():
    """Allow individual tests to tweak the synthetic dataset."""
    return _make_synthetic_counts
