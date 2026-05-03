"""Dimensionality reduction: PCA, neighborhood graph, and UMAP."""

from __future__ import annotations

from dataclasses import dataclass

import anndata as ad
import scanpy as sc

from .utils import get_logger

logger = get_logger("dimensionality")


@dataclass
class DimReductionParams:
    """Parameters for PCA / neighbors / UMAP."""

    n_pcs: int = 50
    """Number of principal components to compute and use downstream."""

    n_neighbors: int = 15
    """Size of the local neighborhood used to build the kNN graph."""

    random_state: int = 0
    """Random seed for reproducibility (PCA, UMAP, neighbors)."""


def run_pca(adata: ad.AnnData, params: DimReductionParams) -> ad.AnnData:
    """Run PCA on highly variable genes (if flagged) or all genes otherwise."""
    use_hvg = "highly_variable" in adata.var.columns
    logger.info("PCA (n_comps=%d, use_highly_variable=%s)", params.n_pcs, use_hvg)
    sc.tl.pca(
        adata,
        n_comps=params.n_pcs,
        use_highly_variable=use_hvg,
        random_state=params.random_state,
    )
    return adata


def run_neighbors(adata: ad.AnnData, params: DimReductionParams) -> ad.AnnData:
    """Build a kNN graph in PCA space."""
    logger.info("Neighbors (k=%d, n_pcs=%d)", params.n_neighbors, params.n_pcs)
    sc.pp.neighbors(
        adata,
        n_neighbors=params.n_neighbors,
        n_pcs=params.n_pcs,
        random_state=params.random_state,
    )
    return adata


def run_umap(adata: ad.AnnData, params: DimReductionParams) -> ad.AnnData:
    """Compute a 2D UMAP embedding from the precomputed neighborhood graph."""
    logger.info("UMAP")
    sc.tl.umap(adata, random_state=params.random_state)
    return adata


def reduce_dimensions(adata: ad.AnnData, params: DimReductionParams) -> ad.AnnData:
    """Run PCA, neighbors, and UMAP in sequence."""
    run_pca(adata, params)
    run_neighbors(adata, params)
    run_umap(adata, params)
    return adata
