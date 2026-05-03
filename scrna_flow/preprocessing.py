"""Normalization, log-transformation, and highly variable gene selection."""

from __future__ import annotations

from dataclasses import dataclass

import anndata as ad
import scanpy as sc

from .utils import get_logger

logger = get_logger("preprocessing")


@dataclass
class NormalizationParams:
    """Parameters controlling normalization and HVG selection.

    Notes
    -----
    The pipeline runs ``normalize_total`` -> ``log1p`` -> HVG selection ->
    optional ``scale``. This ordering is correct for ``hvg_flavor="seurat"``
    (which expects log-normalized input) and for ``"cell_ranger"``. Choosing
    ``"seurat_v3"`` requires *raw counts*; in that case
    :func:`select_highly_variable_genes` runs HVG selection on the cached
    counts layer before any of the in-place transforms.
    """

    target_sum: float = 1.0e4
    """Per-cell library-size target (UMIs per cell after normalization)."""

    n_top_genes: int = 2000
    """Number of highly variable genes to retain for downstream analysis."""

    hvg_flavor: str = "seurat"
    """HVG selection flavor passed to ``sc.pp.highly_variable_genes``.

    One of ``"seurat"`` (default), ``"cell_ranger"``, or ``"seurat_v3"``.
    """

    scale: bool = False
    """If True, run ``sc.pp.scale(adata, max_value=10)`` after HVG selection.

    Off by default because modern Scanpy tutorials run PCA directly on
    log-normalized data; enable to match the original Seurat protocol.
    """


def normalize_and_log(adata: ad.AnnData, params: NormalizationParams) -> ad.AnnData:
    """Library-size normalize counts and apply ``log1p`` in-place.

    Stashes the raw counts in ``adata.layers["counts"]`` (if not already
    present) so they can be referenced later — for example by marker-gene
    plotting helpers that prefer raw counts.
    """
    if "counts" not in adata.layers:
        adata.layers["counts"] = adata.X.copy()

    logger.info("Library-size normalization (target_sum=%g)", params.target_sum)
    sc.pp.normalize_total(adata, target_sum=params.target_sum)

    logger.info("log1p transformation")
    sc.pp.log1p(adata)

    return adata


def select_highly_variable_genes(adata: ad.AnnData, params: NormalizationParams) -> ad.AnnData:
    """Mark highly variable genes in ``adata.var`` (does not subset the matrix).

    We keep the full gene set in the AnnData object and rely on Scanpy's
    ``use_highly_variable`` argument in PCA to actually restrict computation.
    This makes it easier to look up any gene later without re-running the
    pipeline.

    For ``flavor="seurat_v3"`` we run on the cached raw-count layer, which is
    what that flavor expects.
    """
    logger.info(
        "Selecting top %d highly variable genes (flavor=%s)",
        params.n_top_genes, params.hvg_flavor,
    )
    kwargs: dict = {
        "n_top_genes": params.n_top_genes,
        "flavor": params.hvg_flavor,
        "subset": False,
    }
    if params.hvg_flavor == "seurat_v3":
        if "counts" not in adata.layers:
            raise RuntimeError(
                "hvg_flavor='seurat_v3' requires raw counts. "
                "Call normalize_and_log first so counts are cached in "
                "adata.layers['counts'], or use flavor='seurat'."
            )
        kwargs["layer"] = "counts"
    sc.pp.highly_variable_genes(adata, **kwargs)
    n_hvg = int(adata.var["highly_variable"].sum()) if "highly_variable" in adata.var else 0
    logger.info("Selected %d highly variable genes", n_hvg)
    return adata


def scale_genes(adata: ad.AnnData, *, max_value: float = 10.0) -> ad.AnnData:
    """Z-score each gene to zero mean and unit variance, capped at ``max_value``."""
    logger.info("Scaling genes (zero mean / unit variance, max_value=%g)", max_value)
    sc.pp.scale(adata, max_value=max_value)
    return adata


def preprocess(adata: ad.AnnData, params: NormalizationParams) -> ad.AnnData:
    """End-to-end normalization + log1p + HVG selection (and optional scale)."""
    normalize_and_log(adata, params)
    select_highly_variable_genes(adata, params)
    if params.scale:
        scale_genes(adata)
    return adata
