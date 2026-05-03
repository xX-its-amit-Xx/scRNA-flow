"""Quality-control metrics and filtering for scRNA-seq.

Two responsibilities:

1. Identify mitochondrial / ribosomal genes by symbol prefix and compute
   per-cell QC metrics (total counts, gene counts, % mito, % ribo).
2. Apply user-configurable filters on the resulting metrics, while reporting
   how many cells/genes were removed at each step.

The underlying numerics (``sc.pp.calculate_qc_metrics``,
``sc.pp.filter_cells``, ``sc.pp.filter_genes``) come from Scanpy; this module
just provides a stable, documented entry point and clearer logging.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

from .utils import get_logger

logger = get_logger("qc")

# Default symbol prefixes. Mouse uses lowercase ("mt-", "Rps", "Rpl"); we match
# both human and mouse out of the box. Extend via the ``mito_prefixes`` /
# ``ribo_prefixes`` arguments if working with another organism.
DEFAULT_MITO_PREFIXES: tuple[str, ...] = ("MT-", "mt-")
DEFAULT_RIBO_PREFIXES: tuple[str, ...] = ("RPS", "RPL", "Rps", "Rpl")

# Heuristic regex for "looks like an Ensembl gene id" — matches ENSG (human),
# ENSMUSG (mouse), and the wider ENS{species}G family. Used only to give the
# user a useful warning when prefix-based mito detection silently flags zero
# genes because var_names are Ensembl IDs rather than HGNC/MGI symbols.
_ENSEMBL_PATTERN = re.compile(r"^ENS[A-Z]*G\d{6,}", re.IGNORECASE)


@dataclass
class QCFilterParams:
    """Configurable thresholds for cell- and gene-level QC filtering."""

    min_genes: int = 200
    """Drop cells with fewer than this many detected genes."""

    max_genes: int | None = None
    """Drop cells with more than this many detected genes (likely doublets)."""

    max_mito_pct: float | None = None
    """Drop cells with mitochondrial fraction above this percent (0-100)."""

    min_cells: int = 3
    """Drop genes detected in fewer than this many cells."""


@dataclass
class QCFilterReport:
    """Bookkeeping returned by :func:`apply_qc_filters` for the report."""

    n_cells_before: int
    n_genes_before: int
    n_cells_after: int
    n_genes_after: int
    cells_removed: dict[str, int] = field(default_factory=dict)
    genes_removed: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "n_cells_before": self.n_cells_before,
            "n_genes_before": self.n_genes_before,
            "n_cells_after": self.n_cells_after,
            "n_genes_after": self.n_genes_after,
            "cells_removed": dict(self.cells_removed),
            "genes_removed": dict(self.genes_removed),
        }


def _flag_genes_by_prefix(var_names: Iterable[str], prefixes: Iterable[str]) -> np.ndarray:
    """Return a boolean mask of genes whose symbol starts with any prefix."""
    prefix_tuple = tuple(prefixes)
    return np.array([str(name).startswith(prefix_tuple) for name in var_names], dtype=bool)


def _looks_like_ensembl_ids(var_names: Iterable[str], threshold: float = 0.5) -> bool:
    """Return True if at least ``threshold`` of ``var_names`` look like Ensembl IDs.

    This is purely a heuristic for diagnosing the very common scRNA-seq
    pitfall where a user runs the pipeline on data whose ``var_names`` are
    Ensembl gene IDs (``ENSG…``) rather than gene symbols. In that situation
    prefix-based mitochondrial / ribosomal flagging silently flags zero genes
    and ``--max-mito`` becomes a no-op.
    """
    names = [str(n) for n in var_names]
    if not names:
        return False
    matches = sum(1 for n in names if _ENSEMBL_PATTERN.match(n))
    return matches / len(names) >= threshold


def annotate_mito_genes(
    adata: ad.AnnData,
    *,
    prefixes: Iterable[str] = DEFAULT_MITO_PREFIXES,
    column: str = "mt",
    custom_genes: Iterable[str] | None = None,
) -> ad.AnnData:
    """Flag mitochondrial genes in ``adata.var[column]``.

    Detection strategy:

    - If ``custom_genes`` is provided, it is used directly as a literal set of
      gene names to flag (case-sensitive); ``prefixes`` is ignored. Use this
      escape hatch when ``var_names`` are Ensembl IDs or any other identifier
      where prefix matching is not meaningful.
    - Otherwise genes whose names start with any of ``prefixes`` are flagged.

    Always operates in-place and returns ``adata`` for chaining. If zero
    mitochondrial genes are flagged, a warning is logged — and a *strong*
    warning is logged if the ``var_names`` look like Ensembl IDs (because the
    user almost certainly wants to convert them or pass ``custom_genes``).
    """
    if custom_genes is not None:
        wanted = set(str(g) for g in custom_genes)
        mask = np.array([str(n) in wanted for n in adata.var_names], dtype=bool)
        source = f"custom_genes (n={len(wanted)})"
    else:
        mask = _flag_genes_by_prefix(adata.var_names, prefixes)
        source = f"prefixes={tuple(prefixes)}"

    adata.var[column] = mask
    n = int(mask.sum())
    logger.info("Annotated %d mitochondrial genes (%s)", n, source)

    if n == 0:
        if _looks_like_ensembl_ids(adata.var_names):
            logger.warning(
                "No mitochondrial genes detected and var_names look like Ensembl IDs. "
                "Prefix-based mitochondrial QC will be 0%% for every cell, so "
                "--max-mito will not filter anything. Reload your data with gene "
                "symbols (e.g. sc.read_10x_mtx(..., var_names='gene_symbols')) or "
                "pass an explicit Ensembl-ID list via the custom_genes argument."
            )
        else:
            logger.warning(
                "No mitochondrial genes flagged with %s. "
                "%% mitochondrial QC will be 0 for every cell.", source,
            )
    return adata


def annotate_ribo_genes(
    adata: ad.AnnData,
    *,
    prefixes: Iterable[str] = DEFAULT_RIBO_PREFIXES,
    column: str = "ribo",
    custom_genes: Iterable[str] | None = None,
) -> ad.AnnData:
    """Flag ribosomal genes in ``adata.var[column]``.

    See :func:`annotate_mito_genes` for the ``custom_genes`` escape hatch.
    """
    if custom_genes is not None:
        wanted = set(str(g) for g in custom_genes)
        mask = np.array([str(n) in wanted for n in adata.var_names], dtype=bool)
    else:
        mask = _flag_genes_by_prefix(adata.var_names, prefixes)

    adata.var[column] = mask
    logger.info("Annotated %d ribosomal genes (prefixes=%s)", int(mask.sum()), tuple(prefixes))
    return adata


def compute_qc_metrics(
    adata: ad.AnnData,
    *,
    mito_prefixes: Iterable[str] = DEFAULT_MITO_PREFIXES,
    ribo_prefixes: Iterable[str] = DEFAULT_RIBO_PREFIXES,
) -> ad.AnnData:
    """Compute per-cell QC metrics in-place and return ``adata``.

    Adds the following columns to ``adata.obs``:

    - ``n_genes_by_counts`` : number of detected genes per cell
    - ``total_counts``      : total UMI counts per cell
    - ``pct_counts_mt``     : percent mitochondrial counts (always present;
                              0 when no mitochondrial genes are detected)
    - ``pct_counts_ribo``   : percent ribosomal counts (always present;
                              0 when no ribosomal genes are detected)

    These columns are deliberately given Scanpy-conventional names so existing
    plotting helpers and tutorials work without any renaming.
    """
    annotate_mito_genes(adata, prefixes=mito_prefixes)
    annotate_ribo_genes(adata, prefixes=ribo_prefixes)

    qc_vars = [name for name in ("mt", "ribo") if name in adata.var.columns]
    sc.pp.calculate_qc_metrics(
        adata,
        qc_vars=qc_vars,
        percent_top=None,
        log1p=False,
        inplace=True,
    )

    # Guarantee expected columns exist even if no MT/ribo genes were found.
    if "pct_counts_mt" not in adata.obs.columns:
        adata.obs["pct_counts_mt"] = 0.0
    if "pct_counts_ribo" not in adata.obs.columns:
        adata.obs["pct_counts_ribo"] = 0.0

    return adata


def qc_metrics_dataframe(adata: ad.AnnData) -> pd.DataFrame:
    """Return a tidy DataFrame of cell-level QC metrics for export to CSV."""
    cols = [c for c in (
        "n_genes_by_counts", "total_counts", "pct_counts_mt", "pct_counts_ribo",
    ) if c in adata.obs.columns]
    df = adata.obs[cols].copy()
    df.index.name = "cell"
    return df


def apply_qc_filters(adata: ad.AnnData, params: QCFilterParams) -> tuple[ad.AnnData, QCFilterReport]:
    """Apply cell- and gene-level QC filters described by ``params``.

    Returns the filtered AnnData (a new object — original is left untouched)
    plus a :class:`QCFilterReport` capturing how many cells/genes each
    individual threshold removed.
    """
    if "n_genes_by_counts" not in adata.obs.columns:
        # User forgot to call compute_qc_metrics; do it for them so the filter
        # step is forgiving, but flag it in the log so it's auditable.
        logger.info("QC metrics not present — computing them before filtering.")
        compute_qc_metrics(adata)

    n_cells_before = adata.n_obs
    n_genes_before = adata.n_vars
    cells_removed: dict[str, int] = {}
    genes_removed: dict[str, int] = {}

    work = adata.copy()

    if params.min_genes is not None and params.min_genes > 0:
        before = work.n_obs
        sc.pp.filter_cells(work, min_genes=params.min_genes)
        cells_removed[f"min_genes<{params.min_genes}"] = before - work.n_obs

    if params.max_genes is not None:
        before = work.n_obs
        keep = work.obs["n_genes_by_counts"].to_numpy() <= params.max_genes
        work = work[keep].copy()
        cells_removed[f"max_genes>{params.max_genes}"] = before - work.n_obs

    if params.max_mito_pct is not None:
        before = work.n_obs
        keep = work.obs["pct_counts_mt"].to_numpy() <= params.max_mito_pct
        work = work[keep].copy()
        cells_removed[f"max_mito_pct>{params.max_mito_pct}"] = before - work.n_obs

    if params.min_cells is not None and params.min_cells > 0:
        before = work.n_vars
        sc.pp.filter_genes(work, min_cells=params.min_cells)
        genes_removed[f"min_cells<{params.min_cells}"] = before - work.n_vars

    report = QCFilterReport(
        n_cells_before=n_cells_before,
        n_genes_before=n_genes_before,
        n_cells_after=work.n_obs,
        n_genes_after=work.n_vars,
        cells_removed=cells_removed,
        genes_removed=genes_removed,
    )
    logger.info(
        "QC filter: %d -> %d cells, %d -> %d genes",
        n_cells_before, work.n_obs, n_genes_before, work.n_vars,
    )
    return work, report
