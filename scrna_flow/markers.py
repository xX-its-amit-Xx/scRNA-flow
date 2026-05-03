"""Per-cluster differential expression (marker gene detection)."""

from __future__ import annotations

from dataclasses import dataclass

import anndata as ad
import pandas as pd
import scanpy as sc

from .utils import get_logger

logger = get_logger("markers")


@dataclass
class MarkerParams:
    """Parameters controlling the rank-genes-by-cluster step."""

    groupby: str = "leiden"
    """``adata.obs`` column with the cluster labels."""

    method: str = "wilcoxon"
    """Statistical test passed to ``sc.tl.rank_genes_groups``."""

    n_top: int = 25
    """Number of top genes to export per cluster."""

    key_added: str = "rank_genes_groups"


def rank_marker_genes(adata: ad.AnnData, params: MarkerParams) -> ad.AnnData:
    """Run differential expression of every cluster vs. the rest."""
    if params.groupby not in adata.obs.columns:
        raise KeyError(
            f"Cluster column {params.groupby!r} not found in adata.obs. "
            f"Available columns: {list(adata.obs.columns)}"
        )
    logger.info("Ranking marker genes by %s (method=%s)", params.groupby, params.method)
    sc.tl.rank_genes_groups(
        adata,
        groupby=params.groupby,
        method=params.method,
        key_added=params.key_added,
        use_raw=False,
    )
    return adata


def top_markers_dataframe(adata: ad.AnnData, params: MarkerParams) -> pd.DataFrame:
    """Return a tidy DataFrame of top marker genes per cluster.

    Columns: ``cluster``, ``rank``, ``gene``, ``score``, ``pval``, ``pval_adj``,
    ``logfoldchange``.
    """
    key = params.key_added
    if key not in adata.uns:
        raise RuntimeError(
            f"{key!r} not found in adata.uns — call rank_marker_genes first."
        )

    result = adata.uns[key]
    groups: list[str] = list(result["names"].dtype.names)

    rows: list[dict] = []
    for cluster in groups:
        names = result["names"][cluster]
        scores = result["scores"][cluster]
        pvals = result["pvals"][cluster]
        pvals_adj = result["pvals_adj"][cluster]
        logfc = result["logfoldchanges"][cluster]
        n = min(params.n_top, len(names))
        for rank in range(n):
            rows.append({
                "cluster": cluster,
                "rank": rank + 1,
                "gene": str(names[rank]),
                "score": float(scores[rank]),
                "logfoldchange": float(logfc[rank]),
                "pval": float(pvals[rank]),
                "pval_adj": float(pvals_adj[rank]),
            })

    return pd.DataFrame(rows, columns=[
        "cluster", "rank", "gene", "score", "logfoldchange", "pval", "pval_adj",
    ])


def top_genes_per_cluster(adata: ad.AnnData, params: MarkerParams, *, n: int = 5) -> dict[str, list[str]]:
    """Return ``{cluster: [top n gene symbols]}`` for use in dotplots/heatmaps."""
    key = params.key_added
    result = adata.uns[key]
    groups = list(result["names"].dtype.names)
    return {
        cluster: [str(g) for g in result["names"][cluster][:n]]
        for cluster in groups
    }
