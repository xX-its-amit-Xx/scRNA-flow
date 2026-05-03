"""Static plot generation for the QC and downstream-analysis stages.

All functions write a PNG to disk and return the resulting :class:`Path` so the
report writer can embed them. Plots use Scanpy's defaults but route every
figure through Matplotlib so callers get a regular image file even when run
headlessly (no IPython display).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import anndata as ad
import matplotlib

# Use a non-interactive backend so plotting works on servers / CI without a
# display. Must be set before pyplot is imported.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (import after backend selection)
import scanpy as sc  # noqa: E402

from .markers import MarkerParams, top_genes_per_cluster
from .utils import PathLike, get_logger

logger = get_logger("plots")

QC_VIOLIN_KEYS: tuple[str, ...] = (
    "n_genes_by_counts",
    "total_counts",
    "pct_counts_mt",
    "pct_counts_ribo",
)
DEFAULT_DPI = 150


def _save_current_figure(path: Path, dpi: int = DEFAULT_DPI) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.gcf().savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close("all")
    logger.info("Saved figure: %s", path)
    return path


def plot_qc_violin(adata: ad.AnnData, outdir: PathLike, *,
                   keys: Iterable[str] = QC_VIOLIN_KEYS,
                   filename: str = "qc_violin.png") -> Path:
    """Violin plots of per-cell QC metrics."""
    keys = [k for k in keys if k in adata.obs.columns]
    sc.pl.violin(adata, keys=keys, jitter=0.4, multi_panel=True, show=False)
    return _save_current_figure(Path(outdir) / filename)


def plot_pca(adata: ad.AnnData, outdir: PathLike, *,
             color: str | None = None,
             filename: str = "pca.png") -> Path:
    """Scatter of cells in the first two PCs, optionally colored by ``color``."""
    sc.pl.pca(adata, color=color, show=False)
    return _save_current_figure(Path(outdir) / filename)


def plot_umap(adata: ad.AnnData, outdir: PathLike, *,
              color: str = "leiden",
              filename: str | None = None) -> Path:
    """UMAP scatter colored by an arbitrary obs column (default: cluster)."""
    sc.pl.umap(adata, color=color, show=False, legend_loc="on data" if color == "leiden" else "right margin")
    name = filename or f"umap_{color}.png"
    return _save_current_figure(Path(outdir) / name)


def plot_marker_dotplot(adata: ad.AnnData, outdir: PathLike, *,
                        params: MarkerParams,
                        n_top: int = 5,
                        filename: str = "marker_dotplot.png") -> Path | None:
    """Dotplot of the top ``n_top`` marker genes per cluster."""
    markers = top_genes_per_cluster(adata, params, n=n_top)
    if not markers:
        logger.warning("No markers available for dotplot — skipping.")
        return None
    sc.pl.dotplot(adata, var_names=markers, groupby=params.groupby, show=False)
    return _save_current_figure(Path(outdir) / filename)


def generate_standard_plots(
    adata: ad.AnnData,
    outdir: PathLike,
    *,
    marker_params: MarkerParams,
    dotplot_top_n: int = 5,
    qc_violin_filename: str = "qc_violin.png",
) -> dict[str, Path]:
    """Generate the canonical set of *post-clustering* figures.

    Note: the QC violin written here reflects the **filtered** cell population,
    which is useful as a sanity check on the survivors. The pre-filter QC
    violin used to choose thresholds is generated separately by the CLI via
    :func:`plot_qc_violin` before filtering.

    Returns a mapping of figure name -> file path.
    """
    figdir = Path(outdir) / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}
    paths["qc_violin"] = plot_qc_violin(adata, figdir, filename=qc_violin_filename)
    paths["pca"] = plot_pca(adata, figdir, color=marker_params.groupby
                            if marker_params.groupby in adata.obs.columns else None)
    paths["umap_clusters"] = plot_umap(adata, figdir, color=marker_params.groupby,
                                        filename="umap_clusters.png")
    if "pct_counts_mt" in adata.obs.columns:
        paths["umap_mito"] = plot_umap(adata, figdir, color="pct_counts_mt",
                                        filename="umap_pct_mt.png")
    dotplot = plot_marker_dotplot(adata, figdir, params=marker_params, n_top=dotplot_top_n)
    if dotplot is not None:
        paths["marker_dotplot"] = dotplot
    return paths
