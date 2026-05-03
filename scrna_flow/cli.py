"""Command-line interface for the scRNA-Flow pipeline.

Run as either::

    scrna-flow --input data/pbmc3k --input-format 10x --outdir outputs/pbmc3k
    python -m scrna_flow.cli --input data/pbmc3k --input-format 10x --outdir outputs/pbmc3k

The CLI orchestrates the modules in :mod:`scrna_flow` end-to-end:

    load -> QC metrics -> pre-filter QC plot -> QC filter -> normalize/log
    -> HVG (-> optional scale) -> PCA -> neighbors -> UMAP -> Leiden ->
    markers -> standard plots -> processed h5ad + summary JSON -> Markdown
    report.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Sequence

from . import __version__, clustering, dimensionality, io, markers, plots, preprocessing, qc, report
from .utils import configure_logging, ensure_outdir, get_logger, write_json

HVG_FLAVOR_CHOICES = ("seurat", "cell_ranger", "seurat_v3")
LEIDEN_FLAVOR_CHOICES = ("igraph", "leidenalg")


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse parser for the CLI."""
    parser = argparse.ArgumentParser(
        prog="scrna-flow",
        description="A Scanpy-based single-cell RNA-seq analysis pipeline.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    # IO
    parser.add_argument("--input", required=True, type=Path,
                        help="Path to input count matrix (file or 10x mtx directory).")
    parser.add_argument("--input-format", choices=io.SUPPORTED_FORMATS, default=None,
                        help=f"Input format. One of {io.SUPPORTED_FORMATS}. "
                             "Inferred from --input when omitted.")
    parser.add_argument("--outdir", required=True, type=Path,
                        help="Directory to write outputs into. Created if needed.")
    parser.add_argument("--cells-as-columns", action="store_true",
                        help="Treat CSV columns as cells (default: rows are cells).")

    # QC filtering
    parser.add_argument("--min-genes", type=int, default=200,
                        help="Drop cells with fewer detected genes than this. [default: 200]")
    parser.add_argument("--max-genes", type=int, default=None,
                        help="Drop cells with more detected genes than this (likely doublets).")
    parser.add_argument("--max-mito", "--max-mito-pct", dest="max_mito", type=float, default=None,
                        help="Drop cells with mitochondrial fraction above this percent (0-100).")
    parser.add_argument("--min-cells", type=int, default=3,
                        help="Drop genes detected in fewer cells than this. [default: 3]")

    # Normalization / HVG / scale
    parser.add_argument("--target-sum", type=float, default=1.0e4,
                        help="Per-cell library-size target. [default: 1e4]")
    parser.add_argument("--n-top-genes", type=int, default=2000,
                        help="Number of highly variable genes to retain. [default: 2000]")
    parser.add_argument("--hvg-flavor", choices=HVG_FLAVOR_CHOICES, default="seurat",
                        help="HVG selection flavor passed to sc.pp.highly_variable_genes. "
                             "[default: seurat]")
    parser.add_argument("--scale", action="store_true",
                        help="Z-score genes (sc.pp.scale, max_value=10) before PCA. "
                             "Off by default.")

    # Dim reduction
    parser.add_argument("--n-pcs", type=int, default=50,
                        help="Number of principal components. [default: 50]")
    parser.add_argument("--n-neighbors", type=int, default=15,
                        help="Neighborhood size for kNN graph. [default: 15]")

    # Clustering
    parser.add_argument("--resolution", type=float, default=0.5,
                        help="Leiden clustering resolution. [default: 0.5]")
    parser.add_argument("--leiden-flavor", choices=LEIDEN_FLAVOR_CHOICES, default="igraph",
                        help="Leiden backend (scanpy >=1.10). [default: igraph]")

    # Markers
    parser.add_argument("--n-top-markers", type=int, default=25,
                        help="Number of marker genes to export per cluster. [default: 25]")
    parser.add_argument("--marker-method", default="wilcoxon",
                        choices=("wilcoxon", "t-test", "logreg", "t-test_overestim_var"),
                        help="Statistical test for ranking marker genes. [default: wilcoxon]")
    parser.add_argument("--dotplot-top-n", type=int, default=5,
                        help="Number of top markers per cluster shown in the dotplot. [default: 5]")

    # General
    parser.add_argument("--random-state", type=int, default=0,
                        help="Random seed for reproducibility. [default: 0]")
    parser.add_argument("--log-level", default="INFO",
                        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
                        help="Logging verbosity. [default: INFO]")

    return parser


def _validate_args(args: argparse.Namespace) -> None:
    """Reject obviously-broken parameter combinations before doing any work.

    Surfaces bad inputs immediately rather than letting them blow up several
    minutes deep into PCA or HVG selection.
    """
    def _require(condition: bool, message: str) -> None:
        if not condition:
            raise ValueError(message)

    _require(args.min_genes is None or args.min_genes >= 0,
             "--min-genes must be >= 0")
    _require(args.max_genes is None or args.max_genes >= 0,
             "--max-genes must be >= 0")
    _require(args.min_cells is None or args.min_cells >= 0,
             "--min-cells must be >= 0")
    if args.min_genes is not None and args.max_genes is not None:
        _require(args.max_genes >= args.min_genes,
                 "--max-genes must be >= --min-genes")
    _require(args.max_mito is None or 0.0 <= args.max_mito <= 100.0,
             "--max-mito must be a percentage in [0, 100]")
    _require(args.target_sum > 0,
             "--target-sum must be > 0")
    _require(args.n_top_genes > 0,
             "--n-top-genes must be > 0")
    _require(args.n_pcs > 0,
             "--n-pcs must be > 0")
    _require(args.n_neighbors > 0,
             "--n-neighbors must be > 0")
    _require(args.resolution > 0,
             "--resolution must be > 0")
    _require(args.n_top_markers > 0,
             "--n-top-markers must be > 0")
    _require(args.dotplot_top_n > 0,
             "--dotplot-top-n must be > 0")


def run_pipeline(args: argparse.Namespace) -> Path:
    """Execute the full pipeline given the parsed CLI arguments.

    Returns the path to the final Markdown report.
    """
    _validate_args(args)

    outdir = ensure_outdir(args.outdir)
    figdir = outdir / "figures"
    log_level = getattr(logging, args.log_level.upper(), logging.INFO)
    configure_logging(level=log_level, log_file=outdir / "pipeline.log")
    logger = get_logger("cli")
    logger.info("scRNA-Flow %s starting", __version__)
    logger.info("Output directory: %s", outdir.resolve())

    # 1. Load
    adata = io.load_data(
        args.input,
        fmt=args.input_format,
        cells_as_columns=args.cells_as_columns,
    )

    # 2. QC metrics on the unfiltered matrix
    qc.compute_qc_metrics(adata)

    # Persist pre-filter QC metrics so users can inspect what was thrown away.
    qc_metrics_path = outdir / "qc_metrics.csv"
    qc.qc_metrics_dataframe(adata).to_csv(qc_metrics_path)
    logger.info("Wrote per-cell QC metrics: %s", qc_metrics_path)

    # 2a. Pre-filter QC violin: this is the figure users actually need to
    #     choose thresholds. Generated *before* filtering, on every cell that
    #     came out of the loader.
    prefilter_qc_violin = plots.plot_qc_violin(
        adata, figdir, filename="qc_violin_prefilter.png",
    )

    # 3. QC filtering
    filter_params = qc.QCFilterParams(
        min_genes=args.min_genes,
        max_genes=args.max_genes,
        max_mito_pct=args.max_mito,
        min_cells=args.min_cells,
    )
    adata, qc_report = qc.apply_qc_filters(adata, filter_params)

    if adata.n_obs == 0:
        raise RuntimeError(
            "All cells were removed by QC filtering. Loosen --min-genes / "
            "--max-genes / --max-mito or inspect qc_metrics.csv to choose "
            "more appropriate thresholds."
        )
    if adata.n_vars == 0:
        raise RuntimeError(
            "All genes were removed by QC filtering. Lower --min-cells."
        )

    # 4. Normalize / log / HVG (and optional scale)
    norm_params = preprocessing.NormalizationParams(
        target_sum=args.target_sum,
        n_top_genes=args.n_top_genes,
        hvg_flavor=args.hvg_flavor,
        scale=args.scale,
    )
    preprocessing.preprocess(adata, norm_params)

    # 5. PCA / neighbors / UMAP
    n_pcs = min(args.n_pcs, max(1, min(adata.n_obs, adata.n_vars) - 1))
    if n_pcs != args.n_pcs:
        logger.warning(
            "Reducing --n-pcs from %d to %d to fit the data shape "
            "(%d cells x %d genes after filtering).",
            args.n_pcs, n_pcs, adata.n_obs, adata.n_vars,
        )
    dim_params = dimensionality.DimReductionParams(
        n_pcs=n_pcs,
        n_neighbors=args.n_neighbors,
        random_state=args.random_state,
    )
    dimensionality.reduce_dimensions(adata, dim_params)

    # 6. Clustering
    cluster_params = clustering.ClusteringParams(
        resolution=args.resolution,
        random_state=args.random_state,
        flavor=args.leiden_flavor,
    )
    clustering.run_leiden(adata, cluster_params)

    # 7. Markers
    marker_params = markers.MarkerParams(
        groupby=cluster_params.key_added,
        method=args.marker_method,
        n_top=args.n_top_markers,
    )
    markers.rank_marker_genes(adata, marker_params)
    markers_df = markers.top_markers_dataframe(adata, marker_params)
    markers_path = outdir / "marker_genes.csv"
    markers_df.to_csv(markers_path, index=False)
    logger.info("Wrote marker genes: %s", markers_path)

    # 8. Plots (post-clustering)
    figure_paths = plots.generate_standard_plots(
        adata, outdir,
        marker_params=marker_params,
        dotplot_top_n=args.dotplot_top_n,
        qc_violin_filename="qc_violin_postfilter.png",
    )
    figure_paths["qc_violin_prefilter"] = prefilter_qc_violin

    # 9. Persist processed AnnData and summary metrics
    h5ad_path = outdir / "processed_data.h5ad"
    io.write_h5ad(adata, h5ad_path)

    n_hvg = (
        int(adata.var["highly_variable"].sum())
        if "highly_variable" in adata.var.columns else 0
    )
    summary = {
        "scrna_flow_version": __version__,
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_clusters": int(adata.obs[cluster_params.key_added].nunique()),
        "n_highly_variable": n_hvg,
        "median_genes_per_cell": (
            float(adata.obs["n_genes_by_counts"].median())
            if "n_genes_by_counts" in adata.obs.columns else None
        ),
        "median_total_counts": (
            float(adata.obs["total_counts"].median())
            if "total_counts" in adata.obs.columns else None
        ),
        "median_pct_mito": (
            float(adata.obs["pct_counts_mt"].median())
            if "pct_counts_mt" in adata.obs.columns else None
        ),
        "median_pct_ribo": (
            float(adata.obs["pct_counts_ribo"].median())
            if "pct_counts_ribo" in adata.obs.columns else None
        ),
        "qc_filter": qc_report.as_dict(),
        "params": {
            "min_genes": args.min_genes,
            "max_genes": args.max_genes,
            "max_mito_pct": args.max_mito,
            "min_cells": args.min_cells,
            "target_sum": args.target_sum,
            "n_top_genes": args.n_top_genes,
            "hvg_flavor": args.hvg_flavor,
            "scale": bool(args.scale),
            "n_pcs": dim_params.n_pcs,
            "n_neighbors": args.n_neighbors,
            "resolution": args.resolution,
            "leiden_flavor": args.leiden_flavor,
            "marker_method": args.marker_method,
            "random_state": args.random_state,
        },
    }
    summary_path = outdir / "summary_metrics.json"
    write_json(summary, summary_path)
    logger.info("Wrote summary metrics: %s", summary_path)

    # 10. Report
    report_path = report.write_markdown_report(
        outdir=outdir,
        summary=summary,
        qc_filter_report=qc_report.as_dict(),
        markers=markers_df,
        figure_paths=figure_paths,
        cli_args=vars(args),
    )

    logger.info("Pipeline complete. Report: %s", report_path)
    return report_path


def main(argv: Sequence[str] | None = None) -> int:
    """Console-script entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_pipeline(args)
    except (FileNotFoundError, ValueError, KeyError, RuntimeError) as exc:
        # User-facing errors: log a clean message and return non-zero rather
        # than dumping a traceback at the end-user.
        logging.getLogger("scrna_flow.cli").error("%s: %s", type(exc).__name__, exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
