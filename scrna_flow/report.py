"""Render a Markdown summary report of the pipeline run."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Mapping

import pandas as pd

from .utils import PathLike, get_logger

logger = get_logger("report")


def _format_summary_table(metrics: Mapping[str, object]) -> str:
    """Render a flat ``Mapping`` as a two-column Markdown table.

    Nested mappings, lists, and dicts are skipped — they belong in their own
    sections, not inline in the headline table.
    """
    rows = ["| Metric | Value |", "| --- | --- |"]
    for k, v in metrics.items():
        if isinstance(v, (Mapping, list, tuple, set)):
            continue
        if v is None:
            v_fmt = "—"
        elif isinstance(v, bool):
            v_fmt = "yes" if v else "no"
        elif isinstance(v, float):
            v_fmt = f"{v:,.4f}"
        elif isinstance(v, int):
            v_fmt = f"{v:,}"
        else:
            v_fmt = str(v)
        rows.append(f"| {k} | {v_fmt} |")
    return "\n".join(rows)


def _format_marker_table(markers: pd.DataFrame, top_n: int = 5) -> str:
    if markers.empty:
        return "_No marker genes were detected._"
    head = (
        markers.sort_values(["cluster", "rank"])
        .groupby("cluster", as_index=False)
        .head(top_n)
    )
    lines = ["| Cluster | Rank | Gene | log2FC | adj. p-value |",
             "| --- | --- | --- | --- | --- |"]
    for row in head.itertuples(index=False):
        lines.append(
            f"| {row.cluster} | {row.rank} | {row.gene} | "
            f"{row.logfoldchange:.3f} | {row.pval_adj:.2e} |"
        )
    return "\n".join(lines)


def write_markdown_report(
    *,
    outdir: PathLike,
    summary: Mapping[str, object],
    qc_filter_report: Mapping[str, object],
    markers: pd.DataFrame,
    figure_paths: Mapping[str, Path],
    cli_args: Mapping[str, object] | None = None,
    filename: str = "final_report.md",
) -> Path:
    """Compose a human-readable Markdown report and write it to ``outdir``.

    The report links to every figure relative to the report's directory so it
    renders correctly when viewed on GitHub or rendered locally.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    report_path = outdir / filename

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def fig_link(key: str, alt: str) -> str:
        if key not in figure_paths:
            return ""
        rel = Path(figure_paths[key]).relative_to(outdir)
        return f"![{alt}]({rel.as_posix()})"

    sections: list[str] = []
    sections.append(f"# scRNA-Flow analysis report\n\n_Generated: {timestamp}_\n")

    if cli_args:
        cli_lines = "\n".join(f"- `{k}`: `{v}`" for k, v in cli_args.items())
        sections.append("## Run configuration\n\n" + cli_lines + "\n")

    sections.append("## Summary metrics\n\n" + _format_summary_table(summary) + "\n")

    qc_section = ["## Quality control", "", _format_summary_table(qc_filter_report), ""]
    if "qc_violin_prefilter" in figure_paths:
        qc_section.extend([
            "### QC distributions before filtering",
            "",
            "_Use this plot to choose `--min-genes`, `--max-genes`, and `--max-mito` thresholds._",
            "",
            fig_link("qc_violin_prefilter", "QC violin plots (pre-filter)"),
            "",
        ])
    if "qc_violin" in figure_paths:
        qc_section.extend([
            "### QC distributions after filtering",
            "",
            fig_link("qc_violin", "QC violin plots (post-filter)"),
            "",
        ])
    sections.append("\n".join(qc_section))

    embed = []
    if "pca" in figure_paths:
        embed.append("### PCA\n\n" + fig_link("pca", "PCA"))
    if "umap_clusters" in figure_paths:
        embed.append("### UMAP — clusters\n\n" + fig_link("umap_clusters", "UMAP coloured by cluster"))
    if "umap_mito" in figure_paths:
        embed.append("### UMAP — % mitochondrial\n\n"
                     + fig_link("umap_mito", "UMAP coloured by % mitochondrial counts"))
    if embed:
        sections.append("## Dimensionality reduction & clustering\n\n" + "\n\n".join(embed) + "\n")

    sections.append(
        "## Top marker genes per cluster\n\n"
        + _format_marker_table(markers)
        + "\n\n"
        + (fig_link("marker_dotplot", "Marker gene dotplot") if "marker_dotplot" in figure_paths else "")
        + "\n"
    )

    sections.append(
        "## Outputs\n\n"
        "- `processed_data.h5ad` — final AnnData with QC, embeddings and clusters\n"
        "- `qc_metrics.csv` — per-cell QC metrics\n"
        "- `marker_genes.csv` — top markers per cluster\n"
        "- `summary_metrics.json` — machine-readable summary\n"
        "- `figures/*.png` — pipeline plots\n"
    )

    report_path.write_text("\n".join(sections), encoding="utf-8")
    logger.info("Wrote Markdown report: %s", report_path)
    return report_path
