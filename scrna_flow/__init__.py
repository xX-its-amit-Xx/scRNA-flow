"""scRNA-Flow: a modular single-cell RNA-seq analysis pipeline built on Scanpy.

The package is organized into focused modules so each step of the pipeline can
be used independently or composed into the end-to-end workflow exposed by
:mod:`scrna_flow.cli`.

Modules
-------
- :mod:`scrna_flow.io`            Read/write AnnData from common formats.
- :mod:`scrna_flow.qc`            Cell- and gene-level quality-control metrics.
- :mod:`scrna_flow.preprocessing` Normalization, log-transform, HVG selection.
- :mod:`scrna_flow.dimensionality` PCA / neighborhood graph / UMAP.
- :mod:`scrna_flow.clustering`    Leiden clustering.
- :mod:`scrna_flow.markers`       Per-cluster differential expression.
- :mod:`scrna_flow.plots`         Standard QC and result plots.
- :mod:`scrna_flow.report`        Markdown summary report writer.
- :mod:`scrna_flow.utils`         Logging, IO helpers, JSON-safe serialization.
- :mod:`scrna_flow.cli`           End-to-end command line interface.
"""

__version__ = "0.1.0"
__all__ = ["__version__"]
