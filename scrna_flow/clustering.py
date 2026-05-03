"""Leiden clustering on the precomputed neighborhood graph."""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import anndata as ad
import scanpy as sc

from .utils import get_logger

logger = get_logger("clustering")


@dataclass
class ClusteringParams:
    """Parameters for Leiden clustering."""

    resolution: float = 0.5
    """Higher values yield more (smaller) clusters."""

    key_added: str = "leiden"
    """Name of the cluster column to add to ``adata.obs``."""

    random_state: int = 0

    flavor: str = "igraph"
    """Leiden backend. ``"igraph"`` is the recommended (and ~3-5x faster)
    flavor in Scanpy >=1.10; falls back to the older ``"leidenalg"`` backend
    on installations that don't expose the parameter."""


def run_leiden(adata: ad.AnnData, params: ClusteringParams) -> ad.AnnData:
    """Run Leiden clustering and store cluster labels in ``adata.obs[key_added]``.

    Requires a neighborhood graph to have been built first (see
    :mod:`scrna_flow.dimensionality`).
    """
    if "neighbors" not in adata.uns:
        raise RuntimeError(
            "No neighborhood graph found. Run scrna_flow.dimensionality.run_neighbors "
            "before clustering."
        )

    leiden_kwargs: dict = {
        "resolution": params.resolution,
        "key_added": params.key_added,
        "random_state": params.random_state,
    }
    # `flavor` (scanpy >=1.10) and `n_iterations` are passed only if the
    # installed Scanpy supports them, so the package keeps working against
    # older releases without raising a TypeError.
    sig = inspect.signature(sc.tl.leiden).parameters
    if "flavor" in sig:
        leiden_kwargs["flavor"] = params.flavor
        if params.flavor == "igraph":
            # 'igraph' flavor requires undirected graphs and converges with a
            # small fixed number of iterations; this matches the upstream
            # Scanpy migration guidance.
            leiden_kwargs["n_iterations"] = 2
            leiden_kwargs["directed"] = False

    logger.info(
        "Leiden clustering (resolution=%.3f, flavor=%s)",
        params.resolution, leiden_kwargs.get("flavor", "leidenalg"),
    )
    sc.tl.leiden(adata, **leiden_kwargs)
    n_clusters = adata.obs[params.key_added].nunique()
    logger.info("Found %d clusters at resolution=%.3f", n_clusters, params.resolution)
    return adata
