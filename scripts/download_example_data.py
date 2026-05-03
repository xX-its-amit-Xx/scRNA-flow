"""Fetch a small example dataset for scRNA-Flow.

Two options are provided:

1. ``--source scanpy`` (default): use Scanpy's built-in PBMC 3k loader and
   write the result as an ``.h5ad`` file. This requires only ``scanpy`` to be
   installed and downloads ~5 MB of data the first time it runs.
2. ``--source 10x``: download the original 10x Genomics PBMC 3k tarball and
   extract the ``filtered_gene_bc_matrices`` directory so the pipeline can be
   exercised in its native ``--input-format 10x`` mode.

Run from the project root::

    python scripts/download_example_data.py --outdir data/pbmc3k
"""

from __future__ import annotations

import argparse
import logging
import sys
import tarfile
import urllib.request
from pathlib import Path

LOGGER = logging.getLogger("scrna_flow.scripts.download_example_data")

PBMC3K_TARBALL_URL = (
    "https://cf.10xgenomics.com/samples/cell-exp/1.1.0/pbmc3k/"
    "pbmc3k_filtered_gene_bc_matrices.tar.gz"
)


def _download(url: str, dest: Path) -> Path:
    """Stream ``url`` to ``dest`` (skipping if already present)."""
    if dest.exists():
        LOGGER.info("Already downloaded: %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Downloading %s -> %s", url, dest)
    with urllib.request.urlopen(url) as resp, dest.open("wb") as fh:  # noqa: S310 (trusted url)
        chunk = resp.read(1 << 16)
        while chunk:
            fh.write(chunk)
            chunk = resp.read(1 << 16)
    return dest


def fetch_via_scanpy(outdir: Path) -> Path:
    """Use Scanpy's built-in PBMC 3k dataset and return the h5ad path."""
    import scanpy as sc  # local import: only required for this branch

    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / "pbmc3k.h5ad"
    if out_path.exists():
        LOGGER.info("Already exists: %s (skipping)", out_path)
        return out_path

    LOGGER.info("Loading PBMC 3k via scanpy.datasets.pbmc3k() ...")
    adata = sc.datasets.pbmc3k()
    LOGGER.info("Loaded AnnData with %d cells x %d genes", adata.n_obs, adata.n_vars)
    adata.write_h5ad(out_path)
    LOGGER.info("Wrote: %s", out_path)
    return out_path


def fetch_via_10x(outdir: Path) -> Path:
    """Download the 10x PBMC 3k tarball and extract the mtx directory."""
    outdir.mkdir(parents=True, exist_ok=True)
    tarball = outdir / "pbmc3k_filtered_gene_bc_matrices.tar.gz"
    _download(PBMC3K_TARBALL_URL, tarball)

    LOGGER.info("Extracting %s ...", tarball)
    with tarfile.open(tarball, "r:gz") as tar:
        tar.extractall(outdir)  # noqa: S202 (trusted tarball)

    # Cell Ranger 1.x layout
    candidate = outdir / "filtered_gene_bc_matrices" / "hg19"
    if candidate.is_dir():
        LOGGER.info("Extracted 10x mtx directory: %s", candidate)
        return candidate
    LOGGER.warning("Expected directory %s not found after extraction", candidate)
    return outdir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download the PBMC 3k example dataset.")
    parser.add_argument("--outdir", type=Path, default=Path("data/pbmc3k"),
                        help="Where to place the downloaded data. [default: data/pbmc3k]")
    parser.add_argument("--source", choices=("scanpy", "10x"), default="scanpy",
                        help="Use scanpy's built-in loader, or download the original 10x tarball.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    if args.source == "scanpy":
        path = fetch_via_scanpy(args.outdir)
    else:
        path = fetch_via_10x(args.outdir)

    print(f"\nExample data ready at: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
