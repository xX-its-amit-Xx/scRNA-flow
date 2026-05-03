"""Input / output utilities for scRNA-Flow.

Loads count matrices into an :class:`anndata.AnnData` object from any of the
supported formats and writes the processed object back out as ``.h5ad``.

Supported input formats
-----------------------
- ``10x``     : 10x Genomics ``mtx`` directory (Cell Ranger output). Either the
                modern ``filtered_feature_bc_matrix/`` layout
                (``matrix.mtx.gz``, ``barcodes.tsv.gz``, ``features.tsv.gz``)
                or the legacy layout (``matrix.mtx``, ``barcodes.tsv``,
                ``genes.tsv``).
- ``10x_h5``  : 10x Genomics single-file HDF5 matrix (``filtered_feature_bc_matrix.h5``
                produced by Cell Ranger).
- ``h5ad``    : An AnnData ``.h5ad`` file.
- ``csv``     : A dense CSV count matrix. By default rows are cells and columns
                are genes (transpose with ``cells_as_columns=True``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Union

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

from .utils import PathLike, get_logger

logger = get_logger("io")

InputFormat = Literal["10x", "10x_h5", "h5ad", "csv"]
SUPPORTED_FORMATS: tuple[str, ...] = ("10x", "10x_h5", "h5ad", "csv")


def validate_input_format(fmt: str) -> InputFormat:
    """Return ``fmt`` if it names a supported format, else raise ``ValueError``."""
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported input format: {fmt!r}. "
            f"Expected one of: {', '.join(SUPPORTED_FORMATS)}."
        )
    return fmt  # type: ignore[return-value]


def infer_input_format(path: PathLike) -> InputFormat:
    """Best-effort guess of the input format from a path.

    Used when the user does not pass ``--input-format`` on the CLI.
    """
    p = Path(path)
    if p.is_dir():
        return "10x"
    suffix = p.suffix.lower()
    if suffix == ".h5ad":
        return "h5ad"
    if suffix == ".h5":
        # Cell Ranger HDF5 output. Note: an .h5ad file would have already
        # matched the previous branch.
        return "10x_h5"
    if suffix in (".csv", ".tsv", ".txt"):
        return "csv"
    raise ValueError(
        f"Could not infer input format from {p!s}. "
        f"Pass --input-format explicitly (one of {SUPPORTED_FORMATS})."
    )


def _read_10x(path: PathLike) -> ad.AnnData:
    """Load a 10x Genomics mtx directory using Scanpy's reader."""
    p = Path(path)
    if not p.is_dir():
        raise FileNotFoundError(f"10x input must be a directory, got: {p}")
    logger.info("Reading 10x mtx directory: %s", p)
    adata = sc.read_10x_mtx(str(p), var_names="gene_symbols", cache=False)
    adata.var_names_make_unique()
    return adata


def _read_10x_h5(path: PathLike) -> ad.AnnData:
    """Load a 10x Cell Ranger ``.h5`` file using Scanpy's reader."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"10x_h5 input not found: {p}")
    logger.info("Reading 10x .h5 file: %s", p)
    adata = sc.read_10x_h5(str(p))
    adata.var_names_make_unique()
    return adata


def _read_h5ad(path: PathLike) -> ad.AnnData:
    """Load an existing ``.h5ad`` file into AnnData."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"h5ad input not found: {p}")
    logger.info("Reading h5ad file: %s", p)
    adata = sc.read_h5ad(str(p))
    # Defensive: published .h5ad files occasionally have duplicated var_names
    # (e.g. when symbols collide after Ensembl ID -> symbol conversion).
    # Silently merging duplicate columns later in the pipeline is much harder
    # to debug than uniquifying them up front.
    if not adata.var_names.is_unique:
        n_before = adata.n_vars
        adata.var_names_make_unique()
        logger.warning(
            "Loaded h5ad had duplicate var_names; uniquified in-place "
            "(%d vars unchanged in count, but renamed).", n_before,
        )
    return adata


def _read_csv(path: PathLike, *, cells_as_columns: bool = False, sep: str | None = None) -> ad.AnnData:
    """Load a dense CSV count matrix into AnnData.

    By default the CSV is assumed to have one row per cell and one column per
    gene. Set ``cells_as_columns=True`` for the transposed convention used by
    many published expression matrices (rows = genes, columns = cells).
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"CSV input not found: {p}")

    if sep is None:
        sep = "\t" if p.suffix.lower() in (".tsv", ".txt") else ","

    logger.info("Reading CSV count matrix: %s (sep=%r, cells_as_columns=%s)",
                p, sep, cells_as_columns)
    df = pd.read_csv(p, sep=sep, index_col=0)
    if cells_as_columns:
        df = df.T  # cells become rows

    # Coerce to numeric: a stray non-numeric cell silently produces an
    # object-dtype matrix, which crashes much later inside Scanpy with an
    # unhelpful error. Doing it here surfaces the problem at load time.
    numeric = df.apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        n_bad = int(numeric.isna().sum().sum())
        logger.warning(
            "CSV contained %d non-numeric or NaN entries; coercing to 0. "
            "Verify the file's separator and header are correct.", n_bad,
        )
        numeric = numeric.fillna(0)
    matrix = numeric.to_numpy(dtype=np.float32)

    adata = ad.AnnData(
        X=matrix,
        obs=pd.DataFrame(index=df.index.astype(str)),
        var=pd.DataFrame(index=df.columns.astype(str)),
    )
    adata.var_names_make_unique()
    return adata


def load_data(
    path: PathLike,
    fmt: Union[InputFormat, str, None] = None,
    *,
    cells_as_columns: bool = False,
) -> ad.AnnData:
    """Load a count matrix from disk into an :class:`anndata.AnnData` object.

    Parameters
    ----------
    path
        File or directory to load.
    fmt
        One of ``"10x"``, ``"h5ad"``, ``"csv"``. If ``None``, inferred from
        ``path``.
    cells_as_columns
        Only relevant for ``"csv"`` inputs. When ``True``, the matrix is
        transposed so that rows correspond to cells and columns to genes.

    Returns
    -------
    anndata.AnnData
        The loaded count matrix with unique ``var_names``.
    """
    fmt = validate_input_format(fmt) if fmt is not None else infer_input_format(path)

    if fmt == "10x":
        adata = _read_10x(path)
    elif fmt == "10x_h5":
        adata = _read_10x_h5(path)
    elif fmt == "h5ad":
        adata = _read_h5ad(path)
    elif fmt == "csv":
        adata = _read_csv(path, cells_as_columns=cells_as_columns)
    else:  # pragma: no cover - defensive: validate_input_format already guards.
        raise ValueError(f"Unhandled format: {fmt}")

    logger.info("Loaded AnnData with %d cells x %d genes", adata.n_obs, adata.n_vars)
    return adata


def write_h5ad(adata: ad.AnnData, path: PathLike) -> Path:
    """Write an :class:`AnnData` object to ``.h5ad`` on disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Writing AnnData (%d cells x %d genes) -> %s",
                adata.n_obs, adata.n_vars, out)
    adata.write_h5ad(out)
    return out
