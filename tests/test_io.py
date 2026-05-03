"""Unit tests for the IO module: format validation, inference, CSV/H5AD loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scrna_flow import io


@pytest.mark.parametrize("fmt", ["10x", "10x_h5", "h5ad", "csv"])
def test_validate_input_format_accepts_supported(fmt):
    assert io.validate_input_format(fmt) == fmt


@pytest.mark.parametrize("bad", ["10X", "loom", "", "fastq", "h5", "anndata"])
def test_validate_input_format_rejects_unsupported(bad):
    with pytest.raises(ValueError):
        io.validate_input_format(bad)


def test_validate_input_format_rejects_none():
    with pytest.raises((TypeError, ValueError)):
        io.validate_input_format(None)  # type: ignore[arg-type]


def test_infer_input_format_from_h5ad(tmp_path: Path):
    target = tmp_path / "sample.h5ad"
    target.touch()
    assert io.infer_input_format(target) == "h5ad"


def test_infer_input_format_from_csv(tmp_path: Path):
    target = tmp_path / "matrix.csv"
    target.touch()
    assert io.infer_input_format(target) == "csv"


def test_infer_input_format_from_directory(tmp_path: Path):
    assert io.infer_input_format(tmp_path) == "10x"


def test_infer_input_format_from_10x_h5(tmp_path: Path):
    """A bare ``.h5`` file should be inferred as 10x_h5, not h5ad."""
    target = tmp_path / "filtered_feature_bc_matrix.h5"
    target.touch()
    assert io.infer_input_format(target) == "10x_h5"


def test_infer_input_format_unknown_suffix(tmp_path: Path):
    bad = tmp_path / "matrix.xlsx"
    bad.touch()
    with pytest.raises(ValueError):
        io.infer_input_format(bad)


def test_load_csv_cells_as_rows(tmp_path: Path):
    df = pd.DataFrame(
        np.arange(12).reshape(3, 4),
        index=["cell_a", "cell_b", "cell_c"],
        columns=["GENE1", "GENE2", "GENE3", "GENE4"],
    )
    path = tmp_path / "matrix.csv"
    df.to_csv(path)
    adata = io.load_data(path, fmt="csv")
    assert adata.n_obs == 3
    assert adata.n_vars == 4
    assert list(adata.obs_names) == ["cell_a", "cell_b", "cell_c"]
    assert list(adata.var_names) == ["GENE1", "GENE2", "GENE3", "GENE4"]


def test_load_csv_cells_as_columns(tmp_path: Path):
    # Genes-as-rows layout (the published-paper convention).
    df = pd.DataFrame(
        np.arange(12).reshape(4, 3),
        index=["GENE1", "GENE2", "GENE3", "GENE4"],
        columns=["cell_a", "cell_b", "cell_c"],
    )
    path = tmp_path / "matrix.csv"
    df.to_csv(path)
    adata = io.load_data(path, fmt="csv", cells_as_columns=True)
    assert adata.n_obs == 3
    assert adata.n_vars == 4
    assert list(adata.obs_names) == ["cell_a", "cell_b", "cell_c"]


def test_load_h5ad_roundtrip(tmp_path: Path, synthetic_adata):
    path = tmp_path / "sample.h5ad"
    io.write_h5ad(synthetic_adata, path)
    assert path.exists()

    reloaded = io.load_data(path, fmt="h5ad")
    assert reloaded.n_obs == synthetic_adata.n_obs
    assert reloaded.n_vars == synthetic_adata.n_vars
    np.testing.assert_array_equal(reloaded.X, synthetic_adata.X)


def test_load_data_raises_on_missing_file(tmp_path: Path):
    missing = tmp_path / "does_not_exist.h5ad"
    with pytest.raises(FileNotFoundError):
        io.load_data(missing, fmt="h5ad")


def test_load_data_raises_when_10x_path_is_file(tmp_path: Path):
    f = tmp_path / "matrix.mtx"
    f.touch()
    with pytest.raises(FileNotFoundError):
        io.load_data(f, fmt="10x")


def test_load_data_raises_when_10x_h5_path_is_directory(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        io.load_data(tmp_path, fmt="10x_h5")


def test_load_csv_coerces_non_numeric_values(tmp_path: Path):
    """Stray non-numeric entries are coerced to 0 (with a warning) rather
    than producing an object-dtype matrix that crashes downstream."""
    df = pd.DataFrame(
        [["1", "2", "3"], ["4", "??", "6"], ["7", "8", "9"]],
        index=["c1", "c2", "c3"],
        columns=["GA", "GB", "GC"],
    )
    path = tmp_path / "matrix.csv"
    df.to_csv(path)

    adata = io.load_data(path, fmt="csv")
    assert adata.n_obs == 3
    assert adata.n_vars == 3
    # The "??" entry is coerced to 0 and the matrix is numeric.
    assert np.issubdtype(adata.X.dtype, np.number)
    assert adata.X[1, 1] == 0


def test_h5ad_loader_uniquifies_duplicate_var_names(tmp_path: Path, synthetic_factory):
    """A previously-saved h5ad with duplicate var_names should be uniquified
    on load rather than silently merged downstream."""
    adata = synthetic_factory(n_cells=8, n_genes=5)
    # Force a duplicate by aliasing two var_names to the same string.
    new_names = list(adata.var_names)
    new_names[1] = new_names[0]
    adata.var_names = pd.Index(new_names)
    path = tmp_path / "dup.h5ad"
    adata.write_h5ad(path)

    reloaded = io.load_data(path, fmt="h5ad")
    assert reloaded.var_names.is_unique
    assert reloaded.n_vars == adata.n_vars
