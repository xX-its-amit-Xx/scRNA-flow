"""CLI tests focused on argument parsing and validation.

Exercising the full pipeline end-to-end is left to the bash example
(``scripts/run_example.sh``) so that the unit-test suite stays fast and
doesn't require a real dataset.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scrna_flow import cli


def _base_args(tmp_path: Path) -> list[str]:
    """Minimal CLI invocation that should pass --no-op validation."""
    src = tmp_path / "fake.h5ad"
    src.touch()  # cli will fail later when trying to read, but parsing should succeed
    return [
        "--input", str(src),
        "--input-format", "h5ad",
        "--outdir", str(tmp_path / "out"),
    ]


def test_parser_accepts_minimum_required_args(tmp_path: Path):
    parser = cli.build_parser()
    ns = parser.parse_args(_base_args(tmp_path))
    assert ns.min_genes == 200  # default
    assert ns.resolution == 0.5
    assert ns.scale is False
    assert ns.hvg_flavor == "seurat"
    assert ns.leiden_flavor == "igraph"


def test_parser_recognizes_max_mito_alias(tmp_path: Path):
    parser = cli.build_parser()
    ns = parser.parse_args(_base_args(tmp_path) + ["--max-mito-pct", "12.5"])
    assert ns.max_mito == pytest.approx(12.5)


def test_parser_rejects_unknown_input_format(tmp_path: Path):
    parser = cli.build_parser()
    args = _base_args(tmp_path)
    args[args.index("--input-format") + 1] = "loom"
    with pytest.raises(SystemExit):
        parser.parse_args(args)


@pytest.mark.parametrize("flag,value", [
    ("--min-genes", "-1"),
    ("--max-mito", "120"),
    ("--max-mito", "-5"),
    ("--target-sum", "0"),
    ("--n-top-genes", "0"),
    ("--n-pcs", "0"),
    ("--resolution", "0"),
    ("--n-top-markers", "-3"),
])
def test_validate_args_rejects_out_of_range(tmp_path: Path, flag: str, value: str):
    parser = cli.build_parser()
    ns = parser.parse_args(_base_args(tmp_path) + [flag, value])
    with pytest.raises(ValueError):
        cli._validate_args(ns)


def test_validate_args_rejects_max_genes_less_than_min(tmp_path: Path):
    parser = cli.build_parser()
    ns = parser.parse_args(_base_args(tmp_path) + ["--min-genes", "300", "--max-genes", "100"])
    with pytest.raises(ValueError, match=r">= --min-genes"):
        cli._validate_args(ns)


def test_validate_args_accepts_reasonable_values(tmp_path: Path):
    parser = cli.build_parser()
    ns = parser.parse_args(_base_args(tmp_path) + [
        "--min-genes", "200",
        "--max-genes", "5000",
        "--max-mito", "10",
        "--min-cells", "3",
        "--scale",
    ])
    cli._validate_args(ns)  # must not raise
    assert ns.scale is True


def test_main_returns_nonzero_when_input_missing(tmp_path: Path):
    """A missing input file should exit cleanly with code 2, not blow up."""
    rc = cli.main([
        "--input", str(tmp_path / "does_not_exist.h5ad"),
        "--input-format", "h5ad",
        "--outdir", str(tmp_path / "out"),
    ])
    assert rc == 2
