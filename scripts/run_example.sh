#!/usr/bin/env bash
# End-to-end demo of scRNA-Flow against the PBMC 3k example dataset.
#
# Usage:
#   bash scripts/run_example.sh
#
# Steps:
#   1. Fetch the PBMC 3k dataset via Scanpy (writes data/pbmc3k/pbmc3k.h5ad).
#   2. Run the full pipeline against it with sensible defaults.
#   3. Drop a final report and processed AnnData into outputs/pbmc3k_report/.

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

DATA_DIR="${DATA_DIR:-data/pbmc3k}"
OUT_DIR="${OUT_DIR:-outputs/pbmc3k_report}"

echo "[1/2] Downloading example dataset (PBMC 3k via scanpy) -> $DATA_DIR"
python scripts/download_example_data.py --outdir "$DATA_DIR" --source scanpy

echo "[2/2] Running scRNA-Flow pipeline -> $OUT_DIR"
python -m scrna_flow.cli \
    --input "$DATA_DIR/pbmc3k.h5ad" \
    --input-format h5ad \
    --outdir "$OUT_DIR" \
    --min-genes 200 \
    --max-mito 10 \
    --resolution 0.5

echo
echo "Done. See $OUT_DIR/final_report.md"
