# scRNA-Flow

A modular, reproducible single-cell RNA-seq (scRNA-seq) analysis pipeline built
on top of [Scanpy](https://scanpy.readthedocs.io/). It takes raw or
pre-processed count matrices, performs quality control, normalization,
dimensionality reduction, clustering, and marker-gene detection, and emits a
clean Markdown report with figures suitable for sharing or pasting into a
portfolio.

> **Why does this project exist?** Most introductory scRNA-seq tutorials live
> inside a single Jupyter notebook with hundreds of cells, which is great for
> learning but hard to reuse, test, or rerun on a new dataset. scRNA-Flow
> exposes the same canonical Scanpy workflow as a documented, type-hinted,
> testable Python package and command-line tool.

---

## Table of contents

- [What is single-cell RNA-seq?](#what-is-single-cell-rna-seq)
- [Why does QC matter?](#why-does-qc-matter)
- [Pipeline overview](#pipeline-overview)
- [Installation](#installation)
- [Example: PBMC 3k in three commands](#example-pbmc-3k-in-three-commands)
- [Command-line reference](#command-line-reference)
- [Outputs](#outputs)
- [Project structure](#project-structure)
- [Biological interpretation example](#biological-interpretation-example)
- [Reproducibility caveats](#reproducibility-caveats)
- [Limitations and future improvements](#limitations-and-future-improvements)
- [Development](#development)
- [License](#license)

---

## What is single-cell RNA-seq?

Single-cell RNA-sequencing (scRNA-seq) measures the messenger-RNA content of
**individual cells**, instead of averaging across the millions of cells
typically pooled in a bulk RNA-seq sample. The result is a sparse matrix of
**transcript counts per gene per cell**, often containing tens of thousands of
cells and tens of thousands of genes. Because every cell is profiled
independently, scRNA-seq lets us:

- discover **cell types and states** in heterogeneous tissues without prior
  sorting,
- track **developmental trajectories** as a population differentiates,
- compare **healthy vs. perturbed** populations with single-cell resolution.

The trade-off is data quality: most cells capture only a small fraction of
their true transcripts ("dropout"), and contaminants like dying cells or
empty droplets need to be filtered out before any biological conclusions can
be trusted. That is what the QC step exists for.

## Why does QC matter?

Three classes of artifact dominate raw scRNA-seq output and would otherwise
masquerade as biological signal in downstream clustering:

| Artifact                 | Symptom                                                             | scRNA-Flow filter             |
|--------------------------|---------------------------------------------------------------------|-------------------------------|
| Empty droplets / debris  | Very low total counts and very few detected genes per "cell"        | `--min-genes`                 |
| Doublets / multiplets    | Suspiciously high gene counts per cell (two cells in one droplet)   | `--max-genes` (heuristic only — see [limitations](#limitations-and-future-improvements)) |
| Stressed / dying cells   | Disproportionately high mitochondrial-RNA fraction                  | `--max-mito`                  |
| Genes seen in 0–2 cells  | Pure noise that inflates dimensionality and slows everything down   | `--min-cells`                 |

Skipping these filters is the most common reason a clustering "doesn't make
biological sense": the algorithm dutifully partitions the noise.

> **Pick thresholds from the data, not from priors.** scRNA-Flow writes a
> pre-filter QC violin plot to `figures/qc_violin_prefilter.png` *before*
> applying any cutoffs, so you can see the actual distribution of counts,
> gene counts, and `% mito` in your sample and choose `--min-genes`,
> `--max-genes`, `--max-mito` accordingly. Defaults are PBMC-sensible, not
> universal.

> **Mito detection requires gene symbols.** scRNA-Flow flags mitochondrial
> genes by symbol prefix (`MT-` for human, `mt-` for mouse). If your
> `var_names` are Ensembl IDs (e.g. `ENSG00000198888`), the prefix match
> will silently flag zero genes and `--max-mito` becomes a no-op. The
> pipeline emits a loud warning when this happens; reload your data with
> `var_names='gene_symbols'` (the default for `sc.read_10x_mtx`) or supply
> an explicit Ensembl-ID list via the `qc.annotate_mito_genes(custom_genes=...)`
> API.

## Pipeline overview

```
raw counts ─► QC metrics ─► (pre-filter QC plot) ─► QC filter ─► normalize + log1p
                                                                       │
                              ┌────────────────────────────────────────┘
                              ▼
              HVG selection ─► (optional scale) ─► PCA → kNN graph → UMAP
                                                                       │
                              ┌────────────────────────────────────────┘
                              ▼
                       Leiden clustering → marker genes
                                              │
                                              ▼
                      processed_data.h5ad + plots + final_report.md
```

Each arrow corresponds to a small, focused module under `scrna_flow/`:

1. **`io.py`** – Read 10x `mtx`, `.h5ad`, or `.csv` count matrices.
2. **`qc.py`** – Flag mitochondrial / ribosomal genes, compute per-cell QC
   metrics, and apply user-configurable filters.
3. **`preprocessing.py`** – Library-size normalization, `log1p`, and
   highly variable gene (HVG) selection.
4. **`dimensionality.py`** – PCA, neighborhood graph, UMAP.
5. **`clustering.py`** – Leiden clustering at a configurable resolution.
6. **`markers.py`** – Per-cluster differential expression
   (Wilcoxon by default).
7. **`plots.py`** – QC violins, PCA, UMAPs, marker dotplot.
8. **`report.py`** – Render a Markdown report linking every figure and
   summary metric.
9. **`cli.py`** – Wire everything above together as a single command.

## Installation

scRNA-Flow targets Python 3.9+. Using a fresh virtual environment is
strongly recommended since Scanpy pulls in several scientific dependencies.

```bash
git clone https://github.com/your-username/scRNA-Flow.git
cd scRNA-Flow

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -U pip
pip install -e ".[dev]"            # editable install + pytest
```

Or, if you prefer not to install the package itself:

```bash
pip install -r requirements.txt
```

## Example: PBMC 3k in three commands

The classic PBMC 3k dataset (~2,700 peripheral blood mononuclear cells from a
healthy donor, generated by 10x Genomics) is small enough to process in a few
seconds and is exposed by Scanpy directly.

```bash
# 1. Fetch the example dataset (~5 MB, downloads once into data/pbmc3k/)
python scripts/download_example_data.py --outdir data/pbmc3k --source scanpy

# 2. Run the full pipeline against it
python -m scrna_flow.cli \
    --input data/pbmc3k/pbmc3k.h5ad \
    --input-format h5ad \
    --outdir outputs/pbmc3k_report \
    --min-genes 200 \
    --max-mito 10 \
    --resolution 0.5

# 3. Read the report (rendered Markdown, e.g. on GitHub or in VS Code)
#    The report contains links to every figure under figures/.
ls outputs/pbmc3k_report/
```

A single shell wrapper combining steps 1 and 2 is provided as
`scripts/run_example.sh`.

The same pipeline accepts a 10x mtx directory directly:

```bash
python scripts/download_example_data.py --outdir data/pbmc3k --source 10x

python -m scrna_flow.cli \
    --input data/pbmc3k/filtered_gene_bc_matrices/hg19 \
    --input-format 10x \
    --outdir outputs/pbmc3k_10x_report \
    --min-genes 200 --max-mito 10 --resolution 0.5
```

…a Cell Ranger HDF5 matrix (`filtered_feature_bc_matrix.h5`):

```bash
python -m scrna_flow.cli \
    --input sample/outs/filtered_feature_bc_matrix.h5 \
    --input-format 10x_h5 \
    --outdir outputs/sample_report
```

…and a CSV count matrix (rows = cells, columns = genes by default; pass
`--cells-as-columns` for the transposed layout):

```bash
python -m scrna_flow.cli \
    --input data/my_counts.csv \
    --input-format csv \
    --outdir outputs/my_report
```

## Command-line reference

```
python -m scrna_flow.cli --input <path> --outdir <dir> [options]
```

| Flag                  | Default     | Purpose                                                        |
|-----------------------|-------------|----------------------------------------------------------------|
| `--input`             | _required_  | Path to count matrix file or 10x mtx directory.                |
| `--input-format`      | inferred    | One of `10x`, `10x_h5`, `h5ad`, `csv`.                         |
| `--outdir`            | _required_  | Output directory (created if missing).                         |
| `--cells-as-columns`  | off         | For CSV inputs whose columns are cells.                        |
| `--min-genes`         | `200`       | Drop cells with fewer detected genes.                          |
| `--max-genes`         | `None`      | Drop cells with more detected genes (heuristic doublet filter).|
| `--max-mito`          | `None`      | Drop cells with > this percent mitochondrial counts.           |
| `--min-cells`         | `3`         | Drop genes detected in fewer cells.                            |
| `--target-sum`        | `1e4`       | Per-cell library-size target after normalization.              |
| `--n-top-genes`       | `2000`      | Number of HVGs to retain.                                      |
| `--hvg-flavor`        | `seurat`    | One of `seurat`, `cell_ranger`, `seurat_v3`.                   |
| `--scale`             | off         | Run `sc.pp.scale(max_value=10)` before PCA (Seurat-style).     |
| `--n-pcs`             | `50`        | Number of principal components (auto-clamped to data shape).   |
| `--n-neighbors`       | `15`        | kNN neighborhood size.                                         |
| `--resolution`        | `0.5`       | Leiden clustering resolution (higher → more clusters).         |
| `--leiden-flavor`     | `igraph`    | One of `igraph` (recommended, scanpy ≥1.10), `leidenalg`.      |
| `--n-top-markers`     | `25`        | Marker genes exported per cluster.                             |
| `--marker-method`     | `wilcoxon`  | Test used by `sc.tl.rank_genes_groups`.                        |
| `--dotplot-top-n`     | `5`         | Markers per cluster shown in the dotplot.                      |
| `--random-state`      | `0`         | Seed for PCA / UMAP / clustering (see [reproducibility](#reproducibility-caveats)). |
| `--log-level`         | `INFO`      | Verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`).               |

## Outputs

After a successful run, `outputs/<your-name>/` contains:

```
processed_data.h5ad             # AnnData with QC, embeddings, clusters, markers, raw counts in layers['counts']
qc_metrics.csv                  # one row per cell: total counts, # genes, % mito, % ribo (PRE-filter)
marker_genes.csv                # top markers per cluster (cluster, rank, gene, logFC, pval, pval_adj)
summary_metrics.json            # n_cells, n_genes, n_clusters, medians, n_HVG, qc_filter report, params
pipeline.log                    # full run log (also streamed to stderr)
final_report.md                 # human-readable report linking everything below
figures/
  qc_violin_prefilter.png       # QC distributions BEFORE filtering — use this to choose thresholds
  qc_violin_postfilter.png      # QC distributions AFTER filtering — sanity check on survivors
  pca.png                       # first two PCs
  umap_clusters.png             # UMAP coloured by Leiden cluster
  umap_pct_mt.png               # UMAP coloured by % mitochondrial counts (QC sanity check)
  marker_dotplot.png            # top markers × cluster dotplot
```

## Project structure

```
scrna_flow/
  __init__.py
  cli.py               # argparse entrypoint and end-to-end orchestration
  io.py                # 10x / h5ad / csv readers + h5ad writer
  qc.py                # mito/ribo flagging, QC metrics, configurable filters
  preprocessing.py     # normalize_total, log1p, HVG selection
  dimensionality.py    # PCA, neighbors, UMAP
  clustering.py        # Leiden clustering
  markers.py           # rank_genes_groups + tidy DataFrame export
  plots.py             # QC violins, PCA, UMAPs, dotplot
  report.py            # Markdown report writer
  utils.py             # logging, ensure_outdir, JSON-safe serialization

scripts/
  download_example_data.py   # fetch PBMC 3k via scanpy or 10x tarball
  run_example.sh             # end-to-end demo

tests/
  conftest.py
  test_io.py
  test_qc.py
  test_preprocessing.py

notebooks/
  scrna_flow_demo.ipynb      # optional walkthrough — NOT the source of truth

outputs/                     # gitignored; populated by the pipeline
README.md
LICENSE
requirements.txt
pyproject.toml
.gitignore
```

## Biological interpretation example

For the PBMC 3k example at `--resolution 0.5`, the pipeline typically
recovers between roughly 6 and 10 Leiden clusters (exact count depends on
Scanpy / igraph / leidenalg versions and seed). Hallmark markers you should
expect to see somewhere in `marker_genes.csv` for healthy peripheral blood:

| Likely cluster identity              | Canonical markers                       |
|--------------------------------------|-----------------------------------------|
| CD4⁺ T cells                         | `IL7R`, `LTB`, `CD3D`, `CD3E`           |
| CD8⁺ T cells                         | `CD8A`, `CD8B`, `GZMK`, `CCL5`          |
| NK cells                             | `NKG7`, `GNLY`, `GZMB`                  |
| B cells                              | `MS4A1` (CD20), `CD79A`, `CD79B`        |
| CD14⁺ classical monocytes            | `CD14`, `LYZ`, `S100A9`                 |
| FCGR3A⁺ non-classical monocytes      | `FCGR3A` (CD16), `MS4A7`, `CDKN1C`      |
| Dendritic cells                      | `FCER1A`, `CST3`                        |
| Megakaryocytes / platelets           | `PPBP`, `PF4`                           |

**Cluster numbers carry no biological meaning.** They are integer IDs that
the Leiden algorithm assigns in order of size, and they will change if you
re-run with a different resolution, seed, or Scanpy/igraph version. Always
validate cluster identity by markers, not by ID. T-cell subsets in
particular (CD4 naive vs. memory, regulatory T cells) generally require
higher resolution and additional markers — don't expect to see them at
`--resolution 0.5`.

## Reproducibility caveats

scRNA-Flow seeds PCA, neighbors, UMAP, and Leiden with `--random-state` so
runs against the same dataset and same software stack are reproducible. They
will *not* be bit-identical when:

- you change Scanpy, `numpy`, `scipy`, `igraph`, `leidenalg`, or `umap-learn`
  versions — Leiden clusters in particular can renumber or split/merge,
- you switch BLAS implementations (e.g. MKL vs. OpenBLAS) — PCA and
  downstream UMAP may shift slightly,
- you change `--leiden-flavor` (`igraph` and `leidenalg` are different
  algorithms; both are valid).

For publication-grade reproducibility, pin the full dependency stack
(`pip freeze > requirements.lock.txt`) alongside your `summary_metrics.json`
output, which already captures the scRNA-Flow version and every CLI parameter.

## Limitations and future improvements

scRNA-Flow is intentionally a *baseline* portfolio pipeline. It is **not** a
turnkey replacement for Cell Ranger, Seurat, or production atlas pipelines.
Known limitations and reasonable next steps:

- **No batch correction.** All cells are pooled into one PCA space. For
  multi-sample or multi-donor experiments you'll want
  [Harmony](https://github.com/slowkow/harmonypy),
  [scVI](https://scvi-tools.org/), or `bbknn` integrated as a step between
  preprocessing and `dimensionality`.
- **No principled doublet detection.** `--max-genes` is a crude proxy that
  catches the most extreme cases but misses homotypic doublets entirely.
  [Scrublet](https://github.com/swolock/scrublet) or `scDblFinder` are the
  right tools and would be a drop-in upgrade.
- **No empty-droplet correction beyond filtering.** Cell Ranger's filtered
  matrix already removes most empty droplets; for raw matrices,
  [emptyDrops](https://bioconductor.org/packages/DropletUtils/) is the
  community standard.
- **No ambient-RNA correction.** Tools like
  [SoupX](https://github.com/constantAmateur/SoupX) or
  [CellBender](https://github.com/broadinstitute/CellBender) are not wired in.
- **No automated cell-type labelling.** Marker genes are reported but
  cluster → cell-type assignment is left to the analyst. Tools like
  [CellTypist](https://www.celltypist.org/) or
  [SingleR](https://bioconductor.org/packages/SingleR/) could be plugged in
  after marker detection.
- **Single-modal (RNA only).** No CITE-seq, ATAC, or spatial integration.
- **In-memory only.** Datasets larger than RAM should be loaded with
  `anndata.read_h5ad(..., backed="r")` and processed with
  `scanpy.external` or `dask`-aware tooling.
- **No trajectory / pseudotime analysis.** PAGA, diffusion pseudotime, or
  scVelo would be natural follow-on modules.
- **Cluster stability is not assessed.** A cluster that appears at
  `--resolution 0.5` but vanishes at `0.4` and `0.6` is probably noise. For
  real biology, run a sweep and look at e.g.
  [`clustree`](https://github.com/lazappi/clustree) before committing to a
  number.

Pull requests addressing any of the above are welcome.

## Development

```bash
pip install -e ".[dev]"
pytest                                  # run the unit tests
python -m scrna_flow.cli --help         # inspect the CLI
```

The unit tests use a synthetic in-memory AnnData object (see
`tests/conftest.py`) so they run in a few seconds without needing any external
data download.

## License

Released under the MIT License. See [LICENSE](LICENSE).
