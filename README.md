# MultiKind

**MultiKind** is a spatial multi-omics integration and trajectory-inference codebase. This curated repository contains the model and its required modules, a small synthetic RNA+ATAC quickstart, and the optional metric utilities. Repetitive parameter sweeps, intermediate notebooks, local paths, and large experimental input/output files are intentionally excluded.

> The quickstart creates synthetic data in memory. It is a software smoke example, not a reproduction of any biological result.

## Contents

| File | Purpose |
| --- | --- |
| `MultiKind.py` | Main two-modality training interface (`run`) |
| `preprocess.py` | Spatial graph, feature preparation, and modality helpers |
| `model.py`, `GAT.py` | Encoder, graph-attention layers, and losses |
| `CCAFS.py` | Cross-modality alignment and fusion |
| `traj.py` | Asymmetric multi-omics trajectory inference |
| `utils.py` | Optional clustering helpers; Mclust calls require R, `mclust`, and `rpy2` |
| `metric.py` | Spatial clustering and integration metrics |
| `examples/quickstart_synthetic.py` | One self-contained synthetic training and trajectory example |

## Installation

Use Python 3.10 or 3.11. PyTorch and PyTorch Geometric extension wheels depend on your operating system and CPU/CUDA build, so install those first using the [official PyTorch selector](https://pytorch.org/get-started/locally/) and the [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

For example, for PyTorch 2.1.0 on Linux with CPU-only support:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install torch-geometric==2.5.2
python -m pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.1.0+cpu.html
python -m pip install -r requirements.txt
```

For CUDA, select a matching PyTorch build and replace `+cpu` in the PyG wheel URL with the CUDA version reported by PyTorch (for example, `+cu118`). Do not mix extension wheels built for a different PyTorch/CUDA version.

## Quickstart

Run the small synthetic example from the repository root:

```bash
python examples/quickstart_synthetic.py
```

By default it trains for five epochs on 128 generated spots and writes two `.h5ad` files under `results/quickstart/`. Adjust the size, epoch count, or output directory as needed:

```bash
python examples/quickstart_synthetic.py --n-spots 128 --epochs 5 --output-dir results/quickstart
```

The example runs the model and asymmetric trajectory inference, then saves fused embeddings and the demonstration pseudotime in each output object's `obsm` and `obs` fields. The short default run is intended to check installation and API wiring; use a suitable training duration and validate scientific results for real analyses.

## Using real AnnData inputs

The model accepts two `AnnData` objects with the same observations in the same order. For both inputs:

- `obsm["spatial"]` must contain finite 2D coordinates, aligned row-by-row with `obs_names`.
- `uns["modality"]` must identify the assay as `"RNA"`, `"ATAC"`, or `"ADT"`.
- RNA and ATAC/ADT observation names must be identical and ordered identically before calling `run`.
- For `"ATAC"`, provide a precomputed LSI representation in `obsm["X_lsi"]`.
- For `"RNA"`, the current feature helper performs a 50-component PCA unless non-empty `var["highly_variable"]` is supplied; prepare enough observations and features.

Example API:

```python
import scanpy as sc
import torch
from MultiKind import run

rna = sc.read_h5ad("data/rna.h5ad")
atac = sc.read_h5ad("data/atac.h5ad")
atac = atac[rna.obs_names].copy()  # align by spot/cell identifiers first

model = run(rna, atac, device=torch.device("cuda" if torch.cuda.is_available() else "cpu"), epochs=600)
rna_result, atac_result = model.train()
```

For ATAC, prepare TF-IDF/LSI before training. For RNA, normalize/filter features as appropriate for the study. The example is not a substitute for modality-specific QC or preprocessing. The current primary training path constructs dense spatial and similarity matrices, so memory use grows quadratically with the number of observations; benchmark the data size before scaling up.

The main output keys added by training are `obsm["emb"]`, `obsm["co_emb"]`, and `obsm["emb_fused"]`. Trajectory inference additionally requires a cluster/domain label in `obs` and a spatial adjacency matrix; see the quickstart for the call pattern.

## Scope and data

This repository snapshot includes source code only. Original experimental datasets and derived outputs are not copied here; obtain data from their source and confirm redistribution permissions before publishing or sharing them. The excluded notebooks and repeated experiment variants remain unchanged in the original project directory.

No license was present in the source project, so this curated snapshot does not invent one. Add the license and citation metadata that match the authorship and publication terms before making the GitHub repository public.

