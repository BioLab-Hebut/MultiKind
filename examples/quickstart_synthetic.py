#!/usr/bin/env python3
"""Train MultiKind on a small, generated RNA+ATAC-like spatial example."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from MultiKind import run  # noqa: E402
from traj import run_universal_asymmetric_trajectory_inference  # noqa: E402


def make_toy_data(n_spots: int, seed: int) -> tuple[ad.AnnData, ad.AnnData]:
    """Create aligned modalities with shared smooth spatial structure."""
    if n_spots < 51:
        raise ValueError("n_spots must be at least 51 (RNA PCA uses 50 components).")

    rng = np.random.default_rng(seed)
    side = int(np.ceil(np.sqrt(n_spots)))
    grid_x, grid_y = np.meshgrid(np.arange(side), np.arange(side))
    coords = np.column_stack([grid_x.ravel(), grid_y.ravel()])[:n_spots].astype(np.float32)
    coords += rng.normal(0, 0.08, coords.shape).astype(np.float32)
    coords /= max(float(coords.max()), 1.0)

    x, y = coords.T
    latent = np.column_stack(
        [np.sin(np.pi * x), np.cos(np.pi * y), x * y, x - y]
    ).astype(np.float32)

    # Positive count-like matrices. The toy values are synthetic, not study data.
    rna_loadings = rng.normal(0, 0.7, (latent.shape[1], 64)).astype(np.float32)
    rna_rate = np.exp(np.clip(latent @ rna_loadings + 1.8, -2, 5))
    rna_counts = rng.poisson(rna_rate).astype(np.float32)

    atac_loadings = rng.normal(0, 0.6, (latent.shape[1], 80)).astype(np.float32)
    atac_rate = np.exp(np.clip(latent @ atac_loadings + 1.5, -2, 5))
    atac_counts = rng.poisson(atac_rate).astype(np.float32)
    atac_lsi = latent @ rng.normal(0, 1, (latent.shape[1], 50)).astype(np.float32)
    atac_lsi += rng.normal(0, 0.1, atac_lsi.shape).astype(np.float32)

    spot_names = pd.Index([f"spot_{i:04d}" for i in range(n_spots)])
    rna = ad.AnnData(
        X=rna_counts,
        obs=pd.DataFrame(index=spot_names.copy()),
        var=pd.DataFrame(index=[f"gene_{i:03d}" for i in range(rna_counts.shape[1])]),
    )
    atac = ad.AnnData(
        X=atac_counts,
        obs=pd.DataFrame(index=spot_names.copy()),
        var=pd.DataFrame(index=[f"peak_{i:03d}" for i in range(atac_counts.shape[1])]),
    )
    for obj, modality in ((rna, "RNA"), (atac, "ATAC")):
        obj.uns["modality"] = modality
        obj.obsm["spatial"] = coords.copy()
        obj.obs["demo_domain"] = pd.Categorical(
            np.minimum((coords[:, 0] * 4).astype(int), 3).astype(str)
        )
    atac.obsm["X_lsi"] = atac_lsi

    # Keep the generated input matrices small and easy to inspect.
    sc.pp.normalize_total(rna, target_sum=1e4)
    sc.pp.log1p(rna)
    return rna, atac


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "quickstart")
    parser.add_argument("--n-spots", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rna, atac = make_toy_data(args.n_spots, args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}; spots={args.n_spots}; epochs={args.epochs}")

    model = run(
        rna,
        atac,
        device=device,
        epochs=args.epochs,
        random_seed=args.seed,
        dim_output=64,
    )
    rna_out, atac_out = model.train()

    pseudotime = run_universal_asymmetric_trajectory_inference(
        adata_upstream=rna_out,
        adata_downstream=atac_out,
        spatial_adj_csr=rna_out.obsm["graph_neigh"],
        cluster_key="demo_domain",
        co_emb_key="co_emb",
        spatial_anchor="west",
        device=device,
    )
    rna_out.obs["pseudotime"] = pseudotime.reindex(rna_out.obs_names)
    atac_out.obs["pseudotime"] = pseudotime.reindex(atac_out.obs_names)

    rna_path = args.output_dir / "rna_multikind.h5ad"
    atac_path = args.output_dir / "atac_multikind.h5ad"
    rna_out.write_h5ad(rna_path)
    atac_out.write_h5ad(atac_path)
    print(f"RNA fused embedding: {rna_out.obsm['emb_fused'].shape}")
    print(f"ATAC fused embedding: {atac_out.obsm['emb_fused'].shape}")
    print("Added demo_domain and pseudotime to both AnnData objects.")
    print(f"Saved: {rna_path}\n       {atac_path}")


if __name__ == "__main__":
    main()
