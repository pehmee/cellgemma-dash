# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""Decide whether the atlas layout can be trusted before anything is drawn on it.

A pretty projection that scrambles neighbourhoods is a lie, so two measures:

  1. Neighbourhood preservation. For each gene, take its k nearest neighbours in
     the real 2560-d embedding and ask what fraction land among its k nearest in
     the projection. Compared against the value a random layout would score, so
     the number means something.
  2. Family compactness. Mean pairwise distance within a known gene family,
     divided by the mean pairwise distance of the whole atlas. Below 1 means the
     family is drawn tighter than the field; near 1 means the layout lost it.

Both are reported for t-SNE 2D, t-SNE 3D and PCA 3D, so the choice is evidence
rather than taste.

Run:
    E:\\_dev\\_llm_tools\\brainscope\\.venv\\Scripts\\python.exe bake\\05_validate_layout.py
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

ART = Path(__file__).resolve().parent.parent / "artifacts"
K = 20
SAMPLE = 4000  # genes used as query points; full 19881 x 19881 per layout is wasteful

FAMILIES = {
    "ribosomal": ("RPL", "RPS"),
    "mito": ("MT-",),
    "HLA": ("HLA-",),
    "histone": ("H1-", "H2A", "H2B", "H3-", "H3C", "H4C", "HIST"),
    "olfactory": ("OR1", "OR2", "OR4", "OR5", "OR6", "OR8", "OR10", "OR51", "OR52"),
    "keratin": ("KRT",),
    "interferon": ("IFI", "ISG", "OAS", "MX1", "MX2"),
    "collagen": ("COL",),
}


def knn_idx(x: torch.Tensor, queries: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the k nearest rows of x for each row of x[queries]."""
    out = torch.empty(len(queries), k, dtype=torch.long, device=x.device)
    sq = (x * x).sum(1)
    step = 512
    for s in range(0, len(queries), step):
        q = queries[s : s + step]
        d = sq[q][:, None] + sq[None, :] - 2.0 * (x[q] @ x.T)
        d[torch.arange(len(q), device=x.device), q] = float("inf")
        out[s : s + step] = torch.topk(d, k, largest=False).indices
    return out


def preservation(high: torch.Tensor, low: torch.Tensor, queries: torch.Tensor, k: int) -> float:
    a = knn_idx(high, queries, k)
    b = knn_idx(low, queries, k)
    hit = 0
    for i in range(len(queries)):
        hit += len(set(a[i].tolist()) & set(b[i].tolist()))
    return hit / (len(queries) * k)


def compactness(low: torch.Tensor, symbols: list[str]) -> dict[str, float]:
    idx_of = {s: i for i, s in enumerate(symbols)}
    g = torch.Generator().manual_seed(1)
    ref_idx = torch.randperm(low.shape[0], generator=g)[:3000]
    ref = low[ref_idx]
    field = torch.cdist(ref, ref).mean()
    out: dict[str, float] = {}
    for fam, prefixes in FAMILIES.items():
        members = [i for s, i in idx_of.items() if s.startswith(prefixes)]
        if len(members) < 4:
            continue
        m = low[members]
        d = torch.cdist(m, m)
        n = len(members)
        within = (d.sum() - d.diag().sum()) / (n * (n - 1))
        out[fam] = float(within / field)
    return out


def main() -> None:
    blob = torch.load(ART / "gene_embeddings.pt")
    symbols: list[str] = blob["symbols"]
    layout = json.loads((ART / "atlas_layout.json").read_text(encoding="utf-8"))
    assert layout["symbols"] == symbols, "layout and embedding symbol order differ"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    high = blob["unit"].to(dev)
    g = torch.Generator().manual_seed(2)
    queries = torch.randperm(high.shape[0], generator=g)[:SAMPLE].to(dev)

    # What would a random layout score? That is the floor any projection must beat.
    rnd = torch.randn(high.shape[0], 2, generator=torch.Generator().manual_seed(3)).to(dev)
    floor = preservation(high, rnd, queries, K)
    print(f"{len(symbols)} genes, k={K}, {SAMPLE} query genes")
    print(f"random-layout floor: {floor:.4f}\n")

    views = {
        "t-SNE 2D": torch.tensor(layout["xy2"], dtype=torch.float32, device=dev),
        "t-SNE 3D": torch.tensor(layout["xy3"], dtype=torch.float32, device=dev),
        "PCA 3D": torch.tensor(layout["pca3"], dtype=torch.float32, device=dev),
    }
    print(f"{'view':<10}{'kNN kept':>10}{'vs floor':>10}")
    print("-" * 30)
    scores = {}
    for name, low in views.items():
        p = preservation(high, low, queries, K)
        scores[name] = p
        print(f"{name:<10}{p:>10.4f}{p / max(floor, 1e-9):>9.0f}x")

    print(f"\n{'family':<12}" + "".join(f"{n:>11}" for n in views))
    print("-" * (12 + 11 * len(views)))
    comps = {n: compactness(low.cpu(), symbols) for n, low in views.items()}
    fams = sorted(next(iter(comps.values())).keys())
    for fam in fams:
        print(f"{fam:<12}" + "".join(f"{comps[n][fam]:>11.3f}" for n in views))
    print(f"{'mean':<12}" + "".join(
        f"{sum(comps[n].values()) / len(comps[n]):>11.3f}" for n in views))
    print("\n(compactness: <1 means drawn tighter than the field; 1.0 means lost)")


if __name__ == "__main__":
    main()
