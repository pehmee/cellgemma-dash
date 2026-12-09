# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""Lay out the 19 881 gene tokens as a co-expression atlas, in 2D and 3D.

Diagnostics (03) showed the embedding geometry is co-expression structure, and
that removing the leading principal component DESTROYS family structure
(mean family lift 0.071 -> 0.049). So no common-component correction is applied
here: the raw unit vectors go in, PCA only reduces dimension.

t-SNE is run in full (exact, all pairs) on the GPU, row-chunked so peak memory
stays bounded and a model already loaded in another process is not starved.

Run:
    E:\\_dev\\_llm_tools\\brainscope\\.venv\\Scripts\\python.exe bake\\04_layout.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

ART = Path(__file__).resolve().parent.parent / "artifacts"
PERPLEXITY = 30.0
PCA_DIMS = 64
ITERS = 1000
EARLY_EXAG_ITERS = 250
EARLY_EXAG = 12.0
CHUNK = 2048


def pick_device() -> torch.device:
    if not torch.cuda.is_available():
        print("CUDA not available, running on CPU (slow)")
        return torch.device("cpu")
    free, total = torch.cuda.mem_get_info(0)
    print(f"GPU free {free / 1e9:.1f} GB of {total / 1e9:.1f} GB")
    if free < 6e9:
        print("  too little free VRAM, falling back to CPU")
        return torch.device("cpu")
    return torch.device("cuda")


def conditional_p(x: torch.Tensor, perplexity: float) -> torch.Tensor:
    """Row-conditional Gaussian affinities with per-point bandwidth, chunked."""
    n = x.shape[0]
    target = torch.log(torch.tensor(perplexity, device=x.device, dtype=torch.float32))
    sq = (x * x).sum(1)
    out = torch.zeros(n, n, device=x.device, dtype=torch.float32)
    t0 = time.perf_counter()
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        d = sq[s:e, None] + sq[None, :] - 2.0 * (x[s:e] @ x.T)
        d.clamp_(min=0.0)
        rows = torch.arange(s, e, device=x.device)
        d[rows - s, rows] = float("inf")  # exclude self
        lo = torch.full((e - s, 1), 1e-10, device=x.device)
        hi = torch.full((e - s, 1), 1e10, device=x.device)
        beta = torch.ones((e - s, 1), device=x.device)
        for _ in range(60):  # binary search on precision beta = 1/(2 sigma^2)
            w = torch.exp(-d * beta)
            ssum = w.sum(1, keepdim=True).clamp_min(1e-12)
            # Shannon entropy of the row distribution, in nats
            h = torch.log(ssum) + beta * (d.nan_to_num(0.0) * w).sum(1, keepdim=True) / ssum
            too_wide = h > target
            lo = torch.where(too_wide, beta, lo)
            hi = torch.where(too_wide, hi, beta)
            beta = torch.where(
                too_wide,
                torch.where(hi > 1e9, beta * 2.0, (beta + hi) / 2.0),
                torch.where(lo < 1e-9, beta / 2.0, (beta + lo) / 2.0),
            )
        w = torch.exp(-d * beta)
        out[s:e] = w / w.sum(1, keepdim=True).clamp_min(1e-12)
        del d, w
    print(f"  affinities in {time.perf_counter() - t0:.1f}s")
    p = (out + out.T) / (2.0 * n)
    return p.clamp_min(1e-12)


def tsne(p: torch.Tensor, dims: int, seed: int = 0) -> torch.Tensor:
    n = p.shape[0]
    g = torch.Generator(device="cpu").manual_seed(seed)
    y = (torch.randn(n, dims, generator=g) * 1e-4).to(p.device)
    vel = torch.zeros_like(y)
    gains = torch.ones_like(y)
    t0 = time.perf_counter()
    for it in range(ITERS):
        exag = EARLY_EXAG if it < EARLY_EXAG_ITERS else 1.0
        momentum = 0.5 if it < 250 else 0.8
        ysq = (y * y).sum(1)
        # Z (the normaliser of Q) needs a full pass before the gradient pass.
        z = torch.zeros((), device=y.device)
        for s in range(0, n, CHUNK):
            e = min(s + CHUNK, n)
            num = 1.0 / (1.0 + (ysq[s:e, None] + ysq[None, :] - 2.0 * (y[s:e] @ y.T)).clamp_(min=0.0))
            rows = torch.arange(s, e, device=y.device)
            num[rows - s, rows] = 0.0
            z = z + num.sum()
            del num
        z = z.clamp_min(1e-12)
        grad = torch.zeros_like(y)
        for s in range(0, n, CHUNK):
            e = min(s + CHUNK, n)
            num = 1.0 / (1.0 + (ysq[s:e, None] + ysq[None, :] - 2.0 * (y[s:e] @ y.T)).clamp_(min=0.0))
            rows = torch.arange(s, e, device=y.device)
            num[rows - s, rows] = 0.0
            mult = (exag * p[s:e] - num / z) * num
            grad[s:e] = 4.0 * (mult.sum(1, keepdim=True) * y[s:e] - mult @ y)
            del num, mult
        # Jacobs adaptive gains, as in van der Maaten's reference implementation
        same = (grad > 0) == (vel > 0)
        gains = torch.where(same, gains * 0.8, gains + 0.2).clamp_min(0.01)
        vel = momentum * vel - 200.0 * gains * grad
        y = y + vel
        y = y - y.mean(0, keepdim=True)
        if it % 100 == 0 or it == ITERS - 1:
            print(f"  iter {it:4d}  |grad| {float(grad.norm()):.4f}  "
                  f"spread {float(y.std()):.3f}  {time.perf_counter() - t0:.0f}s")
    return y


def main() -> None:
    blob = torch.load(ART / "gene_embeddings.pt")
    symbols: list[str] = blob["symbols"]
    unit: torch.Tensor = blob["unit"]
    dev = pick_device()
    print(f"{len(symbols)} genes")

    x = unit.to(dev)
    centred = x - x.mean(0, keepdim=True)
    _, s, v = torch.pca_lowrank(centred, q=PCA_DIMS, niter=8)
    red = centred @ v
    red = red / red[:, 0].std()  # scale so distances are O(1)
    print(f"PCA -> {tuple(red.shape)}")

    p = conditional_p(red, PERPLEXITY)
    print(f"P matrix {tuple(p.shape)}  {p.element_size() * p.nelement() / 1e9:.2f} GB")

    out: dict[str, list] = {}
    for dims in (2, 3):
        print(f"\nt-SNE {dims}D:")
        y = tsne(p, dims)
        y = y - y.mean(0, keepdim=True)
        y = y / y.abs().max()
        out[f"xy{dims}"] = [[round(float(c), 4) for c in row] for row in y.cpu()]

    # PCA coordinates too: the honest linear view, and PC1 is the abundance axis.
    pc = (red[:, :3] / red[:, :3].abs().max()).cpu()
    out["pca3"] = [[round(float(c), 4) for c in row] for row in pc]

    payload = {
        "model_id": "google/cellgemma-e4b",
        "n_genes": len(symbols),
        "symbols": symbols,
        "token_ids": blob["token_ids"],
        "perplexity": PERPLEXITY,
        "pca_dims": PCA_DIMS,
        "iters": ITERS,
        **out,
    }
    path = ART / "atlas_layout.json"
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"\nwrote {path}  ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
