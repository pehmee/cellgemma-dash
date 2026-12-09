# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""Pull the gene-token embedding rows out of CellGemma and test whether the
geometry carries real biology before anything is built on top of it.

The test is blunt on purpose: if CellGemma's gene vectors encode biology, then
gene families that share a function (ribosomal proteins, mitochondrial-encoded
genes, HLA, histones, zinc fingers, olfactory receptors) must sit closer to each
other than to random genes. If they do not, the atlas is noise and should not be
drawn.

Reads the embedding table straight off the cached safetensors shard on CPU, so
it does not touch the GPU or disturb a model already loaded in another process.

Run:
    E:\\_dev\\_llm_tools\\brainscope\\.venv\\Scripts\\python.exe bake\\02_embed_geometry.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

MODEL_ID = "google/cellgemma-e4b"
ART = Path(__file__).resolve().parent.parent / "artifacts"
EMBED_KEY = "model.embed_tokens.weight"

# Gene families with a shared, well-known function. Prefix-matched on the symbol.
FAMILIES: dict[str, tuple[str, ...]] = {
    "ribosomal (RPL/RPS)": ("RPL", "RPS"),
    "mitochondrial-encoded (MT-)": ("MT-",),
    "MHC (HLA-)": ("HLA-",),
    "histones (H1-H4/HIST)": ("H1-", "H2A", "H2B", "H3-", "H3C", "H4C", "HIST"),
    "zinc fingers (ZNF)": ("ZNF",),
    "olfactory receptors (OR)": ("OR1", "OR2", "OR4", "OR5", "OR6", "OR8", "OR10", "OR51", "OR52"),
    "collagens (COL)": ("COL",),
    "keratins (KRT)": ("KRT",),
    "solute carriers (SLC)": ("SLC",),
    "interferon-induced (IFI/ISG/OAS/MX)": ("IFI", "ISG", "OAS", "MX1", "MX2"),
}


def load_rows(token_ids: list[int]) -> torch.Tensor:
    """Embedding rows for the given token ids, as float32, read from the shard."""
    snap = Path(snapshot_download(MODEL_ID, allow_patterns=["*.json"]))
    index = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shard = index["weight_map"][EMBED_KEY]
    shard_path = Path(snapshot_download(MODEL_ID, allow_patterns=[shard])) / shard
    print(f"reading {EMBED_KEY} from {shard}")

    lo, hi = min(token_ids), max(token_ids)
    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
        sl = f.get_slice(EMBED_KEY)
        shape = sl.get_shape()
        print(f"  table shape {tuple(shape)}  dtype {sl.get_dtype()}")
        block = sl[lo : hi + 1, :]
    rows = block[[t - lo for t in token_ids], :].to(torch.float32)
    del block
    return rows


def family_coherence(vecs: torch.Tensor, symbols: list[str]) -> None:
    """Mean within-family cosine vs. mean cosine to random genes."""
    idx_of = {s: i for i, s in enumerate(symbols)}
    g = torch.Generator().manual_seed(0)
    print(f"\n{'family':<36}{'n':>6}{'within':>9}{'random':>9}{'lift':>8}")
    print("-" * 68)
    for label, prefixes in FAMILIES.items():
        members = [i for s, i in idx_of.items() if s.startswith(prefixes)]
        if len(members) < 4:
            print(f"{label:<36}{len(members):>6}   too few members")
            continue
        m = vecs[members]
        sim = m @ m.T
        n = len(members)
        within = (sim.sum() - sim.diag().sum()) / (n * (n - 1))
        # Same number of random genes, for a like-sized comparison.
        rand = vecs[torch.randperm(vecs.shape[0], generator=g)[:n]]
        rsim = m @ rand.T
        rnd = rsim.mean()
        print(f"{label:<36}{n:>6}{within:>9.3f}{rnd:>9.3f}{within - rnd:>8.3f}")


def main() -> None:
    vocab = json.loads((ART / "gene_vocab.json").read_text(encoding="utf-8"))
    genes = [{"symbol": r["symbol"], "id": r["id"]} for r in vocab["genes"]]
    genes += [{"symbol": r["symbol"], "id": r["id"]} for r in vocab["base_vocab_atomic_genes"]]
    genes.sort(key=lambda r: r["symbol"])
    symbols = [r["symbol"] for r in genes]
    token_ids = [r["id"] for r in genes]
    print(f"gene tokens to embed: {len(genes)}")

    vecs = load_rows(token_ids)
    print(f"  rows {tuple(vecs.shape)}")
    norms = vecs.norm(dim=-1)
    print(f"  row norm: min {norms.min():.4f}  median {norms.median():.4f}  max {norms.max():.4f}")
    zero = int((norms < 1e-6).sum())
    if zero:
        print(f"  WARNING: {zero} all-zero rows (untrained tokens)")

    unit = torch.nn.functional.normalize(vecs, p=2, dim=-1)
    family_coherence(unit, symbols)

    # Global geometry: how much variance sits in the leading directions?
    centred = unit - unit.mean(0, keepdim=True)
    q, s, v = torch.pca_lowrank(centred, q=64, niter=4)
    var = (s**2) / (s**2).sum()
    print(f"\nPCA on unit vectors, variance explained:")
    print(f"  PC1-3   {var[:3].sum():.3f}   PC1-10  {var[:10].sum():.3f}   PC1-50  {var[:50].sum():.3f}")
    print(f"  per-PC: {[round(float(x), 4) for x in var[:8]]}")

    torch.save(
        {"symbols": symbols, "token_ids": token_ids, "unit": unit, "raw_norm": norms},
        ART / "gene_embeddings.pt",
    )
    print(f"\nwrote {ART / 'gene_embeddings.pt'}")


if __name__ == "__main__":
    main()
