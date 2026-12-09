# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""Decide what CellGemma's gene geometry actually encodes, before drawing it.

Three questions:
  1. Do nearest neighbours make biological sense? (the test that matters)
  2. What does the dominant direction PC1 encode? If it is token frequency or
     row norm rather than function, the atlas must not present it as biology.
  3. Does removing the top component sharpen family structure? (the standard
     "common component" correction for embedding spaces)

Run:
    E:\\_dev\\_llm_tools\\brainscope\\.venv\\Scripts\\python.exe bake\\03_diagnostics.py
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

ART = Path(__file__).resolve().parent.parent / "artifacts"

PROBES = [
    ("MYC", "expect MYCN / MYCL / MAX / MXD"),
    ("TP53", "expect MDM2 / CDKN1A / TP63 / TP73"),
    ("STAT1", "expect STAT2 / IRF9 / JAK / interferon genes"),
    ("RPL13", "expect other RPL / RPS"),
    ("HBB", "expect HBA1 / HBA2 / HBD / HBG"),
    ("CD8A", "expect CD8B / CD3 / CD4 / T-cell genes"),
    ("INS", "expect GCG / SST / IAPP / islet genes"),
    ("HDAC1", "expect HDAC2 / HDAC3 / SIN3A"),
]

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


def neighbours(unit: torch.Tensor, symbols: list[str], label: str) -> None:
    idx_of = {s: i for i, s in enumerate(symbols)}
    print(f"\n=== nearest neighbours [{label}] ===")
    for gene, expect in PROBES:
        i = idx_of.get(gene)
        if i is None:
            print(f"{gene}: not in vocabulary")
            continue
        sims = unit @ unit[i]
        sims[i] = -2.0
        vals, idxs = torch.topk(sims, 8)
        got = ", ".join(f"{symbols[j]}({v:.2f})" for v, j in zip(vals.tolist(), idxs.tolist()))
        print(f"  {gene:<7} {got}")
        print(f"  {'':<7} ^ {expect}")


def lifts(unit: torch.Tensor, symbols: list[str], label: str) -> dict[str, float]:
    idx_of = {s: i for i, s in enumerate(symbols)}
    g = torch.Generator().manual_seed(0)
    out: dict[str, float] = {}
    for fam, prefixes in FAMILIES.items():
        members = [i for s, i in idx_of.items() if s.startswith(prefixes)]
        if len(members) < 4:
            continue
        m = unit[members]
        n = len(members)
        sim = m @ m.T
        within = float((sim.sum() - sim.diag().sum()) / (n * (n - 1)))
        rand = unit[torch.randperm(unit.shape[0], generator=g)[:n]]
        out[fam] = within - float((m @ rand.T).mean())
    print(f"\nfamily lift [{label}]: " + "  ".join(f"{k} {v:+.3f}" for k, v in out.items()))
    print(f"  mean lift: {sum(out.values()) / len(out):+.4f}")
    return out


def main() -> None:
    blob = torch.load(ART / "gene_embeddings.pt")
    symbols: list[str] = blob["symbols"]
    unit: torch.Tensor = blob["unit"]
    vocab = json.loads((ART / "gene_vocab.json").read_text(encoding="utf-8"))
    token_ids = blob["token_ids"]
    appended = {r["id"] for r in vocab["genes"]}

    print(f"{len(symbols)} genes, {unit.shape[1]} dims")

    # --- 1. neighbours, raw space
    neighbours(unit, symbols, "raw unit vectors")
    base_lift = lifts(unit, symbols, "raw")

    # --- 2. what does PC1 encode?
    centred = unit - unit.mean(0, keepdim=True)
    total_var = float((centred**2).sum())
    q, s, v = torch.pca_lowrank(centred, q=32, niter=6)
    frac = [float(x) / total_var for x in (s**2)]
    print(f"\nvariance explained of TOTAL (not of captured): "
          f"PC1 {frac[0]:.3f}  PC1-3 {sum(frac[:3]):.3f}  PC1-10 {sum(frac[:10]):.3f}")

    pc1 = centred @ v[:, 0]
    raw_norm = blob.get("raw_norm")
    corr_items: list[tuple[str, float]] = []

    def corr(a: torch.Tensor, b: torch.Tensor) -> float:
        a = a - a.mean()
        b = b - b.mean()
        return float((a @ b) / (a.norm() * b.norm() + 1e-9))

    tid = torch.tensor([float(t) for t in token_ids])
    corr_items.append(("token id (alphabetical order within block)", corr(pc1, tid)))
    is_appended = torch.tensor([1.0 if t in appended else 0.0 for t in token_ids])
    corr_items.append(("is in appended block (vs base vocab)", corr(pc1, is_appended)))
    sym_len = torch.tensor([float(len(s)) for s in symbols])
    corr_items.append(("symbol length", corr(pc1, sym_len)))
    if raw_norm is not None:
        corr_items.append(("pre-normalisation row norm", corr(pc1, raw_norm)))

    print("\nPC1 correlates with:")
    for name, c in corr_items:
        print(f"  {c:+.3f}  {name}")

    # genes at the extremes of PC1 tell you what the axis is
    order = torch.argsort(pc1)
    print(f"  PC1 low  : {[symbols[i] for i in order[:12].tolist()]}")
    print(f"  PC1 high : {[symbols[i] for i in order[-12:].tolist()]}")

    # --- 3. does removing the top component sharpen structure?
    for k in (1, 2, 4):
        stripped = centred - (centred @ v[:, :k]) @ v[:, :k].T
        su = F.normalize(stripped, p=2, dim=-1)
        lifts(su, symbols, f"top-{k} PC removed")

    best = centred - (centred @ v[:, :1]) @ v[:, :1].T
    neighbours(F.normalize(best, p=2, dim=-1), symbols, "top-1 PC removed")

    torch.save({"v": v, "s": s, "mean": unit.mean(0, keepdim=True)}, ART / "pca_basis.pt")
    print(f"\nwrote {ART / 'pca_basis.pt'}")


if __name__ == "__main__":
    main()
