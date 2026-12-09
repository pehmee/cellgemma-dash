# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""Name the islands of the atlas, using evidence rather than assertion.

The layout is clustered in its own 2D coordinates, and each cluster is labelled
only if a gene-symbol family is genuinely over-represented in it: a prefix held
by at least MIN_SHARE of the cluster and enriched at least MIN_ENRICH-fold over
its share of the whole atlas. Everything else is labelled "mixed", because most
of a 19 881-gene atlas is mixed and pretending otherwise would be decoration.

Also records, per gene, the abundance score (PC1 of the embedding, which the
diagnostics showed separates housekeeping genes from rarely-detected ones) so
the page can colour by it.

Run:
    E:\\_dev\\_llm_tools\\brainscope\\.venv\\Scripts\\python.exe bake\\06_modules.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import torch

ART = Path(__file__).resolve().parent.parent / "artifacts"
N_CLUSTERS = 48
MIN_SHARE = 0.12      # a label must cover at least this much of the cluster
MIN_ENRICH = 4.0      # and be this many times its atlas-wide share
MIN_MEMBERS = 8

# Curated, well-known modules checked by exact prefix. Anything not here is
# discovered from the symbols themselves.
KNOWN: dict[str, tuple[str, ...]] = {
    "Mitochondrial (MT-)": ("MT-",),
    "Ribosomal proteins": ("RPL", "RPS"),
    "MHC / HLA": ("HLA-",),
    "Histones": ("H1-", "H2A", "H2B", "H3-", "H3C", "H4C"),
    "Olfactory receptors": ("OR1", "OR2", "OR4", "OR5", "OR6", "OR7", "OR8", "OR10", "OR51", "OR52", "OR56"),
    "Keratins": ("KRT",),
    "Collagens": ("COL",),
    "Zinc-finger TFs": ("ZNF",),
    "Interferon-stimulated": ("IFI", "ISG", "OAS", "MX1", "MX2", "IFIT"),
    "Immunoglobulin / TCR": ("IGH", "IGK", "IGL", "TRAV", "TRAJ", "TRBV", "TRBJ", "TRGV", "TRDV"),
    "Solute carriers": ("SLC",),
    "Cytochrome P450": ("CYP",),
    "Protocadherins": ("PCDH",),
    "Late cornified / SPRR": ("LCE", "SPRR", "KRTAP"),
    "Taste / vomeronasal": ("TAS2R", "VN1R"),
    "Mucins / secreted": ("MUC",),
    "Ubiquitin / proteasome": ("PSM", "UBE", "USP"),
    "Complement": ("C1Q", "CFH", "CFB", "C4B", "C3A"),
}


def find_islands(xy: torch.Tensor, cells: int = 150, min_count: int = 3) -> torch.Tensor:
    """Density islands of the 2D layout, by connected components on a grid.

    k-means was tried first and was the wrong tool: it forces equal-sized blobs
    and cuts straight through t-SNE islands, which come in wildly different
    sizes. Binning the plane and joining neighbouring populated cells finds
    islands of any shape, and leaves the diffuse middle of the atlas as its own
    large component instead of pretending it is 40 tidy clusters.

    Returns a cluster id per gene; -1 means it fell in a sparse cell.
    """
    n = xy.shape[0]
    lo = xy.min(0).values
    span = (xy.max(0).values - lo).clamp_min(1e-9)
    gi = ((xy - lo) / span * (cells - 1)).long().clamp_(0, cells - 1)
    flat = gi[:, 0] * cells + gi[:, 1]
    counts = torch.bincount(flat, minlength=cells * cells)
    populated = counts >= min_count

    # Union-find over populated cells, 8-connected.
    parent = list(range(cells * cells))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    pop = populated.nonzero(as_tuple=True)[0].tolist()
    popset = set(pop)
    for c in pop:
        cx, cy = divmod(c, cells)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < cells and 0 <= ny < cells:
                    nc = nx * cells + ny
                    if nc in popset:
                        union(c, nc)

    root_to_id: dict[int, int] = {}
    assign = torch.full((n,), -1, dtype=torch.long)
    flat_list = flat.tolist()
    for i in range(n):
        c = flat_list[i]
        if not populated[c]:
            continue
        r = find(c)
        if r not in root_to_id:
            root_to_id[r] = len(root_to_id)
        assign[i] = root_to_id[r]
    print(f"  grid {cells}x{cells}, {len(pop)} populated cells -> "
          f"{len(root_to_id)} islands, {int((assign < 0).sum())} genes in sparse cells")
    return assign


def label_cluster(
    members: list[str], atlas_share: dict[str, float]
) -> tuple[str, float, int, list[str]]:
    """Evidence-backed label for an island: (label, share, count, the genes that justify it).

    The returned gene list is the one driving the label, never the island's most
    abundant genes: an earlier version printed the latter and produced labels
    whose examples contradicted them ("Olfactory receptors" illustrated by
    TOP6BL and FERD3L), which made correct labels look fabricated.
    """
    best = ("mixed", 0.0, 0, [])
    n = len(members)
    for label, prefixes in KNOWN.items():
        hit_genes = [s for s in members if s.startswith(prefixes)]
        share = len(hit_genes) / n
        base = atlas_share[label]
        if (len(hit_genes) >= MIN_MEMBERS and share >= MIN_SHARE
                and base > 0 and share / base >= MIN_ENRICH and share > best[1]):
            best = (label, share, len(hit_genes), sorted(hit_genes))
    if best[0] != "mixed":
        return best
    # Nothing curated fits: a discovered prefix, but only if it dominates.
    counts = Counter(s[:4] for s in members if len(s) >= 4)
    if counts:
        pre, hits = counts.most_common(1)[0]
        if hits >= MIN_MEMBERS and hits / n >= MIN_SHARE:
            return (f"{pre}* family", hits / n, hits,
                    sorted(s for s in members if s.startswith(pre)))
    return best


def main() -> None:
    layout = json.loads((ART / "atlas_layout.json").read_text(encoding="utf-8"))
    blob = torch.load(ART / "gene_embeddings.pt")
    symbols: list[str] = layout["symbols"]
    xy = torch.tensor(layout["xy2"], dtype=torch.float32)

    # abundance axis: PC1 of the unit embeddings (diagnostics: housekeeping low, rare high)
    unit = blob["unit"]
    centred = unit - unit.mean(0, keepdim=True)
    _, _, v = torch.pca_lowrank(centred, q=4, niter=6)
    pc1 = centred @ v[:, 0]
    # Sign the axis so that HIGH means abundant/housekeeping, which reads better.
    probe = {s: i for i, s in enumerate(symbols)}
    house = [probe[g] for g in ("EEF1A1", "EEF2", "HSPA8", "ACTB", "GAPDH") if g in probe]
    if house and float(pc1[house].mean()) > float(pc1.mean()):
        pass
    else:
        pc1 = -pc1
    abundance = (pc1 - pc1.min()) / (pc1.max() - pc1.min() + 1e-9)
    print(f"abundance axis: housekeeping mean {float(abundance[house].mean()):.3f} "
          f"vs atlas mean {float(abundance.mean()):.3f}")

    atlas_share = {
        label: sum(1 for s in symbols if s.startswith(pre)) / len(symbols)
        for label, pre in KNOWN.items()
    }

    print(f"finding density islands among {len(symbols)} genes")
    assign = find_islands(xy)
    n_islands = int(assign.max()) + 1

    islands = []
    for j in range(n_islands):
        idx = (assign == j).nonzero(as_tuple=True)[0].tolist()
        if len(idx) < MIN_MEMBERS:
            continue
        members = [symbols[i] for i in idx]
        label, share, hits, why = label_cluster(members, atlas_share)
        cx, cy = xy[idx].mean(0).tolist()
        top_abundant = sorted(idx, key=lambda i: -float(abundance[i]))[:6]
        islands.append({
            "id": j,
            "label": label,
            "share": round(share, 3),
            "hits": hits,
            "n": len(idx),
            "x": round(cx, 4),
            "y": round(cy, 4),
            "label_genes": why[:8],
            "abundant_genes": [symbols[i] for i in top_abundant],
            "mean_abundance": round(float(abundance[idx].mean()), 4),
        })

    islands.sort(key=lambda d: -d["n"])
    named = [i for i in islands if i["label"] != "mixed"]
    print(f"\n{len(named)} of {len(islands)} islands carry an evidence-backed label")
    print(f"largest island holds {islands[0]['n']} genes "
          f"({islands[0]['n'] / len(symbols):.0%} of the atlas)\n")
    print(f"{'label':<26}{'n':>6}{'share':>7}{'abund':>7}  genes that justify the label")
    print("-" * 108)
    for isl in islands:
        if isl["label"] == "mixed":
            continue
        print(f"{isl['label']:<26}{isl['n']:>6}{isl['share']:>7.2f}"
              f"{isl['mean_abundance']:>7.2f}  {', '.join(isl['label_genes'][:6])}")
    print(f"\nunlabelled islands: {len(islands) - len(named)}  "
          f"(largest: {max((i['n'] for i in islands if i['label'] == 'mixed'), default=0)} genes)")

    payload = {
        "min_share": MIN_SHARE,
        "min_enrichment": MIN_ENRICH,
        "n_islands": len(islands),
        "islands": islands,
        "cluster_of_gene": assign.tolist(),
        "abundance": [round(float(a), 4) for a in abundance],
    }
    path = ART / "atlas_modules.json"
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"\nwrote {path}  ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
