# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""Are the atlas's islands the same islands at another seed and perplexity?

WHY THIS EXISTS. Every map on the page comes from ONE t-SNE run: one seed, one
perplexity (30), one set of 1000 iterations. The page already says the projection
keeps only about 8 % of each gene's true neighbours, which is the honest limit of
a 2D view. It does not say whether the islands a visitor reads off that view
survive re-running the same computation. t-SNE is stochastic and perplexity sets
how much neighbourhood it tries to preserve, so a group that is tight at
perplexity 30, seed 0 can scatter at perplexity 15, seed 1. If that happens, a
labelled island is a property of one run rather than of the model's geometry, and
the page is inviting readers to interpret noise.

WHAT IT MEASURES. For every (perplexity, seed) in the grid it builds a 2D layout
with the project's own `conditional_p` and `tsne`, then reports two things:

  per layout   how much of the true neighbourhood survives (the page's own
               kNN-preservation measure, so the numbers are comparable), and
               family compactness, so a family can be seen to resolve or not

  across pairs the mean Jaccard overlap of each sampled gene's k nearest
               neighbours between two layouts: 1.0 means two runs place every
               gene among the same neighbours, and a value near the random floor
               means the islands are redrawn each time

There are two different stabilities here and they do not agree. The grid shares one
PCA basis, so it isolates the t-SNE seed. A real re-bake also draws the PCA basis
again, because `torch.pca_lowrank` is randomised and `bake/04_layout.py` does not seed
it; that is the number that says whether the published map is repeatable. Comparing
the shipped map against the fixed-PCA grid instead of against full re-bakes makes it
look like an outlier when it is an ordinary draw, which is why both are reported.

The shipped layout is scored first with the same harness. If that does not
reproduce the published figure, the measurement is wrong and the rest is noise,
so the script says so and stops.

No generation and no model load: it reads `artifacts/gene_embeddings.pt`. A full
grid is the expensive part — each cell is a 1000-iteration t-SNE over 19 881
points, minutes on a GPU and far worse on CPU. Start with --quick.

Run:
    E:\\_dev\\_llm_tools\\brainscope\\.venv\\Scripts\\python.exe bake\\17_stability.py --quick
    E:\\_dev\\_llm_tools\\brainscope\\.venv\\Scripts\\python.exe bake\\17_stability.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from itertools import combinations
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
OUT = ROOT / "web" / "data" / "stability.json"

K = 20            # neighbourhood size, as bake/05_validate_layout.py uses
SAMPLE = 3000     # query genes, as bake/05 uses
PCA_DIMS = 64     # as bake/04_layout.py uses

FULL_PERPLEXITIES = [15.0, 30.0, 50.0]
FULL_SEEDS = [0, 1, 2]
QUICK_PERPLEXITIES = [30.0]
QUICK_SEEDS = [0, 1]
FULL_REPEATS = 3          # end-to-end re-bakes, each with its own PCA draw


def load_sibling(name: str):
    """Import a bake module whose file name starts with a digit."""
    spec = importlib.util.spec_from_file_location(
        name.replace(".py", ""), ROOT / "bake" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def neighbour_agreement(a: torch.Tensor, b: torch.Tensor,
                        queries: torch.Tensor, knn_idx) -> float:
    """Mean Jaccard of each query gene's k nearest neighbours in two layouts."""
    ia, ib = knn_idx(a, queries, K), knn_idx(b, queries, K)
    total = 0.0
    for i in range(len(queries)):
        sa, sb = set(ia[i].tolist()), set(ib[i].tolist())
        total += len(sa & sb) / len(sa | sb)
    return total / len(queries)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="one perplexity and two seeds, to check the harness")
    args = ap.parse_args()

    layout_mod = load_sibling("04_layout.py")
    val_mod = load_sibling("05_validate_layout.py")

    blob = torch.load(ART / "gene_embeddings.pt")
    symbols: list[str] = blob["symbols"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {dev}, {len(symbols)} genes")

    high = blob["unit"].to(dev)
    g = torch.Generator().manual_seed(2)          # same query sample as bake/05
    queries = torch.randperm(high.shape[0], generator=g)[:SAMPLE].to(dev)

    rnd = torch.randn(high.shape[0], 2,
                      generator=torch.Generator().manual_seed(3)).to(dev)
    floor = val_mod.preservation(high, rnd, queries, K)
    floor_agree = neighbour_agreement(
        rnd, torch.randn(high.shape[0], 2,
                         generator=torch.Generator().manual_seed(4)).to(dev),
        queries, val_mod.knn_idx)
    print(f"random-layout floor: preservation {floor:.4f}, agreement {floor_agree:.4f}")

    # Does this harness reproduce the published number for the shipped layout?
    shipped = json.loads((ART / "atlas_layout.json").read_text(encoding="utf-8"))
    if shipped["symbols"] != symbols:
        raise SystemExit("layout and embedding symbol order differ")
    xy2 = torch.tensor(shipped["xy2"], dtype=torch.float32, device=dev)
    shipped_kept = val_mod.preservation(high, xy2, queries, K)
    print(f"shipped layout keeps {shipped_kept:.4f} "
          f"(page says 0.078; harness agrees if these match)")
    if abs(shipped_kept - 0.078) > 0.01:
        raise SystemExit(
            f"harness does not reproduce the published 0.078 (got {shipped_kept:.4f}); "
            "fix the measurement before trusting anything below")

    # Exactly bake/04_layout.py's input preparation, rescale included. Without that
    # rescale this grid measures a slightly different pipeline than the one that made
    # the map on the page, and the shipped layout then looks like an outlier when the
    # only thing that differed was the input scale.
    centred = high - high.mean(0, keepdim=True)
    _, _, v = torch.pca_lowrank(centred, q=PCA_DIMS, niter=8)
    x = centred @ v
    x = x / x[:, 0].std()
    print(f"PCA to {PCA_DIMS} dims, rescaled as bake/04 does\n")

    perps = QUICK_PERPLEXITIES if args.quick else FULL_PERPLEXITIES
    seeds = QUICK_SEEDS if args.quick else FULL_SEEDS
    print(f"grid: {len(perps)} perplexities x {len(seeds)} seeds "
          f"= {len(perps) * len(seeds)} t-SNE runs\n")

    # The shipped layout joins the comparison set. Without it the grid only says how
    # two fresh runs differ, not whether the map on the page is a typical draw.
    layouts: dict[str, torch.Tensor] = {"shipped": xy2}
    rows = []
    for perp in perps:
        p = layout_mod.conditional_p(x, perp)
        for seed in seeds:
            t0 = time.perf_counter()
            y = layout_mod.tsne(p, 2, seed=seed)
            kept = val_mod.preservation(high, y, queries, K)
            name = f"p{perp:g}:s{seed}"
            layouts[name] = y
            rows.append({"perplexity": perp, "seed": seed,
                         "knn_kept": round(kept, 4),
                         "vs_floor": round(kept / max(floor, 1e-9), 1),
                         "seconds": round(time.perf_counter() - t0, 1)})
            print(f"  {name:<12} keeps {kept:.4f}  "
                  f"{kept / max(floor, 1e-9):.0f}x floor  "
                  f"({time.perf_counter() - t0:.0f}s)")

    print(f"\nneighbour agreement between layouts (1.0 = identical neighbourhoods,"
          f" {floor_agree:.3f} = random)")
    def kind_of(a: str, b: str) -> str:
        if "shipped" in (a, b):
            return "shipped"
        return "seed" if a.split(":")[0] == b.split(":")[0] else "perplexity"

    pairs = []
    for a, b in combinations(layouts, 2):
        ag = neighbour_agreement(layouts[a], layouts[b], queries, val_mod.knn_idx)
        kind = kind_of(a, b)
        pairs.append({"a": a, "b": b, "agreement": round(ag, 4), "kind": kind})
        print(f"  {a:<12} vs {b:<12} {ag:.4f}  ({kind})")

    # The grid above shares one PCA draw, so it isolates the t-SNE seed. A real re-bake
    # draws the PCA basis again, because torch.pca_lowrank is randomised and nothing
    # seeds it. That is the number that says whether the map on the page is repeatable,
    # and it is the one to compare the shipped map against.
    print(f"\nfull pipeline repeats (fresh PCA draw each, as bake/04 does):")
    repeats: dict[str, torch.Tensor] = {}
    for i in range(FULL_REPEATS):
        t0 = time.perf_counter()
        c2 = high - high.mean(0, keepdim=True)
        _, _, v2 = torch.pca_lowrank(c2, q=PCA_DIMS, niter=8)
        x2 = c2 @ v2
        x2 = x2 / x2[:, 0].std()
        y2 = layout_mod.tsne(layout_mod.conditional_p(x2, layout_mod.PERPLEXITY), 2, seed=0)
        repeats[f"rebake{i}"] = y2
        print(f"  rebake{i}      keeps {val_mod.preservation(high, y2, queries, K):.4f}"
              f"  ({time.perf_counter() - t0:.0f}s)")

    rebake_pairs = []
    for a, b in combinations(repeats, 2):
        ag = neighbour_agreement(repeats[a], repeats[b], queries, val_mod.knn_idx)
        rebake_pairs.append({"a": a, "b": b, "agreement": round(ag, 4), "kind": "rebake"})
        print(f"  {a} vs {b}: {ag:.4f}")
    shipped_pairs = []
    for a, y2 in repeats.items():
        ag = neighbour_agreement(xy2, y2, queries, val_mod.knn_idx)
        shipped_pairs.append({"a": "shipped", "b": a, "agreement": round(ag, 4),
                              "kind": "shipped_vs_rebake"})
        print(f"  shipped vs {a}: {ag:.4f}")
    pairs += rebake_pairs + shipped_pairs

    fams = {n: val_mod.compactness(y.cpu(), symbols) for n, y in layouts.items()}

    # On Colab the bundle has no web/ tree, so the directory may not exist yet.
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "k": K, "sample": SAMPLE, "pca_dims": PCA_DIMS,
        "random_floor_preservation": round(floor, 5),
        "random_floor_agreement": round(floor_agree, 5),
        "shipped_knn_kept": round(shipped_kept, 4),
        "layouts": rows, "pairs": pairs, "families": fams,
    }, separators=(",", ":")), encoding="utf-8")
    print(f"\nwrote {OUT}")

    # A Jaccard is not a percentage of neighbours. For two sets of size k it implies
    # 2kj/(1+j) shared members, which is the number to quote; reading 0.35 as "35 % of
    # neighbours survive" understates it by a third.
    def shared(j: float) -> float:
        return 2 * K * j / (1 + j)

    print(f"\n{'comparison':<34}{'Jaccard':>9}{'shared of ' + str(K):>14}")
    print("-" * 57)
    for kind, label in (("seed", "t-SNE seed only, PCA held fixed"),
                        ("perplexity", "different perplexity, PCA held fixed"),
                        ("rebake", "a full re-bake (fresh PCA draw)"),
                        ("shipped_vs_rebake", "the shipped map vs a full re-bake"),
                        ("shipped", "the shipped map vs the fixed-PCA grid")):
        vals = [p["agreement"] for p in pairs if p["kind"] == kind]
        if vals:
            m = sum(vals) / len(vals)
            print(f"{label:<34}{m:>9.3f}{shared(m):>10.1f} of {K}")
    print(f"{'two random layouts':<34}{floor_agree:>9.4f}{shared(floor_agree):>10.1f} of {K}")

    print(f"\nfamily compactness (within-family distance / field, lower is tighter)")
    fam_names = sorted(next(iter(fams.values())).keys())
    for fam in fam_names:
        vals = [fams[n][fam] for n in layouts if fam in fams[n]]
        print(f"  {fam:<34}{min(vals):.3f} - {max(vals):.3f} across {len(vals)} layouts")


if __name__ == "__main__":
    main()
