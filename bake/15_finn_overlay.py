# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""FinnGemma as an OVERLAY on the existing atlas, not as a second atlas.

The CellAtlas UE plugin has an "edition" mechanism: a folder of five files that
is a whole atlas of its own, with a mandatory `note` saying which model and which
data it is, so that two editions can never be two themes on one truth.

FinnGemma does not qualify, and this script exists to say so in data rather than
in prose. Checked against the plugin's own copy of the atlas:

    symbols      identical, same order        (19 881)
    coordinates  max abs difference 0.0       (their xyz IS this project's xy3)
    model        google/cellgemma-e4b         (the same one)

A FinnGemma edition would therefore be a byte-identical 1.6 MB duplicate whose
only difference is which 28 genes are highlighted. That is precisely the thing
the `note` field is there to prevent.

So this emits an overlay instead: indices into the atlas the plugin already has,
plus the measured group statistics. It is ~20 kB rather than 1.6 MB, it cannot
drift from the atlas it annotates, and it carries the negative result with it —
`verdict` per group, and `retention_3d` per gene — so a renderer cannot colour
the groups and silently imply a clustering the measurement rejects.

Run:
    E:\\_dev\\_llm_tools\\brainscope\\.venv\\Scripts\\python.exe bake\\15_finn_overlay.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GEO = ROOT / "web" / "data" / "finn_geometry.json"
LAYOUT = ROOT / "artifacts" / "atlas_layout.json"
OUT = ROOT / "web" / "data" / "finn_overlay.json"

# One sentence, and it must not promise more than the data gives.
NOTE = ("FinnGemma: the same google/cellgemma-e4b atlas, with 28 Finnish founder, "
        "FinnGen-protective and pharmacogenes marked. Measured result is negative "
        "\u2014 no functional group clusters more tightly than random panels of the "
        "same size (p<0.01); only the lipid group reaches p=0.044.")

PANEL_LABEL = {
    "heritage": "Finnish disease heritage",
    "protective": "FinnGen protective loss-of-function",
    "pgx": "Finnish pharmacogenes",
}


def main() -> None:
    geo = json.loads(GEO.read_text(encoding="utf-8"))
    layout = json.loads(LAYOUT.read_text(encoding="utf-8"))
    symbols = list(layout["symbols"])
    idx_of = {s: i for i, s in enumerate(symbols)}

    genes = []
    for g in geo["genes"]:
        i = idx_of.get(g["gene"])
        if i is None:
            raise SystemExit(f"{g['gene']} not in the atlas symbol list")
        genes.append({
            "gene": g["gene"],
            "index": i,                       # index into atlas3d.json symbols / xyz
            "panel": g["panel"],
            "group": g["group"] or None,
            "retention_3d": g["retention_3d"],
            "neighbours": [{"gene": n["gene"], "index": idx_of.get(n["gene"], -1),
                            "cosine": n["cosine"], "finnish": n["finnish"]}
                           for n in g["neighbours"][:8]],
        })

    groups = [{
        "id": gr["id"], "label": gr["label"], "color": gr["color"],
        "why": gr["why"], "genes": gr["genes"],
        "indices": [idx_of[x] for x in gr["genes"]],
        "n": gr["n"],
        "observed_cosine": gr["observed_cosine"],
        "null_mean": gr["null_mean"], "null_sd": gr["null_sd"],
        "z": gr["z"], "p_empirical": gr["p_empirical"],
        "in_group_neighbours": gr["in_group_neighbours"],
        "neighbours_checked": gr["neighbours_checked"],
        "mean_retention_3d": gr["mean_3d_retention"],
        "verdict": gr["verdict"],
    } for gr in geo["groups"]]

    out = {
        "schema": "cellatlas.overlay/1",
        "overlay_of": "cellatlas.atlas3d/1",
        "model_id": "google/cellgemma-e4b",
        "source_project": "github.com/pehmee/cellgemma-dash",
        "note": NOTE,
        "is_separate_atlas": False,
        "joins_by": ("index into atlas3d.json symbols/xyz; verified identical order "
                     "and coordinates (max abs diff 0.0) against the plugin's copy"),
        "n_atlas_genes": len(symbols),
        "n_marked": len(genes),
        "panels": [{"id": p["id"], "label": PANEL_LABEL.get(p["id"], p["label"]),
                    "color": p["color"], "n": p["n"],
                    "observed_cosine": p["observed_cosine"],
                    "null_mean": p["null_mean"], "z": p["z"],
                    "p_empirical": p["p_empirical"]}
                   for p in geo["panels"]],
        "groups": groups,
        "genes": genes,
        "projection_caveat": {
            "knn_k": geo["n_neighbours"],
            "mean_retention_3d": geo["mean_3d_retention_all"],
            "text": (f"The 3D projection keeps only "
                     f"{geo['mean_3d_retention_all'] * 100:.0f}% of these genes' "
                     f"{geo['n_neighbours']} true nearest neighbours. A tight cluster is "
                     f"evidence; two genes drawn apart are evidence of nothing."),
        },
        "statistics": {
            "n_permutations": geo["n_perm"],
            "rng_seed": geo["rng_seed"],
            "test": ("mean pairwise cosine in the full 2560-d gene embedding space, "
                     "against size-matched random panels drawn from the same vocabulary"),
        },
    }

    OUT.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {OUT}  ({OUT.stat().st_size / 1e3:.1f} kB)")
    print(f"  {len(genes)} genes marked out of {len(symbols)}")
    for gr in groups:
        print(f"  {gr['label']:<26} n={gr['n']}  z {gr['z']:+5.2f}  "
              f"p {gr['p_empirical']:.4f}  {gr['verdict']}")


if __name__ == "__main__":
    main()
