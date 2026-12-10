# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""Feature 3: where the Finnish panels sit in the model's 19 881-gene geometry.

"These genes cluster" is a claim, so it gets a number and a null. For each
functional group the mean pairwise cosine between its genes is compared against
40 000 random panels of the SAME SIZE drawn from the same vocabulary. The output
is a z-score and an empirical p, and a group whose p is unremarkable is reported
as not clustering rather than quietly dropped.

The expected answer, from bake/03_diagnostics.py, is that most functional groups
do NOT cluster: these embeddings encode co-expression, not gene function. INS
sits with pancreatic acinar enzymes, not with islet genes. So a lysosomal-storage
panel scattering is the geometry behaving as measured, not a bug, and a tight
group is the surprising result worth looking at.

Two further numbers, because the page draws a projection and a projection lies:
  * in-group neighbour rate: of each gene's 20 nearest neighbours in the full
    2560-d space, how many are in its own group, against the chance rate.
  * 3D retention: how many of a gene's 20 true nearest neighbours are still
    among its 20 nearest in the baked xy3 layout. The atlas-wide figure is ~8 %,
    so two Finnish genes drawn apart is not evidence they are apart.

No GPU and no model load: reads artifacts/gene_embeddings.pt (unit-normalised)
and artifacts/atlas_layout.json from the existing bake.

Run:
    E:\\_dev\\_llm_tools\\brainscope\\.venv\\Scripts\\python.exe bake\\12_finnish_geometry.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
OUT = ROOT / "web" / "data" / "finn_geometry.json"

N_PERM = 40000
N_NEIGH = 20
RNG_SEED = 11

# The groups the user named, plus the two the panels support. Membership comes
# from the curated catalogue in cellgemma-studio, not from memory.
GROUPS: list[dict] = [
    {"id": "lysosomal", "label": "Lysosomal storage",
     "genes": ["AGA", "PPT1", "CLN3", "CLN5"], "color": "#f43f5e",
     "why": "four founder diseases of one organelle: AGU and three neuronal ceroid lipofuscinoses"},
    {"id": "mitochondrial", "label": "Mitochondrial",
     "genes": ["POLG", "BCS1L", "CHCHD10"], "color": "#f59e0b",
     "why": "MIRAS, GRACILE and SMAJ: mtDNA replication, complex III assembly, cristae junctions"},
    {"id": "autoimmune", "label": "Autoimmune",
     "genes": ["AIRE", "TYK2", "IFIH1"], "color": "#10b981",
     "why": "APECED plus the two FinnGen protective alleles; thymic selection and interferon signalling"},
    {"id": "lipid", "label": "Lipid / cardiometabolic",
     "genes": ["PCSK9", "ANGPTL3", "APOC3"], "color": "#38bdf8",
     "why": "three FinnGen protective LoF genes acting on the same plasma lipoprotein pathway"},
    {"id": "retinal", "label": "Sensory / retinal",
     "genes": ["RS1", "CLRN1"], "color": "#8b5cf6",
     "why": "XLRS and Usher type III: photoreceptor and hair-cell structure"},
    {"id": "pgx", "label": "Pharmacogenes",
     "genes": ["SLCO1B1", "CYP2C19", "CYP2D6", "DPYD", "TPMT"], "color": "#ec4899",
     "why": "hepatic drug transport and metabolism, the one group with a shared tissue AND a shared pathway"},
]

PANELS: list[dict] = [
    {"id": "heritage", "label": "Finnish disease heritage", "color": "#f43f5e",
     "genes": ["AGA", "CSTB", "AIRE", "PPT1", "CLN3", "CLN5", "BCS1L", "TRIM37",
               "NPHS1", "SLC26A2", "POLG", "CHCHD10", "C9ORF72", "RS1", "CLRN1"]},
    {"id": "protective", "label": "FinnGen protective LoF", "color": "#10b981",
     "genes": ["TYK2", "PCSK9", "ANGPTL3", "APOC3", "IFIH1", "SLC30A8", "IL33", "GPR75"]},
    {"id": "pgx", "label": "Pharmacogenes", "color": "#ec4899",
     "genes": ["SLCO1B1", "CYP2C19", "CYP2D6", "DPYD", "TPMT"]},
]


def mean_pairwise(unit: torch.Tensor, idxs: list[int]) -> float:
    sub = unit[idxs]
    sim = sub @ sub.T
    n = len(idxs)
    off = ~torch.eye(n, dtype=torch.bool)
    return float(sim[off].mean())


def permutation_null(unit: torch.Tensor, size: int, n_perm: int,
                     rng: np.random.Generator) -> np.ndarray:
    """Mean pairwise cosine of n_perm random panels of `size` genes."""
    n_genes = unit.shape[0]
    out = np.empty(n_perm, dtype=np.float64)
    off = ~torch.eye(size, dtype=torch.bool)
    for k in range(n_perm):
        pick = rng.choice(n_genes, size=size, replace=False)
        sub = unit[pick]
        sim = sub @ sub.T
        out[k] = float(sim[off].mean())
    return out


def main() -> None:
    emb = torch.load(ART / "gene_embeddings.pt", map_location="cpu")
    unit: torch.Tensor = emb["unit"].float()
    symbols: list[str] = list(emb["symbols"])
    idx_of = {s: i for i, s in enumerate(symbols)}
    n_genes = len(symbols)
    print(f"{n_genes} genes, {unit.shape[1]} dims")

    layout = json.loads((ART / "atlas_layout.json").read_text(encoding="utf-8"))
    if list(layout["symbols"]) != symbols:
        raise SystemExit("layout and embedding symbol order differ; aborting")
    xy2 = np.asarray(layout["xy2"], dtype=np.float32)
    xy3 = np.asarray(layout["xy3"], dtype=np.float32)

    rng = np.random.default_rng(RNG_SEED)

    # ---- true 20 nearest neighbours in full space, for every panel gene
    all_panel_genes = sorted({g for p in PANELS for g in p["genes"]})
    missing = [g for g in all_panel_genes if g not in idx_of]
    if missing:
        raise SystemExit(f"not in vocabulary: {missing}")
    print(f"{len(all_panel_genes)} panel genes, all in the vocabulary")

    group_of: dict[str, str] = {}
    for grp in GROUPS:
        for g in grp["genes"]:
            group_of[g] = grp["id"]

    neigh_full: dict[str, list[tuple[str, float]]] = {}
    retention: dict[str, float] = {}
    for g in all_panel_genes:
        i = idx_of[g]
        sims = unit @ unit[i]
        sims[i] = -2.0
        vals, idxs = torch.topk(sims, N_NEIGH)
        neigh_full[g] = [(symbols[int(j)], round(float(v), 4))
                         for v, j in zip(vals.tolist(), idxs.tolist())]
        true_set = {int(j) for j in idxs.tolist()}
        # same count of nearest neighbours, but in the drawn 3D layout
        d3 = np.linalg.norm(xy3 - xy3[i], axis=1)
        d3[i] = np.inf
        near3 = set(np.argsort(d3)[:N_NEIGH].tolist())
        retention[g] = round(len(true_set & near3) / N_NEIGH, 4)

    # ---- group cohesion against a size-matched permutation null
    print(f"\n=== group cohesion vs {N_PERM} random panels of the same size ===")
    nulls: dict[int, np.ndarray] = {}
    group_rows: list[dict] = []
    for grp in GROUPS:
        idxs = [idx_of[g] for g in grp["genes"]]
        size = len(idxs)
        observed = mean_pairwise(unit, idxs)
        if size not in nulls:
            nulls[size] = permutation_null(unit, size, N_PERM, rng)
        null = nulls[size]
        mu, sd = float(null.mean()), float(null.std())
        z = (observed - mu) / sd if sd > 1e-9 else 0.0
        # one-sided: how often a random panel is at least this tight
        p = float((null >= observed).sum() + 1) / (N_PERM + 1)

        in_group = 0
        total_nb = 0
        for g in grp["genes"]:
            for nb, _ in neigh_full[g]:
                total_nb += 1
                if group_of.get(nb) == grp["id"]:
                    in_group += 1
        # chance rate: other members of this group among all other genes
        chance = (size - 1) / (n_genes - 1)

        verdict = ("clusters" if p < 0.01 and z > 2.5 else
                   "weak" if p < 0.05 else "does not cluster")
        row = {
            "id": grp["id"], "label": grp["label"], "color": grp["color"],
            "why": grp["why"], "genes": grp["genes"], "n": size,
            "observed_cosine": round(observed, 4),
            "null_mean": round(mu, 4), "null_sd": round(sd, 4),
            "z": round(z, 2), "p_empirical": round(p, 5),
            "null_p95": round(float(np.quantile(null, 0.95)), 4),
            "in_group_neighbours": in_group, "neighbours_checked": total_nb,
            "in_group_rate": round(in_group / max(1, total_nb), 4),
            "chance_rate": round(chance, 6),
            "mean_3d_retention": round(float(np.mean([retention[g] for g in grp["genes"]])), 4),
            "verdict": verdict,
        }
        group_rows.append(row)
        print(f"  {grp['label']:<26} n={size}  cos {observed:+.4f}  "
              f"null {mu:+.4f}±{sd:.4f}  z {z:+6.2f}  p {p:.4f}  -> {verdict}")
        print(f"      own-group neighbours {in_group}/{total_nb} "
              f"(chance {chance * 100:.3f} %)   3D retention {row['mean_3d_retention'] * 100:.1f} %")

    # ---- the whole panels, same treatment
    print("\n=== whole panels ===")
    panel_rows: list[dict] = []
    for p in PANELS:
        idxs = [idx_of[g] for g in p["genes"]]
        size = len(idxs)
        observed = mean_pairwise(unit, idxs)
        if size not in nulls:
            nulls[size] = permutation_null(unit, size, N_PERM, rng)
        null = nulls[size]
        mu, sd = float(null.mean()), float(null.std())
        z = (observed - mu) / sd if sd > 1e-9 else 0.0
        pv = float((null >= observed).sum() + 1) / (N_PERM + 1)
        panel_rows.append({
            "id": p["id"], "label": p["label"], "color": p["color"], "n": size,
            "observed_cosine": round(observed, 4), "null_mean": round(mu, 4),
            "null_sd": round(sd, 4), "z": round(z, 2), "p_empirical": round(pv, 5),
        })
        print(f"  {p['label']:<26} n={size}  cos {observed:+.4f}  "
              f"null {mu:+.4f}±{sd:.4f}  z {z:+6.2f}  p {pv:.4f}")

    # ---- the closest pairs across the whole Finnish set, and the gene-level table
    gene_rows: list[dict] = []
    for p in PANELS:
        for g in p["genes"]:
            i = idx_of[g]
            gene_rows.append({
                "gene": g, "panel": p["id"], "group": group_of.get(g, ""),
                "xy2": [round(float(xy2[i][0]), 4), round(float(xy2[i][1]), 4)],
                "xy3": [round(float(xy3[i][0]), 4), round(float(xy3[i][1]), 4),
                        round(float(xy3[i][2]), 4)],
                "neighbours": [{"gene": nb, "cosine": c,
                                "finnish": nb in set(all_panel_genes)}
                               for nb, c in neigh_full[g][:8]],
                "retention_3d": retention[g],
            })

    finn_idxs = [idx_of[g] for g in all_panel_genes]
    sub = unit[finn_idxs]
    sim = (sub @ sub.T).numpy()
    pairs = []
    for a in range(len(finn_idxs)):
        for b in range(a + 1, len(finn_idxs)):
            pairs.append({"a": all_panel_genes[a], "b": all_panel_genes[b],
                          "cosine": round(float(sim[a, b]), 4),
                          "same_group": (group_of.get(all_panel_genes[a]) ==
                                         group_of.get(all_panel_genes[b]) !=
                                         None) and group_of.get(all_panel_genes[a]) is not None})
    pairs.sort(key=lambda d: -d["cosine"])
    print("\n=== tightest Finnish pairs ===")
    for pr in pairs[:10]:
        print(f"  {pr['a']:<9} {pr['b']:<9} {pr['cosine']:+.4f}"
              f"{'   [same group]' if pr['same_group'] else ''}")

    all_ret = float(np.mean(list(retention.values())))
    print(f"\nmean 3D neighbour retention over all {len(all_panel_genes)} Finnish genes: "
          f"{all_ret * 100:.1f} % of 20")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "n_genes": n_genes, "dims": int(unit.shape[1]), "n_perm": N_PERM,
        "n_neighbours": N_NEIGH, "rng_seed": RNG_SEED,
        "groups": group_rows, "panels": panel_rows, "genes": gene_rows,
        "top_pairs": pairs[:24],
        "mean_3d_retention_all": round(all_ret, 4),
    }, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
