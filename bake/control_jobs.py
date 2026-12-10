# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""The GPU workload for two control experiments: a negative control and a wider floor.

Shared by `colab/controls_colab.ipynb` and any local runner, the same way
`bake/finn_jobs.py` is shared, so a run recorded on Colab and one recorded here
are the same computation under the same name.

A. A NEGATIVE CONTROL FOR K562. The page reports that MYC and TP53 knockdowns
   overlap each other about 1.8x less than two MYC runs do, and concludes the
   model separates them. That conclusion has no floor under it: nothing measures
   what the model returns for a knockdown that cannot mean anything at all. If
   silencing a gene K562 never transcribes still produces a MYC-shaped answer,
   then much of what the page calls a perturbation response is a cell-line
   signature, and the MYC-vs-TP53 margin is measured against the wrong baseline.

   The genes below are read from the model's own `controls_sample.json`: all six
   sit at exactly 0.0 expression in K562 control cell 0, where 12 019 of 18 238
   genes are silent. Three are olfactory receptors, which no blood cell
   transcribes; three are tissue-specific genes belonging to liver, retina and
   heart. Knocking down a gene that is already off is biologically empty, so
   whatever comes back is the model's prior, not biology.

B. A THICKER NOISE FLOOR. The published floor rests on one baseline cell and
   three seeds, which gives a range and calls it a floor. `controls_sample.json`
   ships 100 cells per dataset, so the floor can be a distribution instead:
   varying the cell changes the prompt far more than varying the seed does, and
   if cell-to-cell spread swamps seed-to-seed spread then every same-cell
   comparison on the page is quietly optimistic.

Cost: 30 generations at the 700-token budget, about 50 s each on an A100, so
roughly 25 minutes plus the one-off model load.

Nothing here is written from memory: the gene list was selected by reading the
expression vector, and the budget is the one the rest of the atlas uses.
"""

from __future__ import annotations

BUDGET = 700          # the budget every other run on the page uses

# Verified at 0.0 expression in k562 control cell 0 (bake-time check, 2026-12-10).
SILENT_OLFACTORY = ["OR4F5", "OR10K1", "OR6Y1"]
SILENT_TISSUE = ["ALB", "RHO", "MYH7"]        # liver, retina, cardiac muscle
NEGATIVE_CONTROLS = SILENT_OLFACTORY + SILENT_TISSUE

# The two knockdowns the page's sharpest claim is about.
FLOOR_GENES = ["MYC", "TP53"]
FLOOR_CELLS = [0, 1, 2]
FLOOR_SEEDS = [11, 12, 13]
NEGATIVE_SEEDS = [11, 12]


def ko(gene: str, cell: int, seed: int) -> tuple[str, dict]:
    return (f"ko:{gene.lower()}:c{cell}:s{seed}",
            {"dataset": "k562", "kind": "crispr", "genes": [gene],
             "cell_idx": cell, "max_new_tokens": BUDGET, "seed": seed})


def build_jobs() -> list[tuple[str, dict]]:
    """Every run the two experiments need, as (name, predict-body) pairs."""
    jobs: list[tuple[str, dict]] = []

    # A: six genes K562 does not express, two seeds each, on the same cell the
    #    published MYC and TP53 runs used so the comparison is like for like.
    for g in NEGATIVE_CONTROLS:
        for s in NEGATIVE_SEEDS:
            jobs.append(ko(g, 0, s))

    # B: MYC and TP53 across three cells and three seeds, which separates
    #    cell-to-cell spread from seed-to-seed spread.
    for g in FLOOR_GENES:
        for c in FLOOR_CELLS:
            for s in FLOOR_SEEDS:
                jobs.append(ko(g, c, s))

    seen = set()
    for name, _ in jobs:
        if name in seen:
            raise ValueError(f"duplicate job name {name}")
        seen.add(name)
    return jobs


if __name__ == "__main__":
    js = build_jobs()
    print(f"{len(js)} jobs, {BUDGET} tokens each")
    for name, body in js:
        print(f"  {name:<28} cell {body['cell_idx']}  seed {body['seed']}")
