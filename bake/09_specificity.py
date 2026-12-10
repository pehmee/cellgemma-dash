# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""Is the model answering the perturbation, or answering the prompt shape?

The DMSO vehicle control came back with a confident-looking programme shift, and
every run returned ~174 up and ~174 down genes. The second is explained — the
gene count is set by max_new_tokens, not by biology — but the first is not, and a
tool that presents a generic answer as a perturbation response would be useless.

So: compare the recorded runs against each other. If two unrelated perturbations
produce near-identical gene lists, the per-run readout is mostly generic and the
page must say so. If they diverge, the signal is real and the DMSO result is just
what the model thinks an unperturbed cell drifts toward.

COMPARE RESIDUALS, NOT LFC. A run's LFC is `mean shift + residual`: the Stage 2
decoder predicts a residual from the model's own mean-global prediction, and
`control_cell` adds the dataset's mean-global shift underneath it. That shift is
identical in every run on the same dataset and cell, so correlating LFC across
two such runs correlates a shared constant along with the predictions and reports
similarity that neither run earned. Measured here, it is not a small effect:
panobinostat against its own vehicle goes from r = 0.588 on LFC to 0.164 on
residuals, and two unrelated knockdowns go from about 0 to about -0.38.

Both are written out. The residual numbers are the ones that answer the question,
the LFC numbers are kept so the size of the artefact stays visible.

Needs `web/data/_baseline_shift.json` from `bake/14_baseline_shift.py` (no GPU,
seconds). Run that first.

Run:
    E:\\_dev\\_llm_tools\\brainscope\\.venv\\Scripts\\python.exe bake\\09_specificity.py
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "web" / "data" / "examples.json"
SHIFT = ROOT / "web" / "data" / "_baseline_shift.json"


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def pearson(xs: list[float], ys: list[float]) -> float:
    """Correlation over paired values; nan when there is nothing to correlate."""
    if len(xs) < 3:
        return float("nan")
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy = sum((y - my) ** 2 for y in ys) ** 0.5
    return num / (dx * dy) if dx and dy else float("nan")


def main() -> None:
    if not SHIFT.exists():
        sys.exit(f"missing {SHIFT.name}: run bake/14_baseline_shift.py first "
                 "(no GPU, a few seconds). Without it the comparisons below would "
                 "carry each dataset's mean-global shift as shared signal.")
    shift_doc = json.loads(SHIFT.read_text(encoding="utf-8"))
    shifts = shift_doc["shift"]

    runs = json.loads(EX.read_text(encoding="utf-8"))["runs"]
    print(f"{len(runs)} recorded runs, shift from cell {shift_doc['cell_idx']}\n")

    sets: dict[str, dict] = {}
    for r in runs:
        moved = r["result"]["atlas"]["moved"]
        ds = r["request"]["dataset"]
        sh = shifts.get(ds, {})
        lfc = {m["gene"]: m["lfc"] for m in moved}
        # The model's own contribution, with the dataset's mean-global shift removed.
        res = {g: v - sh.get(g, 0.0) for g, v in lfc.items()}
        sets[r["id"]] = {
            "ds": ds, "title": r["title"], "lfc": lfc, "res": res,
            "up": {g for g, v in res.items() if v > 0},
            "down": {g for g, v in res.items() if v < 0},
            "up_lfc": {g for g, v in lfc.items() if v > 0},
            "down_lfc": {g for g, v in lfc.items() if v < 0},
            "n_no_shift": sum(1 for g in lfc if g not in sh),
        }
        s = sets[r["id"]]
        print(f"  {r['id']:<22} {len(s['up']):>4} up  {len(s['down']):>4} down  "
              f"(residual; on LFC {len(s['up_lfc'])}/{len(s['down_lfc'])})   {ds}"
              + (f"  [{s['n_no_shift']} genes had no shift value]" if s["n_no_shift"] else ""))

    print(f"\n{'pair':<40}{'up J':>14}{'down J':>14}{'r':>16}  same ds")
    print(f"{'':40}{'res / lfc':>14}{'res / lfc':>14}{'res / lfc':>16}")
    print("-" * 86)
    for a, b in combinations(sets, 2):
        A, B = sets[a], sets[b]
        shared = sorted(set(A["res"]) & set(B["res"]))
        rr = pearson([A["res"][g] for g in shared], [B["res"][g] for g in shared])
        rl = pearson([A["lfc"][g] for g in shared], [B["lfc"][g] for g in shared])
        ju = f"{jaccard(A['up'], B['up']):.3f} / {jaccard(A['up_lfc'], B['up_lfc']):.3f}"
        jd = f"{jaccard(A['down'], B['down']):.3f} / {jaccard(A['down_lfc'], B['down_lfc']):.3f}"
        print(f"{a + ' vs ' + b:<40}{ju:>14}{jd:>14}{f'{rr:.3f} / {rl:.3f}':>16}"
              f"  {'yes' if A['ds'] == B['ds'] else 'no'}")

    # Persist the pairwise table so the page can show it instead of claiming
    # specificity it has not demonstrated.
    def num(x: float) -> float | None:
        return None if x != x else round(x, 4)

    pairs = []
    for a, b in combinations(sets, 2):
        A, B = sets[a], sets[b]
        shared = sorted(set(A["res"]) & set(B["res"]))
        pairs.append({
            "a": a, "b": b, "a_title": A["title"], "b_title": B["title"],
            "same_dataset": A["ds"] == B["ds"],
            "shared_genes": len(shared),
            # Residual-based: the comparison that answers the question. These keep
            # the plain names because they are the ones the page should show.
            "jaccard_up": round(jaccard(A["up"], B["up"]), 4),
            "jaccard_down": round(jaccard(A["down"], B["down"]), 4),
            "lfc_r": num(pearson([A["res"][g] for g in shared],
                                 [B["res"][g] for g in shared])),
            # LFC-based: what the same comparison gave before the shift was removed,
            # kept so the artefact's size stays auditable rather than just corrected.
            "raw_jaccard_up": round(jaccard(A["up_lfc"], B["up_lfc"]), 4),
            "raw_jaccard_down": round(jaccard(A["down_lfc"], B["down_lfc"]), 4),
            "raw_lfc_r": num(pearson([A["lfc"][g] for g in shared],
                                     [B["lfc"][g] for g in shared])),
        })
    out = ROOT / "web" / "data" / "specificity.json"
    out.write_text(json.dumps({"basis": "residual", "cell_idx": shift_doc["cell_idx"],
                               "pairs": pairs}, separators=(",", ":")), encoding="utf-8")
    print(f"\nwrote {out}")

    # The sharpest question: does the vehicle control look like the real drug?
    if "vehicle-tahoe" in sets and "panobinostat-tahoe" in sets:
        v, p = sets["vehicle-tahoe"], sets["panobinostat-tahoe"]
        only_drug_up = p["up"] - v["up"]
        only_drug_down = p["down"] - v["down"]
        print(f"\nPanobinostat vs its own DMSO vehicle, same dataset and seed:")
        print(f"  up genes unique to the drug  : {len(only_drug_up)} of {len(p['up'])}")
        print(f"  down genes unique to the drug: {len(only_drug_down)} of {len(p['down'])}")
        flipped = [g for g in (set(v["res"]) & set(p["res"]))
                   if v["res"][g] * p["res"][g] < 0]
        print(f"  genes that changed direction : {len(flipped)}")
        print(f"  examples unique to the drug  : {sorted(only_drug_up)[:10]}")


if __name__ == "__main__":
    main()
