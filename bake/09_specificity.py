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

Run:
    E:\\_dev\\_llm_tools\\brainscope\\.venv\\Scripts\\python.exe bake\\09_specificity.py
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "web" / "data" / "examples.json"


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def main() -> None:
    runs = json.loads(EX.read_text(encoding="utf-8"))["runs"]
    print(f"{len(runs)} recorded runs\n")

    sets: dict[str, dict] = {}
    for r in runs:
        moved = r["result"]["atlas"]["moved"]
        up = {m["gene"] for m in moved if m["lfc"] > 0}
        down = {m["gene"] for m in moved if m["lfc"] < 0}
        lfc = {m["gene"]: m["lfc"] for m in moved}
        sets[r["id"]] = {"up": up, "down": down, "lfc": lfc,
                         "ds": r["request"]["dataset"], "title": r["title"]}
        print(f"  {r['id']:<22} {len(up):>4} up  {len(down):>4} down   ({r['request']['dataset']})")

    print(f"\n{'pair':<46}{'up J':>8}{'down J':>8}{'LFC r':>8}  same dataset")
    print("-" * 86)
    for a, b in combinations(sets, 2):
        A, B = sets[a], sets[b]
        shared = set(A["lfc"]) & set(B["lfc"])
        if len(shared) > 2:
            xs = [A["lfc"][g] for g in shared]
            ys = [B["lfc"][g] for g in shared]
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            dx = sum((x - mx) ** 2 for x in xs) ** 0.5
            dy = sum((y - my) ** 2 for y in ys) ** 0.5
            r = num / (dx * dy) if dx and dy else float("nan")
        else:
            r = float("nan")
        same = "yes" if A["ds"] == B["ds"] else "no"
        print(f"{a + ' vs ' + b:<46}{jaccard(A['up'], B['up']):>8.3f}"
              f"{jaccard(A['down'], B['down']):>8.3f}{r:>8.3f}  {same}")

    # Persist the pairwise table so the page can show it instead of claiming
    # specificity it has not demonstrated.
    pairs = []
    for a, b in combinations(sets, 2):
        A, B = sets[a], sets[b]
        shared = set(A["lfc"]) & set(B["lfc"])
        r = float("nan")
        if len(shared) > 2:
            xs = [A["lfc"][g] for g in shared]
            ys = [B["lfc"][g] for g in shared]
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            dx = sum((x - mx) ** 2 for x in xs) ** 0.5
            dy = sum((y - my) ** 2 for y in ys) ** 0.5
            r = num / (dx * dy) if dx and dy else float("nan")
        pairs.append({
            "a": a, "b": b, "a_title": A["title"], "b_title": B["title"],
            "same_dataset": A["ds"] == B["ds"],
            "jaccard_up": round(jaccard(A["up"], B["up"]), 4),
            "jaccard_down": round(jaccard(A["down"], B["down"]), 4),
            "shared_genes": len(shared),
            "lfc_r": None if r != r else round(r, 4),
        })
    out = ROOT / "web" / "data" / "specificity.json"
    out.write_text(json.dumps({"pairs": pairs}, separators=(",", ":")), encoding="utf-8")
    print(f"\nwrote {out}")

    # The sharpest question: does the vehicle control look like the real drug?
    if "vehicle-tahoe" in sets and "panobinostat-tahoe" in sets:
        v, p = sets["vehicle-tahoe"], sets["panobinostat-tahoe"]
        only_drug_up = p["up"] - v["up"]
        only_drug_down = p["down"] - v["down"]
        print(f"\nPanobinostat vs its own DMSO vehicle, same dataset and seed:")
        print(f"  up genes unique to the drug  : {len(only_drug_up)} of {len(p['up'])}")
        print(f"  down genes unique to the drug: {len(only_drug_down)} of {len(p['down'])}")
        flipped = [g for g in (set(v["lfc"]) & set(p["lfc"]))
                   if v["lfc"][g] * p["lfc"][g] < 0]
        print(f"  genes that changed direction : {len(flipped)}")
        print(f"  examples unique to the drug  : {sorted(only_drug_up)[:10]}")


if __name__ == "__main__":
    main()
