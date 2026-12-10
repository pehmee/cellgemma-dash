# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""Two controls that decide whether the specificity claim survives.

A: NOISE FLOOR. Generation is sampled at temperature 0.7, so every recorded run
   is one draw. "140 of 152 up genes are unique to the drug" is only evidence if
   the SAME perturbation at a different seed overlaps itself much more than two
   different perturbations overlap each other. Re-run three perturbations at a
   second seed and measure self-overlap. If self-overlap is also ~0.05, the
   specificity result is sampling noise and the page must not claim it.

B: TRUNCATION. The decoder takes `rank`, `len(up)` and `len(down)` as features.
   Capping generation at 700 tokens changes all three, so a truncated run is not
   the same computation as a complete one. Run once with a budget large enough
   for the model to stop on its own, and compare.

Needs the API from server/app.py running on 127.0.0.1:8800.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "http://127.0.0.1:8800"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web" / "data" / "controls.json"

MYC = {"dataset": "k562", "kind": "crispr", "genes": ["MYC"], "cell_idx": 0}
PANO = {"dataset": "tahoe", "kind": "drug", "drug_name": "Panobinostat",
        "smiles": "CC1=CC2=C(C=C1)NC=C2CCNCC3=CC=C(C=C3)/C=C/C(=O)NO",
        "concentration": "0.5 uM", "cell_idx": 0}
DMSO = {"dataset": "tahoe", "kind": "drug", "drug_name": "DMSO",
        "smiles": "CS(=O)C", "concentration": "0.1 %", "cell_idx": 0}

JOBS = [
    ("myc-s12", {**MYC, "max_new_tokens": 700, "seed": 12}),
    ("pano-s12", {**PANO, "max_new_tokens": 700, "seed": 12}),
    ("dmso-s12", {**DMSO, "max_new_tokens": 700, "seed": 12}),
    ("myc-s13", {**MYC, "max_new_tokens": 700, "seed": 13}),
    # B: let the model stop by itself.
    ("myc-full", {**MYC, "max_new_tokens": 6000, "seed": 11}),
]


def post(path: str, payload: dict, timeout: int = 3600) -> dict:
    req = urllib.request.Request(
        API + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


SHIFT = ROOT / "web" / "data" / "_baseline_shift.json"
_shifts: dict | None = None


def sets_of(d: dict) -> tuple[set, set, dict]:
    """Split a run into up/down on the RESIDUAL, not on LFC.

    LFC is `mean shift + residual`, and the shift is the same in every run on this
    dataset and cell. Splitting on LFC therefore gives every run a shared slice of
    sign pattern, which inflates the overlap between unrelated runs and so raises
    the noise floor this script exists to measure. `bake/09_specificity.py` is
    measured the same way, and the two numbers are compared on the page.
    """
    global _shifts
    if _shifts is None:
        if not SHIFT.exists():
            sys.exit(f"missing {SHIFT.name}: run bake/14_baseline_shift.py first.")
        _shifts = json.loads(SHIFT.read_text(encoding="utf-8"))["shift"]
    sh = _shifts.get(d["dataset"], {})
    res = {m["gene"]: m["lfc"] - sh.get(m["gene"], 0.0) for m in d["atlas"]["moved"]}
    return ({g for g, v in res.items() if v > 0},
            {g for g, v in res.items() if v < 0},
            res)


def jac(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


CACHE = ROOT / "web" / "data" / "_control_runs.json"


def main() -> None:
    # Each run costs real GPU minutes, so results are written to disk as they
    # land. An earlier version held them in memory and a bug in the reporting
    # threw away nine minutes of generation.
    got: dict[str, dict] = {}
    if CACHE.exists():
        got = json.loads(CACHE.read_text(encoding="utf-8"))
        print(f"reusing {len(got)} cached runs: {', '.join(got)}\n", flush=True)

    for name, body in JOBS:
        if name in got:
            continue
        print(f"-> {name}  (budget {body['max_new_tokens']}, seed {body['seed']})", flush=True)
        t0 = time.perf_counter()
        try:
            got[name] = post("/api/predict", body)
        except Exception as e:
            print(f"   FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            continue
        CACHE.write_text(json.dumps(got, separators=(",", ":")), encoding="utf-8")
        d = got[name]
        print(f"   {time.perf_counter() - t0:.0f}s  up {d['n_up_unique']} down {d['n_down_unique']}"
              f"  gen {d['generate_seconds']}s  [saved]", flush=True)

    # Pull the seed-11 originals back out of the recorded examples.
    ex = {r["id"]: r["result"]
          for r in json.loads((ROOT / "web" / "data" / "examples.json").read_text(encoding="utf-8"))["runs"]}
    base = {"myc-s11": ex.get("myc-k562"), "pano-s11": ex.get("panobinostat-tahoe"),
            "dmso-s11": ex.get("vehicle-tahoe"), "tp53-s11": ex.get("tp53-k562")}
    allr = {k: v for k, v in {**base, **got}.items() if v}

    print("\n=== A. NOISE FLOOR ===")
    print("Same perturbation, different seed  (this is the ceiling any claim must beat)")
    rows = []

    def show(a: str, b: str, tag: str) -> None:
        if a not in allr or b not in allr:
            return
        ua, da, _ = sets_of(allr[a])
        ub, db, _ = sets_of(allr[b])
        rows.append({"a": a, "b": b, "kind": tag,
                     "jaccard_up": round(jac(ua, ub), 4),
                     "jaccard_down": round(jac(da, db), 4)})
        print(f"  {a:<12} vs {b:<12}  up J {jac(ua, ub):.3f}   down J {jac(da, db):.3f}   [{tag}]")

    show("myc-s11", "myc-s12", "same perturbation")
    show("myc-s11", "myc-s13", "same perturbation")
    show("myc-s12", "myc-s13", "same perturbation")
    show("pano-s11", "pano-s12", "same perturbation")
    show("dmso-s11", "dmso-s12", "same perturbation")
    print("\nDifferent perturbations  (must be clearly BELOW the rows above to mean anything)")
    show("pano-s11", "dmso-s11", "drug vs vehicle")
    show("pano-s12", "dmso-s12", "drug vs vehicle")
    # All three seeds of MYC against the one TP53 run, not just the matching seed.
    # Two prompts this similar drawn at the SAME seed share sampling noise on top
    # of whatever biology they share, and it shows: the matched pair is the most
    # similar of the three (0.216, against 0.162 and 0.100). Reporting only that
    # pair understated how far apart the model puts the two knockdowns.
    show("myc-s11", "tp53-s11", "two knockdowns")
    show("myc-s12", "tp53-s11", "two knockdowns")
    show("myc-s13", "tp53-s11", "two knockdowns")

    print("\n=== B. TRUNCATION ===")
    if "myc-full" in got and "myc-s11" in allr:
        f, t = got["myc-full"], allr["myc-s11"]
        uf, df, lf = sets_of(f)
        ut, dt, lt = sets_of(t)
        # n_*_unique counts everything generated; the `moved` list the page draws
        # is capped server-side, so report both or the comparison is misleading.
        print(f"  700-token budget : {t['n_up_unique']:>5} up, {t['n_down_unique']:>5} down generated,"
              f" gen {t['generate_seconds']}s")
        print(f"  6000-token budget: {f['n_up_unique']:>5} up, {f['n_down_unique']:>5} down generated,"
              f" gen {f['generate_seconds']}s")
        print(f"  the model did not stop on its own at either budget, so every run is truncated;")
        print(f"  len(up) and len(down) are decoder inputs, so the budget is part of the method.")
        print(f"  overlap of the drawn sets: up J {jac(uf, ut):.3f}   down J {jac(df, dt):.3f}")
        print("\n  top programmes, 700 vs 6000:")
        for lbl, r in (("700 ", t), ("6000", f)):
            print(f"    {lbl}: " + "; ".join(
                f"{p['program']} {p['mean_lfc']:+.3f}" for p in r["programs"][:3]))

    OUT.write_text(json.dumps({"noise": rows}, separators=(",", ":")), encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
