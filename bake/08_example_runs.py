# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""Record real predictions so the Space has something true to show instantly.

The Space gets live ZeroGPU inference, but a cold GPU queue should not be the
first thing a visitor meets, and a demo that fabricates its examples is worse
than no demo. So these are genuine runs against the local RTX 5090, stored
verbatim with their seeds, and the page says which they are.

Needs the API from server/app.py running on 127.0.0.1:8800.

Run:
    E:\\_dev\\_llm_tools\\brainscope\\.venv\\Scripts\\python.exe bake\\08_example_runs.py
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "http://127.0.0.1:8800"
OUT = Path(__file__).resolve().parent.parent / "web" / "data" / "examples.json"

RUNS = [
    {
        "id": "myc-k562",
        "title": "MYC knockdown, K562",
        "claim": "MYC drives ribosome biogenesis, and K562 is an erythroleukemia line: "
                 "losing MYC should collapse the nucleolar programme and push the cells erythroid.",
        "body": {"dataset": "k562", "kind": "crispr", "genes": ["MYC"],
                 "cell_idx": 0, "max_new_tokens": 700, "seed": 11},
    },
    {
        "id": "tp53-k562",
        "title": "TP53 knockdown, K562",
        "claim": "K562 carries no functional TP53, so there is no p53 programme to remove. The "
                 "model answers confidently anyway, and its answer overlaps its MYC answer "
                 "(Jaccard 0.29) at about the run-to-run noise floor, and its top programme "
                 "comes back as MYC targets. This is the clearest limitation on this page: "
                 "these two knockdowns are not told apart.",
        "body": {"dataset": "k562", "kind": "crispr", "genes": ["TP53"],
                 "cell_idx": 0, "max_new_tokens": 700, "seed": 11},
    },
    {
        "id": "hspa5-k562",
        "title": "HSPA5 (BiP) knockdown, K562",
        "claim": "HSPA5 is the master ER chaperone, so removing it should trigger the unfolded "
                 "protein response. It does: the UPR comes back upward and perfectly coherent "
                 "(+0.23, 3 of 14 genes, all the same direction), though not as the "
                 "top-ranked programme.",
        "body": {"dataset": "k562", "kind": "crispr", "genes": ["HSPA5"],
                 "cell_idx": 0, "max_new_tokens": 700, "seed": 11},
    },
    {
        "id": "panobinostat-tahoe",
        "title": "Panobinostat 0.5 uM, Tahoe",
        "claim": "A pan-HDAC inhibitor, the archetypal epigenetic perturbation in these screens.",
        "body": {"dataset": "tahoe", "kind": "drug", "drug_name": "Panobinostat",
                 "smiles": "CC1=CC2=C(C=C1)NC=C2CCNCC3=CC=C(C=C3)/C=C/C(=O)NO",
                 "concentration": "0.5 uM", "cell_idx": 0, "max_new_tokens": 700, "seed": 11},
    },
    {
        "id": "vehicle-tahoe",
        "title": "DMSO vehicle, Tahoe",
        "claim": "The negative control, and the reason the Panobinostat result can be believed. "
                 "The vehicle still produces an answer, but a thin one: three or four genes per "
                 "programme and nothing past +0.25. More to the point it shares almost nothing "
                 "with the drug run from the same cell and seed (Jaccard 0.04), against 0.45 "
                 "when the same perturbation is merely re-sampled.",
        "body": {"dataset": "tahoe", "kind": "drug", "drug_name": "DMSO",
                 "smiles": "CS(=O)C", "concentration": "0.1 %",
                 "cell_idx": 0, "max_new_tokens": 700, "seed": 11},
    },
]


def post(path: str, payload: dict, timeout: int = 1800) -> dict:
    req = urllib.request.Request(
        API + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main() -> None:
    out = []
    for run in RUNS:
        print(f"-> {run['title']}", flush=True)
        t0 = time.perf_counter()
        try:
            d = post("/api/predict", run["body"])
        except urllib.error.HTTPError as e:
            print(f"   FAILED {e.code}: {e.read()[:300]!r}")
            continue
        except Exception as e:
            print(f"   FAILED {type(e).__name__}: {e}")
            continue
        top = d.get("programs", [])[:1]
        print(f"   {time.perf_counter() - t0:.0f}s  up {d['n_up_unique']} down {d['n_down_unique']}"
              f"  top programme: {top[0]['program'] + ' ' + format(top[0]['mean_lfc'], '+.3f') if top else 'none'}",
              flush=True)
        out.append({
            "id": run["id"], "title": run["title"], "claim": run["claim"],
            "request": run["body"], "result": d,
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"runs": out}, separators=(",", ":")), encoding="utf-8")
    print(f"\nwrote {OUT}  ({OUT.stat().st_size / 1e6:.2f} MB)  {len(out)} runs")


if __name__ == "__main__":
    main()
