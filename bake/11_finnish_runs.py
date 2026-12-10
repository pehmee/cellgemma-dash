# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""Every GPU run M6 (FinnGemma Lab) needs, recorded verbatim to disk.

The workload itself lives in bake/finn_jobs.py, which colab/finngemma_colab.ipynb
also imports, so a run recorded on the local RTX 5090 and the same run recorded on
a Colab A100 are the same computation under the same name. This file is only the
local runner: it drives the FastAPI server from server/app.py over HTTP.

Four things are being generated, and one of them is a measurement that decides
whether the fourth feature is allowed to claim anything:

  A  FOUNDER LoF        15 heritage genes, CRISPRi on k562, seed 11.
                        AGA / CSTB / TYK2 repeated at seed 12 (and AGA at 13) so
                        the founder-gene noise floor is measured on founder genes
                        rather than borrowed from the MYC controls.
  B  PROTECTIVE KO       8 FinnGen protective genes, CRISPRi on k562, seed 11.
  C  DRUG LIBRARY       10 curated compounds + DMSO vehicle on tahoe, seed 11.
                        Rescue (A x C) and mimicry (B x C) are scored offline from
                        these, so no combination costs a second run.
  D  PGx CONTRAST       the concatenated prompt `drug_text \\n Gene knockdown: ...`
                        that cellgemma-studio uses (finngemma_pgx.py:99-106). It is
                        NOT a trained prompt format, so the difference vector
                        LFC(drug+KO) - LFC(drug) is only a result if it is larger
                        than the same drug re-sampled at another seed. Hence
                        rapamycin at seeds 11/12/13, and SLCO1B1 at two seeds.

Only k562 and tahoe have baseline cells, so k562 (erythroleukemia) carries every
knockdown here, including lysosomal-storage and autoimmune genes. That is a real
limitation, not a detail, and the page says so where it bears on a result. Moving
to a bigger GPU does not change it: the other eleven datasets are missing baseline
cells in `controls_sample.json`, not compute.

Every run is written to disk the moment it lands: an earlier version of the
sibling controls script lost nine GPU minutes to a reporting bug.

Needs server/app.py on 127.0.0.1:8800.

Run:
    E:\\_dev\\_llm_tools\\brainscope\\.venv\\Scripts\\python.exe bake\\11_finnish_runs.py
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finn_jobs

API = "http://127.0.0.1:8800"
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "web" / "data" / "_finn_runs.json"


def post(path: str, payload: dict, timeout: int = 3600) -> dict:
    req = urllib.request.Request(
        API + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(path: str, timeout: int = 60) -> dict:
    with urllib.request.urlopen(API + path, timeout=timeout) as r:
        return json.loads(r.read())


def kg_sentence(gene: str) -> str:
    """The exact knowledge-graph sentence the server would use for this gene."""
    for r in get(f"/api/genes?q={gene}&limit=20")["results"]:
        if r["gene"].upper() == gene.upper():
            return r["sentence"]
    raise SystemExit(f"{gene} is not in the model's gene vocabulary")


def main() -> None:
    got: dict[str, dict] = {}
    if CACHE.exists():
        got = json.loads(CACHE.read_text(encoding="utf-8"))
        print(f"reusing {len(got)} cached runs\n", flush=True)

    jobs = finn_jobs.build_jobs(kg_sentence)
    todo = [j for j in jobs if j[0] not in got]
    print(f"{len(jobs)} runs total, {len(todo)} to generate "
          f"(~{len(todo) * 50 / 60:.0f} min at ~50 s each)\n", flush=True)

    for n, (name, body) in enumerate(todo, 1):
        print(f"[{n}/{len(todo)}] {name}", flush=True)
        t0 = time.perf_counter()
        try:
            got[name] = {"request": body, "result": post("/api/predict", body)}
        except Exception as e:
            print(f"    FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            continue
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(got, separators=(",", ":")), encoding="utf-8")
        d = got[name]["result"]
        print(f"    {time.perf_counter() - t0:.0f}s  up {d['n_up_unique']} down {d['n_down_unique']}"
              f"  placed {d['atlas']['n_moved_total']}  [saved {len(got)}]", flush=True)

    print(f"\n{len(got)} runs in {CACHE}  ({CACHE.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.exit(main())
