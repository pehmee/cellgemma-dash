# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""Re-score the recorded runs' programmes without re-running the model.

WHY THIS EXISTS. `web/data/examples.json` holds five genuine runs. Two things in
it are primary data and must never be recomputed: `raw_output`, which is what the
model actually emitted, and `atlas.moved`, the per-gene LFC derived from it. The
`programs` block is not primary: it is a view over `moved` through the programme
definitions in `server/programs.py`.

So when a programme definition is corrected, the recorded runs still carry scores
computed under the old one, and the published page stops agreeing with the
published code. That happened when the cytoplasmic ribosome programme stopped
matching the S6 kinases and `RIGI` replaced the dead symbol `DDX58`: RIGI appears
in the panobinostat run, so its interferon score was stale by one gene.

This script rebuilds only the `programs` block, from the stored `moved` and the
current definitions. It needs no GPU and no generation. The gene pool per dataset
comes from the model's own `controls_sample.json`, read exactly as
`server/core.py:control_cell` reads it, so programme sizes match a live run.

Run:
    E:\\_dev\\_llm_tools\\brainscope\\.venv\\Scripts\\python.exe bake\\16_rescore_programs.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))
import programs as P  # noqa: E402  (needs the path above)

MODEL_ID = "google/cellgemma-e4b"
EX = ROOT / "web" / "data" / "examples.json"


def main() -> None:
    controls = json.loads(
        Path(hf_hub_download(MODEL_ID, "controls_sample.json")).read_text(encoding="utf-8"))

    doc = json.loads(EX.read_text(encoding="utf-8"))
    pools: dict[str, list[str]] = {}
    members: dict[str, dict] = {}
    changed = 0

    for run in doc["runs"]:
        res = run["result"]
        ds = res["dataset"]
        if ds not in members:
            if ds not in controls:
                sys.exit(f"{ds!r} has no baseline cells in controls_sample.json")
            pools[ds] = [g.upper() for g in controls[ds]["genes"]]
            members[ds] = P.membership(pools[ds])
        moved = {m["gene"]: m["lfc"] for m in res["atlas"]["moved"]}
        fresh = P.score(moved, members[ds])

        # Both engines now report these three alongside `moved`. Runs recorded
        # before they did carried a different payload shape from a live one, so
        # the page had to special-case them; they are derived from `moved` and
        # `raw_output`, which are untouched, so filling them in invents nothing.
        toks = res.get("raw_output", "").split()
        listed_up = {t[1:].upper() for t in toks if t.startswith("+")}
        listed_down = {t[1:].upper() for t in toks if t.startswith("-")}
        up_only = listed_up - listed_down
        counts = {
            "n_lfc_up": sum(1 for v in moved.values() if v > 0),
            "n_lfc_down": sum(1 for v in moved.values() if v < 0),
            "n_listed_up_not_up": sum(1 for g, v in moved.items()
                                      if g in up_only and v <= 0),
        }
        if any(res["atlas"].get(k) != v for k, v in counts.items()):
            changed += 1
            print(f"  {run['id']:<22} atlas counts -> {counts}")
        res["atlas"].update(counts)

        before = {r["program"]: (r["n_moved"], r["program_size"]) for r in res["programs"]}
        after = {r["program"]: (r["n_moved"], r["program_size"]) for r in fresh}
        for name in sorted(set(before) | set(after)):
            if before.get(name) != after.get(name):
                changed += 1
                print(f"  {run['id']:<22} {name}")
                print(f"{'':26}was {before.get(name, '(absent)')}  now {after.get(name, '(absent)')}")
        res["programs"] = fresh

    if not changed:
        print("no programme score changed; examples.json left as it was")
        return

    # Same compact form bake/08_example_runs.py writes, so the diff is the scores.
    EX.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    print(f"\nrewrote the programs block of {EX.name} ({changed} changed rows)")
    print("raw_output and atlas.moved were not touched: they are the primary record.")


if __name__ == "__main__":
    main()
