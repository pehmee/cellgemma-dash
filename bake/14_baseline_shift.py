# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""The mean-global baseline shift per dataset and cell, so differences are exact.

WHY THIS EXISTS. A run reports LFC only for the genes the model named. For every
other gene the Stage 2 residual is zero, so its true LFC is not zero either — it is
`baseline - control` = `max(0, ctrl + mean_delta_global) - ctrl`, the dataset's
mean-global shift for that cell. It is the same in every run on the same dataset
and cell, so it cancels when a gene is named in BOTH runs being compared.

It does not cancel when a gene is named in only one of them. Treating the other
run's value as zero there quietly adds that gene's shift to the difference. This
script computes the shift so `bake/13_finnish_analysis.py` can subtract it and the
difference vectors are exact rather than nearly right.

Needs no GPU and no generation: `controls_sample.json` and each decoder's
`mean_delta_global.json` are small files already in the Hugging Face cache, and the
arithmetic is the same as server/core.py's `control_cell`.

Run:
    E:\\_dev\\_llm_tools\\brainscope\\.venv\\Scripts\\python.exe bake\\14_baseline_shift.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download

MODEL_ID = "google/cellgemma-e4b"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web" / "data" / "_baseline_shift.json"

DATASETS = ["k562", "tahoe"]   # the only two with baseline cells
CELL = 0


def hf_json(name: str) -> dict:
    return json.loads(Path(hf_hub_download(MODEL_ID, name)).read_text(encoding="utf-8"))


def main() -> None:
    controls = hf_json("controls_sample.json")
    out: dict[str, dict[str, float]] = {}

    for ds in DATASETS:
        if ds not in controls:
            print(f"{ds}: no baseline cells shipped, skipped")
            continue
        means = {k.upper(): float(v) for k, v in
                 hf_json(f"decoders/{ds}/mean_delta_global.json").items()}
        c = controls[ds]
        genes = [g.upper() for g in c["genes"]]
        ctrl = np.array(c["cells"][CELL]["expression"], dtype=np.float32)
        shift_arr = np.array([means.get(g, 0.0) for g in genes], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl + shift_arr)
        shift = baseline - ctrl                      # exactly core.py's arithmetic

        nz = shift[np.abs(shift) > 1e-9]
        print(f"{ds}: {len(genes)} genes, cell {CELL}")
        print(f"   shift nonzero for {len(nz)} ({len(nz) / len(genes) * 100:.1f} %)")
        if len(nz):
            print(f"   |shift|  mean {np.abs(nz).mean():.4f}  median {np.median(np.abs(nz)):.4f}"
                  f"  p95 {np.quantile(np.abs(nz), 0.95):.4f}  max {np.abs(nz).max():.4f}")
        print(f"   L2 norm of the whole shift vector: {np.linalg.norm(shift):.4f}")
        out[ds] = {g: round(float(s), 6) for g, s in zip(genes, shift)
                   if abs(float(s)) > 1e-9}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"cell_idx": CELL, "shift": out}, separators=(",", ":")),
                   encoding="utf-8")
    print(f"\nwrote {OUT}  ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
