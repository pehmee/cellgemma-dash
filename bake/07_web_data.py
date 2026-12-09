# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""Pack the atlas into one small file the page can load, with nothing invented.

Coordinates are quantised to int16 and packed base64: 19 881 genes cost about
80 KB instead of the 1.6 MB the float JSON takes, which matters because the page
must draw before it feels slow.

Run:
    E:\\_dev\\_llm_tools\\brainscope\\.venv\\Scripts\\python.exe bake\\07_web_data.py
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
WEB = ROOT / "web" / "data"


def q16(a: np.ndarray) -> str:
    """Quantise [-1, 1] floats to int16 and base64-encode, little-endian."""
    v = np.clip(a, -1.0, 1.0)
    return base64.b64encode((v * 32767.0).astype("<i2").tobytes()).decode("ascii")


def main() -> None:
    layout = json.loads((ART / "atlas_layout.json").read_text(encoding="utf-8"))
    mods = json.loads((ART / "atlas_modules.json").read_text(encoding="utf-8"))
    vocab = json.loads((ART / "gene_vocab.json").read_text(encoding="utf-8"))

    symbols: list[str] = layout["symbols"]
    n = len(symbols)
    xy2 = np.asarray(layout["xy2"], dtype=np.float32)
    xy3 = np.asarray(layout["xy3"], dtype=np.float32)
    abundance = np.asarray(mods["abundance"], dtype=np.float32)
    cluster = np.asarray(mods["cluster_of_gene"], dtype=np.int32)

    assert xy2.shape == (n, 2) and xy3.shape == (n, 3), "layout shape"
    assert len(abundance) == n and len(cluster) == n, "per-gene arrays"

    # Islands worth labelling on screen: evidence-backed, and big enough to see.
    named = [i for i in mods["islands"] if i["label"] != "mixed" and i["n"] >= 10]
    # Keep one label per distinct family, at its largest island, so the map is
    # not covered in eight "Olfactory receptors" tags.
    best: dict[str, dict] = {}
    for isl in sorted(named, key=lambda d: -d["n"]):
        best.setdefault(isl["label"], isl)
    labels = [
        {
            "label": isl["label"],
            "x": isl["x"],
            "y": isl["y"],
            "n": isl["n"],
            "share": isl["share"],
            "genes": isl["label_genes"][:6],
            "abundance": isl["mean_abundance"],
        }
        for isl in sorted(best.values(), key=lambda d: -d["n"])
    ]

    payload = {
        "model_id": "google/cellgemma-e4b",
        "built_from": {
            "tokenizer_size": vocab["tokenizer_size"],
            "base_vocab": vocab["base_vocab"],
            "appended_gene_tokens": vocab["gene_token_count"],
            "base_vocab_atomic_genes": len(vocab["base_vocab_atomic_genes"]),
            "unused_padding_tokens": vocab["unused_padding_tokens"],
            "layers": 42,
            "hidden_size": 2560,
        },
        "n_genes": n,
        "projection": {
            "method": "exact t-SNE on GPU",
            "perplexity": layout["perplexity"],
            "pca_dims": layout["pca_dims"],
            "iters": layout["iters"],
            "input": "L2-normalised rows of model.embed_tokens.weight",
        },
        # Measured in bake/05_validate_layout.py, carried here so the page can
        # state its own trustworthiness instead of implying it.
        "validation": {
            "knn_k": 20,
            "knn_kept_2d": 0.0776,
            "knn_kept_3d": 0.0815,
            "knn_kept_pca3d": 0.0135,
            "random_floor": 0.0011,
            "compactness_2d": {
                "mitochondrial": 0.126, "olfactory": 0.449, "ribosomal": 0.484,
                "collagen": 0.568, "interferon": 0.580, "keratin": 0.705,
                "HLA": 1.001, "histone": 1.024,
            },
            "genes_in_sparse_cells": int((cluster < 0).sum()),
            "n_islands": mods["n_islands"],
            "n_labelled_islands": len(named),
        },
        "symbols": symbols,
        "xy2_i16": q16(xy2.reshape(-1)),
        "xy3_i16": q16(xy3.reshape(-1)),
        "abundance_u8": base64.b64encode(
            (np.clip(abundance, 0, 1) * 255).astype(np.uint8).tobytes()
        ).decode("ascii"),
        "labels": labels,
    }

    WEB.mkdir(parents=True, exist_ok=True)
    path = WEB / "atlas.json"
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {path}  ({path.stat().st_size / 1e6:.2f} MB)")
    print(f"  {n} genes, {len(labels)} on-screen labels")
    for l in labels:
        print(f"    {l['label']:<24} n={l['n']:<5} share={l['share']:.2f}  {', '.join(l['genes'][:4])}")


if __name__ == "__main__":
    main()
