# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee
# Portions derived from the google/cellgemma-e4b model card example code
# (Copyright Google LLC, Apache-2.0) and modified. See NOTICE.

"""CellGemma Stage 1 + Stage 2 for the Space, on ZeroGPU.

Faithful to the model card's published example. Two details that are easy to get
wrong, and are deliberate here:

  * `task_oh` is hardcoded to index 7 ("mean_global residual task") for EVERY
    decoder. It is not a per-dataset index.
  * `parse_genes` does NOT de-duplicate, because `rank` and `len(up)` are decoder
    inputs, so de-duping would change the predicted fold changes.

ZeroGPU gives a GPU only for the duration of a decorated call, so the weights are
fetched to local disk at startup (no time limit there) and only the load-to-GPU
and generation happen inside the GPU window.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

MODEL_ID = "google/cellgemma-e4b"
ASSETS = Path(__file__).resolve().parent / "assets"

# The model does not emit a stop token on its own: a 6000-token budget was
# measured to produce 979 up / 1247 down genes and take 7.4 minutes, and it was
# still going. So every run is truncated, and the budget is part of the method
# rather than a detail -- `rank`, `len(up)` and `len(down)` are decoder inputs,
# so changing it changes the predicted fold changes. 700 is what the recorded
# runs used, and it is also what fits inside a ZeroGPU time window.
DEFAULT_MAX_NEW = 700
MAX_MAX_NEW = 1200
# One name, so the value the result reports is the value generate() actually used.
TEMPERATURE = 0.7

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

# Decoders exist for all of these; baseline cells ship for only the first two,
# and without a baseline cell there is no Source: list and so no prompt.
DATASETS: dict[str, dict[str, Any]] = {
    "k562": {"name": "Replogle K562", "kind": "crispr", "runnable": True,
             "note": "CRISPRi, chronic myeloid leukemia"},
    "tahoe": {"name": "Tahoe-100M", "kind": "drug", "runnable": True,
              "note": "cancer cell lines, many drugs and doses"},
    "sciplex": {"name": "SciPlex 3", "kind": "drug", "runnable": False, "note": "decoder only"},
    "emeraldbay": {"name": "EmeraldBay", "kind": "drug", "runnable": False, "note": "decoder only"},
    "l1000": {"name": "LINCS L1000", "kind": "drug", "runnable": False, "note": "decoder only, bulk"},
    "hepg2": {"name": "Replogle HepG2", "kind": "crispr", "runnable": False, "note": "decoder only"},
    "jurkat": {"name": "Replogle Jurkat", "kind": "crispr", "runnable": False, "note": "decoder only"},
    "rpe1": {"name": "Replogle RPE1", "kind": "crispr", "runnable": False, "note": "decoder only"},
    "norman": {"name": "Norman combinatorial", "kind": "crispr", "runnable": False, "note": "decoder only"},
    "vcc": {"name": "Virtual Cell Challenge", "kind": "crispr", "runnable": False, "note": "decoder only"},
    "parse": {"name": "Parse 10M PBMC", "kind": "cytokine", "runnable": False, "note": "decoder only"},
    "dong": {"name": "Dong PBMC", "kind": "cytokine", "runnable": False, "note": "decoder only"},
    "tisch": {"name": "TISCH2", "kind": "clinical", "runnable": False, "note": "decoder only"},
}

_lock = threading.Lock()
_state: dict[str, Any] = {"model": None, "tokenizer": None, "decoders": {},
                          "controls": None, "kg": None, "atlas": None, "programs": {}}


# ---------------------------------------------------------------- assets
def _asset(name: str) -> dict:
    return json.loads((ASSETS / name).read_text(encoding="utf-8"))


def _asset_opt(name: str, default):
    """Optional asset: a missing control table must not take the page down."""
    try:
        return _asset(name)
    except Exception:
        return default


def bundle() -> dict:
    """Everything the page needs in one round trip. No GPU is touched here."""
    return {
        "atlas": _asset("atlas.json"),
        "examples": _asset("examples.json")["runs"],
        "specificity": _asset_opt("specificity.json", {"pairs": []})["pairs"],
        "controls": _asset_opt("controls.json", None),
        "datasets": [{"id": k, **v} for k, v in DATASETS.items()],
        "gpu": os.environ.get("SPACES_ZERO_GPU") is not None,
        "max_new_tokens": DEFAULT_MAX_NEW,
    }


def _hf_json(name: str) -> dict:
    from huggingface_hub import hf_hub_download
    return json.loads(Path(hf_hub_download(MODEL_ID, name)).read_text(encoding="utf-8"))


def controls() -> dict:
    if _state["controls"] is None:
        _state["controls"] = _hf_json("controls_sample.json")
    return _state["controls"]


def kg() -> dict:
    if _state["kg"] is None:
        _state["kg"] = _hf_json("kg_sentences.json")
    return _state["kg"]


def atlas_index() -> dict:
    if _state["atlas"] is None:
        a = _asset("atlas.json")
        _state["atlas"] = {"symbols": a["symbols"],
                           "index": {s: i for i, s in enumerate(a["symbols"])}}
    return _state["atlas"]


def prefetch() -> None:
    """Pull the weights to local disk before any GPU window opens."""
    from huggingface_hub import snapshot_download
    t0 = time.perf_counter()
    snapshot_download(MODEL_ID, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    controls(); kg()
    print(f"[engine] weights and assets cached in {time.perf_counter() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- model
class ExpressionDecoder:
    """Built lazily so torch is only imported inside the GPU window."""

    def __new__(cls, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0):
        import torch.nn as nn

        class _Decoder(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.max_exp_arg = max_exp_arg
                self.bn0 = nn.BatchNorm1d(input_dim + 1)
                layers, d = [self.bn0], input_dim + 1
                for h in hidden_dims:
                    layers += [nn.Linear(d, h), nn.ReLU()]
                    d = h
                self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

            def forward(self, features, control_expression):
                import torch
                eps, ctrl = 1e-6, control_expression.view(-1, 1)
                x = self.mlp(torch.cat([features, ctrl], dim=1))
                ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
                exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
                neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
                return torch.where(x > 0, x, neg_delta) + eps

        return _Decoder()


def load_decoder(dataset: str):
    if dataset in _state["decoders"]:
        return _state["decoders"][dataset]
    import safetensors.torch
    from huggingface_hub import hf_hub_download
    cfg = _hf_json(f"decoders/{dataset}/config.json")
    dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    w = hf_hub_download(MODEL_ID, f"decoders/{dataset}/model.safetensors")
    dec.load_state_dict(safetensors.torch.load_file(w))
    dec.eval()
    means = {k.upper(): float(v)
             for k, v in _hf_json(f"decoders/{dataset}/mean_delta_global.json").items()}
    _state["decoders"][dataset] = (dec, means)
    return _state["decoders"][dataset]


def load_model():
    if _state["model"] is not None:
        return _state["model"], _state["tokenizer"]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map="cuda" if torch.cuda.is_available() else "cpu",
        dtype=torch.bfloat16,
    ).eval()
    _state["model"], _state["tokenizer"] = model, tok
    print(f"[engine] model ready in {time.perf_counter() - t0:.0f}s", flush=True)
    return model, tok


# ---------------------------------------------------------------- prompt
def top_genes(v: np.ndarray, genes: list[str], k: int = 1000) -> str:
    return " ".join([genes[i] for i in np.argsort(v)[::-1] if v[i] > 0][:k])


def control_cell(dataset: str, cell_idx: int, means: dict[str, float]):
    c = controls()
    if dataset not in c:
        raise ValueError(
            f"{dataset} has a decoder but no baseline cells in controls_sample.json, "
            f"so no prompt can be built. Baseline cells ship for: {', '.join(sorted(c))}."
        )
    d = c[dataset]
    genes = [g.upper() for g in d["genes"]]
    cells = d["cells"]
    # An out-of-range index falls back to cell 0; the effective index is returned so
    # the result can report the cell actually used. Same as server/core.py.
    cell_idx = cell_idx if 0 <= cell_idx < len(cells) else 0
    ctrl = np.array(cells[cell_idx]["expression"], dtype=np.float32)
    shift = np.array([means.get(g, 0.0) for g in genes], dtype=np.float32)
    return genes, ctrl, np.maximum(0.0, ctrl + shift), len(cells), cell_idx


def perturbation_text(kind: str, payload: dict) -> str:
    kind = (kind or "").lower().strip()
    if kind == "drug":
        return (f"Drug name: {(payload.get('drug_name') or 'UnknownCompound').strip()}\n"
                f"Drug SMILES: {(payload.get('smiles') or '').strip()}\n"
                f"Concentration: {(payload.get('concentration') or '0.5 uM').strip()}")
    if kind == "crispr":
        gs = [g.strip().upper() for g in (payload.get("genes") or []) if g.strip()]
        if not gs:
            raise ValueError("CRISPR needs at least one gene symbol.")
        k = kg()
        unknown = [g for g in gs if g not in k]
        if unknown:
            raise ValueError(f"not a gene CellGemma knows: {', '.join(unknown)}")
        return "\n".join(f"Gene knockdown: {k[g]}" for g in gs)
    raise ValueError(f"unsupported perturbation kind: {kind!r}")


def parse_genes(text: str, gene_to_idx: dict[str, int]) -> tuple[list[str], list[str]]:
    """As published: duplicates are kept, because rank and length feed the decoder."""
    toks = text.split()
    up = [t[1:].upper() for t in toks if t.startswith("+")]
    down = [t[1:].upper() for t in toks if t.startswith("-")]
    return [g for g in up if g in gene_to_idx], [g for g in down if g in gene_to_idx]


# ---------------------------------------------------------------- predict
def run(payload: dict) -> dict:
    import torch
    import programs as P

    dataset = payload.get("dataset", "k562")
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}")
    kind = payload.get("kind", "crispr")
    cell_idx = int(payload.get("cell_idx", 0) or 0)
    max_new = max(64, min(int(payload.get("max_new_tokens", DEFAULT_MAX_NEW) or DEFAULT_MAX_NEW),
                          MAX_MAX_NEW))
    seed = payload.get("seed", 11)

    dec, means = load_decoder(dataset)
    genes, ctrl, baseline, n_cells, cell_used = control_cell(dataset, cell_idx, means)
    pert = perturbation_text(kind, payload)
    prompt = (f"{PREAMBLE}\n\n{pert}\n\n"
              f"Source: {top_genes(ctrl, genes)}\n\n"
              f"Mean Global prediction: {top_genes(baseline, genes)}\n"
              "Target: ")

    model, tok = load_model()
    wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
    enc = tok(wrapped, add_special_tokens=False, return_tensors="pt")
    enc = {k: v.to(model.device) for k, v in enc.items()}
    if seed is not None:
        torch.manual_seed(int(seed))
    eot = tok.convert_tokens_to_ids("<turn|>")
    eos = [tok.eos_token_id] + ([eot] if isinstance(eot, int) and eot >= 0 else [])

    t0 = time.perf_counter()
    with _lock, torch.no_grad():
        out = model.generate(**enc, do_sample=True, temperature=TEMPERATURE,
                             max_new_tokens=max_new, eos_token_id=eos)
    text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    gen_s = time.perf_counter() - t0

    gene_to_idx = {g: i for i, g in enumerate(genes)}
    up, down = parse_genes(text, gene_to_idx)
    residual = np.zeros_like(baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]  # "mean_global residual task", same for every decoder
        feats, ctrl_vals, idxs = [], [], []
        for is_up, lst in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(lst):
                i = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrl_vals.append(float(baseline[i]))
                idxs.append(i)
        dev = next(dec.parameters()).device
        with torch.no_grad():
            deltas = dec(torch.tensor(feats, dtype=torch.float32, device=dev),
                         torch.tensor(ctrl_vals, dtype=torch.float32, device=dev))
        residual[idxs] = deltas.cpu().numpy().flatten()
    lfc = (baseline + residual) - ctrl

    A = atlas_index()
    moved, missing = [], 0
    for g in set(up) | set(down):
        ai, gi = A["index"].get(g), gene_to_idx.get(g)
        if ai is None or gi is None:
            missing += 1
            continue
        moved.append({"gene": g, "i": ai, "lfc": round(float(lfc[gi]), 4)})
    moved.sort(key=lambda d: -abs(d["lfc"]))

    if dataset not in _state["programs"]:
        _state["programs"][dataset] = P.membership(genes)
    prog = P.score({m["gene"]: m["lfc"] for m in moved}, _state["programs"][dataset])

    return {
        "dataset": dataset,
        "perturbation_text": pert,
        "n_up_unique": len(set(up)), "n_down_unique": len(set(down)),
        "prompt_tokens": int(enc["input_ids"].shape[1]),
        "generate_seconds": round(gen_s, 2),
        "max_new_tokens": max_new,
        "cells_available": n_cells,
        # What was used, not what was asked for. Same fields as server/core.py.
        "cell_idx": cell_used,
        "seed": seed,
        "temperature": TEMPERATURE,
        # Same three counts as server/core.py, under the same names: the model's "+"
        # is the residual's direction, LFC is `mean shift + residual`, and the two
        # disagree for a sizeable minority of genes. The map is coloured by LFC.
        "atlas": {"moved": moved[:700], "n_moved_total": len(moved), "n_not_in_atlas": missing,
                  "n_lfc_up": sum(1 for m in moved if m["lfc"] > 0),
                  "n_lfc_down": sum(1 for m in moved if m["lfc"] < 0),
                  "n_listed_up_not_up": sum(1 for m in moved
                                            if m["gene"] in set(up) - set(down)
                                            and m["lfc"] <= 0)},
        "programs": prog,
    }
