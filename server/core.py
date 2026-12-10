# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee
# Portions derived from the google/cellgemma-e4b model card example code
# (Copyright Google LLC, Apache-2.0) and modified. See NOTICE.

"""CellGemma Stage 1 + Stage 2, kept faithful to Google's published example.

Where this file and the model card's example code could differ, the example wins:
the card states the prompt template must be used exactly, and the decoder's input
features are built the way the card builds them. Two details are easy to get wrong
and are called out where they happen:

  * `task_oh` is hardcoded to index 7 ("mean_global residual task") for EVERY
    decoder. It is not a per-dataset index.
  * `parse_genes` does NOT de-duplicate. De-duping would change `rank` and
    `len(up)`, which are decoder inputs, so it would change the numbers.

What is new here is `project_onto_atlas`: a prediction is mapped back onto the
gene atlas, so a perturbation can be read as a pattern of lit islands.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import safetensors.torch
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

import programs

MODEL_ID = "google/cellgemma-e4b"
ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"

# Verbatim from the model card. Do not reword: the card says the template is exact.
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

# The repo ships Stage 2 decoders for many datasets but `controls_sample.json`
# holds baseline cells for only TWO of them (tahoe, k562), and without a baseline
# cell there is no `Source:` list and so no prompt. `runnable` records that, rather
# than offering thirteen datasets of which eleven fail at request time.
DATASETS: dict[str, dict[str, Any]] = {
    "tahoe": {"name": "Tahoe-100M", "kind": "drug", "runnable": True,
              "note": "cancer cell lines, many drugs and doses"},
    "k562": {"name": "Replogle K562", "kind": "crispr", "runnable": True,
             "note": "CRISPRi, chronic myeloid leukemia"},
    "sciplex": {"name": "SciPlex 3", "kind": "drug", "runnable": False,
                "note": "decoder only: no baseline cells shipped"},
    "emeraldbay": {"name": "EmeraldBay", "kind": "drug", "runnable": False,
                   "note": "decoder only: no baseline cells shipped"},
    "l1000": {"name": "LINCS L1000", "kind": "drug", "runnable": False,
              "note": "decoder only, and bulk rather than single-cell"},
    "hepg2": {"name": "Replogle HepG2", "kind": "crispr", "runnable": False,
              "note": "decoder only: no baseline cells shipped"},
    "jurkat": {"name": "Replogle Jurkat", "kind": "crispr", "runnable": False,
               "note": "decoder only: no baseline cells shipped"},
    "rpe1": {"name": "Replogle RPE1", "kind": "crispr", "runnable": False,
             "note": "decoder only: no baseline cells shipped"},
    "norman": {"name": "Norman combinatorial", "kind": "crispr", "runnable": False,
               "note": "decoder only: no baseline cells shipped"},
    "vcc": {"name": "Virtual Cell Challenge", "kind": "crispr", "runnable": False,
            "note": "decoder only: no baseline cells shipped"},
    "parse": {"name": "Parse 10M PBMC", "kind": "cytokine", "runnable": False,
              "note": "decoder only: no baseline cells shipped"},
    "dong": {"name": "Dong PBMC", "kind": "cytokine", "runnable": False,
             "note": "decoder only: no baseline cells shipped"},
    "tisch": {"name": "TISCH2", "kind": "clinical", "runnable": False,
              "note": "decoder only: no baseline cells shipped"},
}


class ExpressionDecoder(nn.Module):
    """Stage 2 MLP, as published on the model card."""

    def __init__(self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


@dataclass
class Status:
    state: str = "idle"           # idle | loading | ready | error
    message: str = "Model not loaded"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name: str = ""
    vram_used_gb: float = 0.0
    vram_total_gb: float = 0.0
    decoders: list[str] = field(default_factory=list)
    atlas_genes: int = 0
    load_seconds: float = 0.0


class Engine:
    def __init__(self) -> None:
        self.status = Status()
        self.lock = threading.Lock()
        self.tokenizer: Any = None
        self.model: Any = None
        self._decoders: dict[str, tuple[ExpressionDecoder, dict[str, float]]] = {}
        self._controls: dict | None = None
        self._kg: dict | None = None
        self._atlas: dict | None = None
        self._programs: dict[str, dict[str, set[str]]] = {}
        if torch.cuda.is_available():
            self.status.gpu_name = torch.cuda.get_device_name(0)
            self.status.vram_total_gb = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)

    # ---------- assets ----------
    def _hf_json(self, name: str) -> dict:
        return json.loads(Path(hf_hub_download(MODEL_ID, name)).read_text(encoding="utf-8"))

    def controls(self) -> dict:
        if self._controls is None:
            self._controls = self._hf_json("controls_sample.json")
        return self._controls

    def kg(self) -> dict:
        if self._kg is None:
            self._kg = self._hf_json("kg_sentences.json")
        return self._kg

    def atlas(self) -> dict:
        """Gene -> atlas position, island and abundance, from the bake pipeline."""
        if self._atlas is None:
            layout = json.loads((ARTIFACTS / "atlas_layout.json").read_text(encoding="utf-8"))
            mods = json.loads((ARTIFACTS / "atlas_modules.json").read_text(encoding="utf-8"))
            symbols = layout["symbols"]
            island_of = mods["cluster_of_gene"]
            labels: dict[int, str] = {}
            for isl in mods["islands"]:
                if isl["label"] != "mixed":
                    labels[isl["id"]] = isl["label"]
            self._atlas = {
                "symbols": symbols,
                "index": {s: i for i, s in enumerate(symbols)},
                "xy": layout["xy2"],
                "island_of": island_of,
                "island_label": labels,
                "abundance": mods["abundance"],
            }
            self.status.atlas_genes = len(symbols)
        return self._atlas

    def load_decoder(self, dataset: str) -> tuple[ExpressionDecoder, dict[str, float]]:
        if dataset not in DATASETS:
            raise ValueError(f"unknown dataset {dataset!r}; one of {sorted(DATASETS)}")
        if dataset not in self._decoders:
            cfg = self._hf_json(f"decoders/{dataset}/config.json")
            dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
            w = hf_hub_download(MODEL_ID, f"decoders/{dataset}/model.safetensors")
            dec.load_state_dict(safetensors.torch.load_file(w))
            dec.eval()
            means = {k.upper(): float(v) for k, v in
                     self._hf_json(f"decoders/{dataset}/mean_delta_global.json").items()}
            self._decoders[dataset] = (dec, means)
            if dataset not in self.status.decoders:
                self.status.decoders.append(dataset)
        return self._decoders[dataset]

    def load_model(self) -> Status:
        with self.lock:
            if self.model is not None:
                return self.status
            self.status.state = "loading"
            self.status.message = f"loading {MODEL_ID}"
            t0 = time.perf_counter()
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
                self.model = AutoModelForCausalLM.from_pretrained(
                    MODEL_ID, device_map="auto", dtype=torch.bfloat16
                ).eval()
                self.atlas()
                self.status.load_seconds = round(time.perf_counter() - t0, 1)
                self.status.state = "ready"
                self.status.message = f"ready in {self.status.load_seconds}s"
            except Exception as exc:
                self.status.state = "error"
                self.status.message = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                self._refresh_vram()
        return self.status

    def _refresh_vram(self) -> None:
        if torch.cuda.is_available():
            self.status.vram_used_gb = round(torch.cuda.memory_allocated(0) / 1024**3, 2)

    # ---------- prompt ----------
    @staticmethod
    def top_genes(v: np.ndarray, genes: list[str], k: int = 1000) -> str:
        """The k highest-expressed genes, ranked, as the card's Source: list."""
        ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
        return " ".join(ranked[:k])

    def control_cell(self, dataset: str, cell_idx: int, means: dict[str, float]):
        controls = self.controls()
        if dataset not in controls:
            have = ", ".join(sorted(controls))
            raise ValueError(
                f"{dataset!r} has a Stage 2 decoder but no baseline cells in "
                f"controls_sample.json, so no prompt can be built for it. "
                f"Baseline cells are shipped for: {have}."
            )
        c = controls[dataset]
        genes = [g.upper() for g in c["genes"]]
        cells = c["cells"]
        # An out-of-range index falls back to cell 0. The effective index is returned
        # so the caller can report what was actually used: silently standing in for a
        # different cell than the one asked for is the kind of thing that turns a
        # multi-cell experiment into one cell repeated.
        cell_idx = cell_idx if 0 <= cell_idx < len(cells) else 0
        ctrl = np.array(cells[cell_idx]["expression"], dtype=np.float32)
        shift = np.array([means.get(g, 0.0) for g in genes], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl + shift)
        return genes, ctrl, baseline, len(cells), cell_idx

    def perturbation_text(self, kind: str, **kw) -> str:
        raw = (kw.get("raw") or "").strip()
        if raw:
            return raw
        kind = kind.lower().strip()
        if kind == "drug":
            return (f"Drug name: {(kw.get('drug_name') or 'UnknownCompound').strip()}\n"
                    f"Drug SMILES: {(kw.get('smiles') or '').strip()}\n"
                    f"Concentration: {(kw.get('concentration') or '0.5 uM').strip()}")
        kg = self.kg()
        if kind == "crispr":
            genes = [g.strip().upper() for g in (kw.get("genes") or []) if g.strip()]
            if not genes:
                raise ValueError("CRISPR needs at least one gene")
            return "\n".join(f"Gene knockdown: {kg.get(g, g)}" for g in genes)
        if kind == "cytokine":
            genes = [g.strip().upper() for g in (kw.get("genes") or []) if g.strip()]
            if not genes:
                raise ValueError("cytokine needs at least one gene")
            return "\n".join(f"{g} {kg.get(g, '')}".strip() for g in genes)
        if kind == "clinical":
            txt = (kw.get("clinical") or "").strip()
            if not txt:
                raise ValueError("clinical needs treatment text")
            return txt
        raise ValueError(f"unknown perturbation kind {kind!r}")

    def build_prompt(self, pert: str, genes: list[str], ctrl: np.ndarray, baseline: np.ndarray) -> str:
        return (f"{PREAMBLE}\n\n{pert}\n\n"
                f"Source: {self.top_genes(ctrl, genes)}\n\n"
                f"Mean Global prediction: {self.top_genes(baseline, genes)}\n"
                "Target: ")

    # ---------- stage 1 + 2 ----------
    @staticmethod
    def parse_genes(text: str, gene_to_idx: dict[str, int]) -> tuple[list[str], list[str]]:
        """As published: duplicates are KEPT, because rank and list length feed the decoder."""
        tokens = text.split()
        up = [t[1:].upper() for t in tokens if t.startswith("+")]
        down = [t[1:].upper() for t in tokens if t.startswith("-")]
        return [g for g in up if g in gene_to_idx], [g for g in down if g in gene_to_idx]

    def generate(self, prompt: str, temperature: float, max_new_tokens: int, seed: int | None) -> tuple[str, int]:
        wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
        enc = self.tokenizer(wrapped, add_special_tokens=False, return_tensors="pt")
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        if seed is not None:
            torch.manual_seed(seed)
        eot = self.tokenizer.convert_tokens_to_ids("<turn|>")
        eos = [self.tokenizer.eos_token_id] + ([eot] if isinstance(eot, int) and eot >= 0 else [])
        with torch.no_grad():
            out = self.model.generate(
                **enc, do_sample=temperature > 0, temperature=max(temperature, 1e-5),
                max_new_tokens=max_new_tokens, eos_token_id=eos,
            )
        new = out[0, enc["input_ids"].shape[1]:]
        return self.tokenizer.decode(new, skip_special_tokens=True), int(enc["input_ids"].shape[1])

    def predict(self, dataset: str, kind: str, cell_idx: int = 0, temperature: float = 0.7,
                max_new_tokens: int = 1024, seed: int | None = None, **kw) -> dict:
        if self.model is None:
            self.load_model()
        dec, means = self.load_decoder(dataset)
        genes, ctrl, baseline, n_cells, cell_used = self.control_cell(
            dataset, cell_idx, means)
        pert = self.perturbation_text(kind, **kw)
        prompt = self.build_prompt(pert, genes, ctrl, baseline)

        t0 = time.perf_counter()
        with self.lock:
            text, prompt_tokens = self.generate(prompt, temperature, max_new_tokens, seed)
        gen_s = time.perf_counter() - t0

        gene_to_idx = {g: i for i, g in enumerate(genes)}
        up, down = self.parse_genes(text, gene_to_idx)
        residual = np.zeros_like(baseline)
        if up or down:
            task_oh = [0.0] * 7 + [1.0]  # "mean_global residual task" — same for every decoder
            feats, ctrl_vals, idxs = [], [], []
            for is_up, lst in ((1.0, up), (0.0, down)):
                for rank, g in enumerate(lst):
                    i = gene_to_idx[g]
                    feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                    ctrl_vals.append(float(baseline[i]))
                    idxs.append(i)
            with torch.no_grad():
                deltas = dec(torch.tensor(feats, dtype=torch.float32),
                             torch.tensor(ctrl_vals, dtype=torch.float32))
            residual[idxs] = deltas.cpu().numpy().flatten()
        predicted = baseline + residual
        lfc = predicted - ctrl
        self._refresh_vram()

        return {
            "dataset": dataset,
            "perturbation_text": pert,
            "raw_output": text,
            "n_up": len(up), "n_down": len(down),
            "n_up_unique": len(set(up)), "n_down_unique": len(set(down)),
            "prompt_tokens": prompt_tokens,
            "generate_seconds": round(gen_s, 2),
            "cells_available": n_cells,
            # What was actually used, not what was asked for: a run that cannot say
            # which cell, seed and temperature produced it cannot be compared to another.
            "cell_idx": cell_used,
            "seed": seed,
            "temperature": temperature,
            "max_new_tokens": max_new_tokens,
            "atlas": self.project_onto_atlas(gene_to_idx, lfc, up, down),
            "programs": self.score_programs(dataset, genes, gene_to_idx, lfc, up, down),
            "_genes": genes, "_lfc": lfc,
        }

    def score_programs(self, dataset: str, genes: list[str], gene_to_idx: dict[str, int],
                       lfc: np.ndarray, up: list[str], down: list[str]) -> list[dict]:
        """Read the prediction as curated transcriptional programmes."""
        moved = {g: float(lfc[gene_to_idx[g]]) for g in (set(up) | set(down)) if g in gene_to_idx}
        # Each dataset has its own gene space, so membership is resolved per dataset.
        if dataset not in self._programs:
            self._programs[dataset] = programs.membership(genes)
        return programs.score(moved, self._programs[dataset])

    # ---------- the new part ----------
    def project_onto_atlas(self, gene_to_idx: dict[str, int], lfc: np.ndarray,
                           up: list[str], down: list[str]) -> dict:
        """Place a prediction on the gene atlas and score which islands moved.

        Only genes the atlas actually holds are placed, and the count that fell
        outside is reported rather than quietly dropped: the control panel's gene
        list and the model's 19 881-token vocabulary are not the same set.
        """
        A = self.atlas()
        idx = A["index"]
        moved: list[dict] = []
        missing = 0
        touched = {g for g in up} | {g for g in down}
        for g in touched:
            ai = idx.get(g)
            gi = gene_to_idx.get(g)
            if ai is None or gi is None:
                missing += 1
                continue
            moved.append({
                "gene": g,
                "i": ai,
                "lfc": round(float(lfc[gi]), 4),
                "island": A["island_of"][ai],
            })
        moved.sort(key=lambda d: -abs(d["lfc"]))

        # Island scores: net direction and how much of the island was touched.
        per: dict[int, list[float]] = {}
        for m in moved:
            if m["island"] >= 0:
                per.setdefault(m["island"], []).append(m["lfc"])
        sizes: dict[int, int] = {}
        for isl in A["island_of"]:
            if isl >= 0:
                sizes[isl] = sizes.get(isl, 0) + 1
        islands = []
        for isl, vals in per.items():
            label = A["island_label"].get(isl)
            if not label:
                continue
            islands.append({
                "island": isl,
                "label": label,
                "n_moved": len(vals),
                "island_size": sizes.get(isl, 0),
                "fraction": round(len(vals) / max(1, sizes.get(isl, 1)), 3),
                "mean_lfc": round(float(np.mean(vals)), 4),
            })
        islands.sort(key=lambda d: -abs(d["mean_lfc"]) * d["fraction"])

        # The model's "+" is the direction of the residual from its own mean-global
        # prediction, while LFC is `mean shift + residual`, so the two disagree for a
        # sizeable minority of genes (15-41 % across the recorded runs). Both counts
        # are reported because the page colours the map by LFC but used to label the
        # list count "genes up", which reads as a claim about expression.
        up_only = set(up) - set(down)
        n_lfc_up = sum(1 for m in moved if m["lfc"] > 0)
        return {
            "moved": moved[:600],
            "n_moved_total": len(moved),
            "n_not_in_atlas": missing,
            "n_lfc_up": n_lfc_up,
            "n_lfc_down": sum(1 for m in moved if m["lfc"] < 0),
            "n_listed_up_not_up": sum(1 for m in moved
                                      if m["gene"] in up_only and m["lfc"] <= 0),
            "islands": islands,
        }


ENGINE = Engine()
