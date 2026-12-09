# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""HTTP API for CellGemma Atlas. Serves the page and runs predictions on the GPU.

    E:\\_dev\\_llm_tools\\brainscope\\.venv\\Scripts\\python.exe -m uvicorn app:app --port 8800
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core import DATASETS, ENGINE, MODEL_ID

app = FastAPI(title="CellGemma Atlas", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

WEB = Path(__file__).resolve().parent.parent / "web"


class PredictBody(BaseModel):
    dataset: str = "tahoe"
    kind: str = Field(default="drug", description="drug | crispr | cytokine | clinical")
    cell_idx: int = Field(default=0, ge=0)
    drug_name: str | None = None
    smiles: str | None = None
    concentration: str | None = "0.5 uM"
    genes: list[str] | None = None
    clinical: str | None = None
    raw: str | None = None
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_new_tokens: int = Field(default=1024, ge=32, le=8192)
    seed: int | None = None


@app.get("/api/status")
def status() -> dict[str, Any]:
    ENGINE._refresh_vram()
    return {"model_id": MODEL_ID, **asdict(ENGINE.status)}


@app.post("/api/load")
def load() -> dict[str, Any]:
    try:
        return asdict(ENGINE.load_model())
    except Exception as exc:
        raise HTTPException(500, f"{type(exc).__name__}: {exc}") from exc


@app.get("/api/datasets")
def datasets() -> dict[str, Any]:
    try:
        controls = ENGINE.controls()
    except Exception as exc:
        raise HTTPException(500, f"{type(exc).__name__}: {exc}") from exc
    return {
        "datasets": [
            {"id": k, **v,
             "cells": len(controls.get(k, {}).get("cells", [])),
             "genes": len(controls.get(k, {}).get("genes", []))}
            for k, v in DATASETS.items()
        ]
    }


@app.get("/api/genes")
def genes(q: str = Query(default="", max_length=40), limit: int = Query(default=20, le=100)) -> dict[str, Any]:
    kg = ENGINE.kg()
    qu = q.strip().upper()
    if not qu:
        picks = [g for g in ("MYC", "TP53", "KRAS", "EGFR", "IFNG", "IL6", "STAT1", "EZH2") if g in kg]
    else:
        exact = [g for g in kg if g == qu]
        pre = sorted(g for g in kg if g.startswith(qu) and g != qu)
        mid = sorted(g for g in kg if qu in g and not g.startswith(qu))
        picks = (exact + pre + mid)[:limit]
    return {"results": [{"gene": g, "sentence": kg[g]} for g in picks[:limit]]}


@app.post("/api/predict")
def predict(body: PredictBody) -> dict[str, Any]:
    try:
        r = ENGINE.predict(
            dataset=body.dataset, kind=body.kind, cell_idx=body.cell_idx,
            temperature=body.temperature, max_new_tokens=body.max_new_tokens, seed=body.seed,
            drug_name=body.drug_name, smiles=body.smiles, concentration=body.concentration,
            genes=body.genes, clinical=body.clinical, raw=body.raw,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, f"{type(exc).__name__}: {exc}") from exc
    return {k: v for k, v in r.items() if not k.startswith("_")}


if WEB.exists():
    app.mount("/", StaticFiles(directory=str(WEB), html=True), name="web")
