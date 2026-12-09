# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""Extract the exact set of gene tokens CellGemma reads as a single word.

CellGemma extends the Gemma 4 tokenizer: vocab_size 282240 vs. the base 262144,
so the appended block is exactly 20096 token ids. This script reads that block
from the tokenizer, classifies it, and writes the honest gene-token list that
every later bake step and every visual count is built from.

Tokenizer only: no model weights, no GPU.

Run:
    E:\\_dev\\_llm_tools\\brainscope\\.venv\\Scripts\\python.exe bake\\01_gene_vocab.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

MODEL_ID = "google/cellgemma-e4b"
BASE_VOCAB = 262144  # Gemma 4 base tokenizer size (2**18)
OUT = Path(__file__).resolve().parent.parent / "artifacts"

# An HGNC-style symbol: starts with a capital or digit, then capitals/digits/-/_ .
# No length cap beyond SentencePiece's own: readthrough loci are long but real,
# e.g. XNDC1N-ZNF705EP-ALG1L9P. The appended block holds nothing else except
# <unused_extra_N> padding, which is excluded by the angle brackets.
SYMBOL_RE = re.compile(r"^[A-Z0-9][A-Z0-9\-_.]*$")


def snapshot_dir() -> str:
    """Local snapshot path; the weights are already cached, so nothing downloads."""
    return snapshot_download(MODEL_ID, allow_patterns=["kg_sentences.json"])


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    vocab = tok.get_vocab()
    total = len(vocab)
    id_to_tok = {i: t for t, i in vocab.items()}

    added = total - BASE_VOCAB
    print(f"tokenizer size      : {total}")
    print(f"base Gemma 4 vocab  : {BASE_VOCAB}")
    print(f"appended block      : {added} token ids  [{BASE_VOCAB}..{total - 1}]")

    genes: list[dict] = []
    padding: list[dict] = []
    other: list[dict] = []
    missing: list[int] = []

    for tid in range(BASE_VOCAB, total):
        raw = id_to_tok.get(tid)
        if raw is None:
            missing.append(tid)
            continue
        # SentencePiece marks a leading space with U+2581; gene tokens may carry it.
        sym = raw.replace("\u2581", "").strip()
        rec = {"id": tid, "raw": raw, "symbol": sym}
        if raw.startswith("<unused_extra_"):
            padding.append(rec)
        elif sym and SYMBOL_RE.match(sym) and any(c.isalpha() for c in sym):
            genes.append(rec)
        else:
            other.append(rec)

    print(f"  gene symbols      : {len(genes)}")
    print(f"  <unused_extra_N>  : {len(padding)}")
    print(f"  unclassified      : {len(other)}")
    print(f"  unmapped ids      : {len(missing)}")
    assert len(genes) + len(padding) + len(other) + len(missing) == added, "block accounting"

    if other:
        print("\nunclassified tokens in the appended block (all):")
        for rec in other:
            print(f"    {rec['id']}  {rec['raw']!r}")
    print(f"\nlongest gene symbols: "
          f"{[r['symbol'] for r in sorted(genes, key=lambda r: -len(r['symbol']))[:4]]}")

    # Duplicate symbols would mean the same gene has two ids; check, do not assume.
    seen: dict[str, list[int]] = {}
    for rec in genes:
        seen.setdefault(rec["symbol"], []).append(rec["id"])
    dupes = {s: ids for s, ids in seen.items() if len(ids) > 1}
    print(f"\ndistinct gene symbols: {len(seen)}  (symbols with >1 id: {len(dupes)})")
    if dupes:
        for s, ids in list(dupes.items())[:10]:
            print(f"    {s}: {ids}")

    # Some gene symbols were already single tokens in the base Gemma vocabulary
    # (TNF is token 150184), so "atomic in CellGemma" is a wider set than the
    # appended block. Measure that against the model's own gene list.
    kg_path = Path(snapshot_dir()) / "kg_sentences.json"
    base_atomic: list[dict] = []
    if kg_path.exists():
        kg = json.loads(kg_path.read_text(encoding="utf-8"))
        appended_syms = {r["symbol"] for r in genes}
        multi = 0
        for g in sorted(kg):
            ids = tok.encode(g, add_special_tokens=False)
            if len(ids) == 1:
                if ids[0] < BASE_VOCAB and g not in appended_syms:
                    base_atomic.append({"id": ids[0], "symbol": g})
            else:
                multi += 1
        print(f"\nkg_sentences.json genes      : {len(kg)}")
        print(f"  atomic via appended block  : {len(kg) - multi - len(base_atomic)}")
        print(f"  atomic via base Gemma vocab: {len(base_atomic)}"
              f"  e.g. {[r['symbol'] for r in base_atomic[:8]]}")
        print(f"  NOT a single token         : {multi}")
    else:
        print(f"\nkg_sentences.json not found at {kg_path}; skipped base-vocab scan")

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_id": MODEL_ID,
        "tokenizer_size": total,
        "base_vocab": BASE_VOCAB,
        "appended_block": added,
        "gene_token_count": len(genes),
        "distinct_symbols": len(seen),
        "unused_padding_tokens": len(padding),
        "unclassified_appended_tokens": [r["raw"] for r in other],
        "base_vocab_atomic_genes": base_atomic,
        "genes": genes,
    }
    path = OUT / "gene_vocab.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {path}  ({path.stat().st_size / 1e6:.1f} MB)")
    print(f"\nTHE NUMBER for the point field: {len(genes)} gene tokens")


if __name__ == "__main__":
    main()
