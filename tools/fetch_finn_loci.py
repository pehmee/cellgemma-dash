# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""Fetch genomic coordinates for the 28 Finnish panel genes, from Ensembl.

Needed by `tools/dna_coverage.py`, which reports how much of each gene a consumer
genotyping chip actually covers. Coordinates are FETCHED rather than written from
memory, and both assemblies are stored: consumer exports from 23andMe, AncestryDNA
and MyHeritage are usually GRCh37, while most current references are GRCh38, and
using the wrong one silently puts every gene in the wrong place.

Nothing personal is involved here: this asks a public API for the location of 28
genes. No genotype file is read and nothing is uploaded. The tool that does read a
genotype file never sends it anywhere.

Run:
    E:\\_dev\\_llm_tools\\brainscope\\.venv\\Scripts\\python.exe tools\\fetch_finn_loci.py
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bake"))
import finn_jobs

OUT = Path(__file__).resolve().parent / "finn_gene_loci.json"

GENES = finn_jobs.HERITAGE + finn_jobs.PROTECTIVE + finn_jobs.PGX

ENDPOINTS = {
    "GRCh38": "https://rest.ensembl.org",
    "GRCh37": "https://grch37.rest.ensembl.org",
}


def lookup(base: str, gene: str, tries: int = 3) -> dict | None:
    url = f"{base}/lookup/symbol/homo_sapiens/{gene}?expand=0"
    req = urllib.request.Request(url, headers={
        "Content-Type": "application/json",
        # A generic client name on purpose: no personal detail goes to the API.
        "User-Agent": "cellgemma-atlas/1.0",
    })
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < tries - 1:
                time.sleep(2 + attempt * 2)
                continue
            print(f"    {gene} [{base}] HTTP {e.code}")
            return None
        except Exception as e:
            if attempt < tries - 1:
                time.sleep(1 + attempt)
                continue
            print(f"    {gene} [{base}] {type(e).__name__}: {e}")
            return None
    return None


def main() -> None:
    out: dict[str, dict] = {}
    missing: list[str] = []

    for n, gene in enumerate(GENES, 1):
        rec: dict = {"gene": gene, "assemblies": {}}
        for asm, base in ENDPOINTS.items():
            d = lookup(base, gene)
            if not d:
                continue
            rec["assemblies"][asm] = {
                "chrom": str(d["seq_region_name"]),
                "start": int(d["start"]),
                "end": int(d["end"]),
                "strand": int(d["strand"]),
                "ensembl_id": d["id"],
                "assembly_name": d.get("assembly_name", asm),
            }
            rec.setdefault("description", d.get("description", ""))
            rec.setdefault("biotype", d.get("biotype", ""))
        if not rec["assemblies"]:
            missing.append(gene)
            continue
        out[gene] = rec
        a37 = rec["assemblies"].get("GRCh37")
        a38 = rec["assemblies"].get("GRCh38")
        print(f"[{n:>2}/{len(GENES)}] {gene:<9} "
              f"37: {a37['chrom']}:{a37['start']}-{a37['end']}" if a37 else
              f"[{n:>2}/{len(GENES)}] {gene:<9} 37: --", flush=True)
        if a38 and a37 and a38["chrom"] != a37["chrom"]:
            print(f"      WARNING: chromosome differs between assemblies for {gene}")
        time.sleep(0.12)   # be polite to a public API

    if missing:
        print(f"\nNOT FOUND, and so not usable by the coverage tool: {missing}")

    OUT.write_text(json.dumps({
        "source": "Ensembl REST (rest.ensembl.org / grch37.rest.ensembl.org)",
        "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": ("Gene spans only. This file says where a gene is, not which "
                 "variants matter in it, and carries no pathogenicity information."),
        "n_genes": len(out),
        "genes": out,
    }, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}  ({OUT.stat().st_size / 1e3:.1f} kB)  {len(out)}/{len(GENES)} genes")


if __name__ == "__main__":
    main()
