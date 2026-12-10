# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""What a consumer genotyping chip can and cannot say about the 28 Finnish genes.

A LOCAL tool. It reads a raw genotype export from disk, prints a report, and exits.
It opens no network connection, writes no copy of your data, and is deliberately
not part of `web/` or `space/`, so it is not on the published page and not in the
Hugging Face Space.

WHAT IT DOES. For each of the 28 genes in M6's panels it counts how many markers
your file types inside that gene's span, using coordinates fetched from Ensembl by
`tools/fetch_finn_loci.py`. That is a statement about your file, not about you.

WHAT IT DELIBERATELY DOES NOT DO, and why the omissions are the point:

  * It never prints a genotype. Not one allele, anywhere. Counts only. The --json
    report also drops the file name, because consumer exports are often named after
    the person. So a report you paste into a chat or an issue carries neither your
    genotype nor your name.
  * It does not check for any specific variant, and does not know which variant
    matters in which gene. Encoding that would be a clinical claim, and a wrong
    one is worse than none.
  * It says nothing about carrier status, risk, or disease. It cannot: the question
    "does this file cover this gene" is not the question "what does that mean".

WHY COVERAGE IS THE USEFUL ANSWER ANYWAY. A SNP array types a fixed list of single
positions chosen mostly for being common in the population. It cannot see a variant
that is not on the chip, and it cannot see repeat expansions or copy-number changes
at all, whatever gene they are in. So the honest output of this tool is usually
negative: here is how little of each gene your chip actually looks at. That number
is worth knowing before anyone reads anything into a consumer export.

If a gene is covered, the only thing that follows is that M6 may have an in-silico
knockdown recorded for it — a hypothesis about a leukemia cell line, which is what
`web/finnish.html` already shows and says. Whether a run exists is checked against
`web/data/_finn_runs.json` rather than assumed: the five pharmacogenes have none,
because they were only ever run as drug+knockdown combinations.

Run:
    E:\\_dev\\_llm_tools\\brainscope\\.venv\\Scripts\\python.exe tools\\dna_coverage.py MyData.txt
    ... --build GRCh37      if the file does not state its assembly
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCI = HERE / "finn_gene_loci.json"

PANEL_OF: dict[str, str] = {}
try:
    sys.path.insert(0, str(HERE.parent / "bake"))
    import finn_jobs
    for g in finn_jobs.HERITAGE:
        PANEL_OF[g] = "heritage"
    for g in finn_jobs.PROTECTIVE:
        PANEL_OF[g] = "protective"
    for g in finn_jobs.PGX:
        PANEL_OF[g] = "pharmacogene"
except Exception:
    pass

PANEL_LABEL = {
    "heritage": "Finnish disease heritage",
    "protective": "FinnGen protective LoF",
    "pharmacogene": "Finnish pharmacogene",
}

# AncestryDNA numbers the sex and mitochondrial chromosomes; everyone else names them.
CHROM_ALIAS = {"23": "X", "24": "Y", "25": "X", "26": "MT", "M": "MT"}


def norm_chrom(c: str) -> str:
    c = c.strip().upper().removeprefix("CHR")
    return CHROM_ALIAS.get(c, c)


def detect_build(header: list[str], override: str | None) -> tuple[str | None, str]:
    if override:
        return override, "given on the command line"
    blob = " ".join(header).lower()
    # 23andMe writes e.g. "reference human assembly build 37"
    m = re.search(r"build\s*(3[678])", blob)
    if m:
        return {"36": "NCBI36", "37": "GRCh37", "38": "GRCh38"}[m.group(1)], "read from the file header"
    m = re.search(r"(grch3[78])", blob)
    if m:
        return m.group(1).upper().replace("GRCH", "GRCh"), "read from the file header"
    return None, "not stated in the file header"


def parse(path: Path) -> tuple[list[str], list[tuple[str, int]], int, str]:
    """Return (header comments, [(chrom, pos)], n_rows, detected format).

    Only chromosome and position are kept. Genotype columns are read past and
    discarded in this function, so no allele ever reaches the rest of the program.
    """
    header: list[str] = []
    markers: list[tuple[str, int]] = []
    fmt = "unknown"
    n_rows = 0
    skipped = 0

    # utf-8-sig: a byte-order mark would otherwise hide the first '#' and the
    # assembly sentence with it.
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        sample = fh.read(64 * 1024)
        fh.seek(0)
        delim = "," if sample.count(",") > sample.count("\t") else "\t"
        if delim == ",":
            fmt = "comma-separated (MyHeritage / Family Tree DNA style)"
        else:
            fmt = "tab-separated (23andMe / AncestryDNA style)"

        # Comment lines are prose and are kept WHOLE. Passing them through the csv
        # reader and keeping only the first field drops everything after the first
        # delimiter, which in a comma-separated file is where the assembly sentence
        # usually is ("# ... , reference human assembly build 37").
        data_lines = []
        for raw in fh:
            stripped = raw.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                header.append(stripped.lstrip("# ").strip())
                continue
            data_lines.append(raw)

        for row in csv.reader(data_lines, delimiter=delim):
            if not row:
                continue
            first = row[0].strip().strip('"')
            if first.lower() in ("rsid", "rs id", "rsid "):
                continue  # column header line
            if len(row) < 3:
                continue
            n_rows += 1
            try:
                pos = int(row[2].strip().strip('"'))
            except ValueError:
                skipped += 1
                continue
            markers.append((norm_chrom(row[1].strip().strip('"')), pos))

    if skipped:
        header.append(f"({skipped} rows had an unreadable position and were ignored)")
    return header, markers, n_rows, fmt


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Coverage of the 28 Finnish panel genes in a consumer genotype export.")
    ap.add_argument("file", type=Path, help="raw genotype export (23andMe / Ancestry / MyHeritage)")
    ap.add_argument("--build", choices=["GRCh37", "GRCh38"], default=None,
                    help="assembly, if the file does not state it")
    ap.add_argument("--json", type=Path, default=None,
                    help="also write the report as JSON (counts only, never genotypes)")
    args = ap.parse_args()

    if not args.file.exists():
        print(f"no such file: {args.file}")
        return 2
    if not LOCI.exists():
        print(f"missing {LOCI}\nrun tools/fetch_finn_loci.py first")
        return 2

    loci = json.loads(LOCI.read_text(encoding="utf-8"))

    print("=" * 74)
    print("  This tool runs entirely on this machine. It opens no network")
    print("  connection, keeps no copy of your file, and never prints a genotype.")
    print("=" * 74)

    header, markers, n_rows, fmt = parse(args.file)
    build, how = detect_build(header, args.build)

    print(f"\nfile      {args.file.name}  ({args.file.stat().st_size / 1e6:.1f} MB)")
    print(f"format    {fmt}")
    print(f"markers   {len(markers):,} usable of {n_rows:,} data rows")
    print(f"assembly  {build or 'UNKNOWN'}  ({how})")

    if not build:
        print("\nSTOPPING. Without the assembly every coordinate below would be wrong by")
        print("millions of bases, and the report would look fine while being nonsense.")
        print("Consumer exports are usually GRCh37. Re-run with:  --build GRCh37")
        return 1
    if build == "NCBI36":
        print("\nSTOPPING. This file is on NCBI36/hg18, older than either assembly stored")
        print("here. Lifting it over is a real step, not a flag, and is not done here.")
        return 1

    # index markers by chromosome, sorted, for a cheap range count
    by_chrom: dict[str, list[int]] = {}
    for c, p in markers:
        by_chrom.setdefault(c, []).append(p)
    for c in by_chrom:
        by_chrom[c].sort()

    import bisect

    def count_in(asm: dict) -> int:
        pos = by_chrom.get(asm["chrom"], [])
        return (bisect.bisect_right(pos, asm["end"])
                - bisect.bisect_left(pos, asm["start"]))

    # The worst failure here is silent: the wrong assembly shifts every gene by
    # millions of bases, and the report still looks like a report. So count under
    # both assemblies and say so if the other one fits the file better. This is a
    # check on the coordinates, not a claim about the person's data.
    totals = {}
    for asm_name in ("GRCh37", "GRCh38"):
        totals[asm_name] = sum(
            count_in(rec["assemblies"][asm_name])
            for rec in loci["genes"].values() if asm_name in rec["assemblies"])
    other = "GRCh38" if build == "GRCh37" else "GRCh37"
    if totals.get(other, 0) > totals.get(build, 0) * 1.5 and totals.get(other, 0) > 10:
        print(f"\n!! WARNING: using {build}, but this file's markers fit {other} far")
        print(f"!! better ({totals[other]} markers in these genes vs {totals[build]}).")
        print(f"!! The assembly is probably wrong. Re-run with:  --build {other}")

    rows = []
    for gene, rec in loci["genes"].items():
        asm = rec["assemblies"].get(build)
        if not asm:
            continue
        n = count_in(asm)
        span_kb = (asm["end"] - asm["start"]) / 1000.0
        rows.append({
            "gene": gene,
            "panel": PANEL_OF.get(gene, ""),
            "chrom": asm["chrom"], "start": asm["start"], "end": asm["end"],
            "span_kb": round(span_kb, 1),
            "markers": n,
            "per_10kb": round(n / span_kb * 10, 2) if span_kb > 0 else 0.0,
        })

    rows.sort(key=lambda r: (r["panel"], -r["markers"]))

    print(f"\n{'gene':<10}{'panel':<26}{'locus':<22}{'span':>9}{'markers':>9}{'/10kb':>8}")
    print("-" * 84)
    cur = None
    for r in rows:
        if r["panel"] != cur:
            cur = r["panel"]
        locus = f"{r['chrom']}:{r['start']}"
        print(f"{r['gene']:<10}{PANEL_LABEL.get(r['panel'], r['panel']):<26}"
              f"{locus:<22}{r['span_kb']:>8.1f}k{r['markers']:>9}{r['per_10kb']:>8.2f}")

    zero = [r["gene"] for r in rows if r["markers"] == 0]
    thin = [r["gene"] for r in rows if 0 < r["markers"] <= 2]
    total = sum(r["markers"] for r in rows)
    span_total = sum(r["span_kb"] for r in rows)

    print("\n" + "=" * 74)
    print("WHAT THIS DOES AND DOES NOT TELL YOU")
    print("=" * 74)
    if total:
        print(f"\nAcross all {len(rows)} genes your chip types {total} markers over "
              f"{span_total:,.0f} kb of sequence, or about one position every "
              f"{span_total / total:,.1f} kb on average.")
    else:
        print(f"\nThis file types NO marker inside any of the {len(rows)} genes.")
        print("Check the assembly: a wrong one puts every gene in the wrong place and")
        print("looks exactly like this.")
    print("\nThat is the whole point. A genotyping chip looks at a fixed list of single")
    print("positions. Most are on it for being common in the population, but vendors")
    print("also add hand-picked probes for specific variants, and which ones differ by")
    print("vendor and by chip version.")
    print("\nSo a count above does NOT mean the variant that matters in that gene was")
    print("typed -- and a low count does not prove it was missed either. This tool")
    print("checks for no specific variant and does not know which one matters. Only")
    print("the marker list for your own chip version can answer that.")

    if zero:
        print(f"\n{len(zero)} gene(s) with NO marker at all in this file:")
        print("  " + ", ".join(zero))
        print("  Your chip says nothing whatsoever about these.")
    if thin:
        print(f"\n{len(thin)} gene(s) with 1-2 markers, which is close to nothing:")
        print("  " + ", ".join(thin))

    print("\nAlso invisible to this kind of file, in every gene, whatever the count says:")
    print("  - repeat expansions and copy-number changes: an array types single")
    print("    positions and cannot see them at all")
    print("  - any variant not on the chip's fixed list")
    print("  - structural rearrangements")
    print("\nAnd consumer arrays are not clinical tests: rare-variant calls from them")
    print("carry false positives, which is why clinical labs re-test by sequencing.")
    print("\nThis tool checked for NO specific variant and knows which gene is which")
    print("only by position. It reports no carrier status, no risk, and no diagnosis,")
    print("and nothing here is a medical result. If a question about your own genetics")
    print("matters to you, that is a conversation with a clinician, not with a chip.")

    # Which genes actually have a standalone knockdown recorded. The five
    # pharmacogenes do not: they were only ever run as drug+knockdown combinations,
    # so naming them here would promise a run that does not exist.
    have_ko: set[str] = set()
    runs = HERE.parent / "web" / "data" / "_finn_runs.json"
    if runs.exists():
        try:
            have_ko = {k.split(":")[1].upper()
                       for k in json.loads(runs.read_text(encoding="utf-8"))
                       if k.startswith("ko:")}
        except Exception:
            have_ko = set()

    covered = [r["gene"] for r in rows if r["markers"] > 0 and r["gene"] in have_ko]
    no_run = [r["gene"] for r in rows if r["markers"] > 0 and r["gene"] not in have_ko]
    if covered:
        print(f"\nM6 has an in-silico CRISPRi knockdown recorded for {len(covered)} of the")
        print("genes above (" + ", ".join(covered) + "),")
        print("in web/finnish.html as run ids  ko:<gene>:s11. Those are predictions about")
        print("a K562 leukemia cell line, unrelated to your file, and a hypothesis about")
        print("cell biology rather than anything about a person.")
    if no_run:
        print(f"\nNo standalone knockdown run exists for: {', '.join(no_run)}.")
        print("The pharmacogenes were only run as drug+knockdown combinations, and that")
        print("comparison failed its own noise test, so there is nothing to point at.")

    if args.json:
        args.json.write_text(json.dumps({
            "note": ("Counts only. Contains no genotype, no allele, and no file name. "
                     "Generated by tools/dna_coverage.py."),
            "assembly": build, "assembly_source": how,
            "n_markers_total": len(markers),
            "loci_source": loci["source"], "loci_fetched_utc": loci["fetched_utc"],
            "genes": rows,
        }, indent=1), encoding="utf-8")
        print(f"\nwrote {args.json}  (counts only, no genotypes)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
