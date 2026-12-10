# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""Score M6's four features from the recorded runs. No GPU: reads _finn_runs.json.

WHY THE RUNS CAN BE RECOMBINED OFFLINE, AND THE TRAP IN DOING IT. A run reports
`atlas.moved`: gene -> LFC for every gene the model named, where LFC is
`predicted - control` = `shift + residual`. The shift is the dataset's mean-global
baseline term for that cell, identical in every run on that dataset.

It is tempting to say the shift therefore cancels in any difference between two
runs. It cancels only for a gene named in BOTH runs. A gene named in just one
contributes its full shift to the difference, and that is not a small effect: the
k562 shift vector has an L2 norm of 3.60, while two k562 runs differ by about the
same amount. Measured naively, a "difference between two knockdowns" would be
mostly a difference in which genes got named.

So every quantity here is computed on the RESIDUAL (see `lfc_map`), which is zero
for an unnamed gene by construction. The difference vectors are then exact.
Note that this departs from cellgemma-studio, which scores raw `predicted -
control`; the departure is deliberate and the page states it.

Four blocks:

  A  NOISE FLOOR, measured on founder genes. AGA at three seeds, CSTB and TYK2
     at two. Everything below is judged against this, not against intuition.

  B  FEATURE 1, rescue. Each founder LoF's top-14 |LFC| genes become the disease
     signature; every compound is scored for reversing it, with the CMap-style
     reversal score from cellgemma-studio (routers/rescue.py score_disease_reversal),
     reimplemented here. DMSO is scored too: if the vehicle ranks with the drugs,
     the ranking is not a result and the page must say so.

  C  FEATURE 2, mimicry. Same machinery pointed the other way: a compound should
     REPRODUCE a protective knockout, not reverse it.

  D  FEATURE 4, the PGx difference vector, and the measurement that decides
     whether it may be shown as a result at all:
         is  ||LFC(drug+KO) - LFC(drug)||  bigger than
             ||LFC(drug, seed a) - LFC(drug, seed b)||  ?
     The concatenated two-perturbation prompt is not a format the model was
     trained on, so if the answer is no, the difference vector is sampling noise.

Run:
    E:\\_dev\\_llm_tools\\brainscope\\.venv\\Scripts\\python.exe bake\\13_finnish_analysis.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "web" / "data" / "_finn_runs.json"
OUT = ROOT / "web" / "data" / "finn_lab.json"

TOP_K = 14          # signature size, as cellgemma-studio uses
HERITAGE = ["AGA", "CSTB", "AIRE", "PPT1", "CLN3", "CLN5", "BCS1L", "TRIM37",
            "NPHS1", "SLC26A2", "POLG", "CHCHD10", "C9ORF72", "RS1", "CLRN1"]
PROTECTIVE = ["TYK2", "PCSK9", "ANGPTL3", "APOC3", "IFIH1", "SLC30A8", "IL33", "GPR75"]
PGX = ["SLCO1B1", "CYP2C19", "CYP2D6", "DPYD", "TPMT"]
DRUG_IDS = ["panobinostat", "vorinostat", "bortezomib", "rapamycin", "ruxolitinib",
            "dexamethasone", "decitabine", "venetoclax", "alpelisib", "olaparib", "dmso"]


SHIFT_FILE = ROOT / "web" / "data" / "_baseline_shift.json"


def load() -> dict:
    if not RUNS.exists():
        raise SystemExit(f"no runs yet: {RUNS}")
    return json.loads(RUNS.read_text(encoding="utf-8"))


def load_shift() -> dict[str, dict[str, float]]:
    if not SHIFT_FILE.exists():
        raise SystemExit(f"run bake/14_baseline_shift.py first: {SHIFT_FILE} missing")
    return json.loads(SHIFT_FILE.read_text(encoding="utf-8"))["shift"]


SHIFT = load_shift()


def lfc_map(run: dict) -> dict[str, float]:
    """Gene -> the PERTURBATION-SPECIFIC response, i.e. the Stage 2 residual.

    A run's reported LFC is `predicted - control` = `shift + residual`, where the
    shift is `max(0, ctrl + mean_delta_global) - ctrl`: a per-dataset, per-cell
    constant that is identical in every run and says nothing about the
    perturbation. It is subtracted here, for two reasons that are not cosmetic.

    First, the k562 shift vector has an L2 norm of 3.60 and the difference between
    two k562 runs is of the same order, so leaving it in means a "difference
    between two knockdowns" is mostly a difference in which genes happened to be
    NAMED, with each unnamed gene contributing its full shift. Second, the rescue
    screen compares a k562 signature against tahoe drug responses, and those are
    two different shift vectors; subtracting each removes a dataset artefact that
    would otherwise be read as biology.

    This differs from cellgemma-studio, which scores raw `predicted - control`.
    The page says so.
    """
    ds = run["request"]["dataset"]
    sh = SHIFT.get(ds, {})
    return {m["gene"]: float(m["lfc"]) - sh.get(m["gene"], 0.0)
            for m in run["result"]["atlas"]["moved"]}


def updown(run: dict) -> tuple[set[str], set[str]]:
    """Up and down sets by the sign of the residual, not of the reported LFC.

    The residual is the decoder's own output for that gene, so its sign follows
    the model's `+GENE` / `-GENE` declaration directly. The reported LFC adds the
    baseline shift, which can flip the sign of a weakly-moved gene for reasons
    that have nothing to do with the perturbation.
    """
    m = lfc_map(run)
    return ({g for g, v in m.items() if v > 0}, {g for g, v in m.items() if v < 0})


def jac(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def diff_norm(a: dict[str, float], b: dict[str, float]) -> tuple[float, float, int]:
    """L2 norm of a - b over the union, plus cosine over the union and its size.

    Genes absent from one run contribute their full LFC from the other, which is
    correct: the absent gene's residual is zero, and the baseline term cancels.
    """
    keys = set(a) | set(b)
    va = np.array([a.get(k, 0.0) for k in keys])
    vb = np.array([b.get(k, 0.0) for k in keys])
    d = float(np.linalg.norm(va - vb))
    den = float(np.linalg.norm(va) * np.linalg.norm(vb))
    cos = float(np.dot(va, vb) / den) if den > 1e-12 else 0.0
    return d, cos, len(keys)


def signature(run: dict, top_k: int = TOP_K) -> list[dict]:
    m = lfc_map(run)
    ranked = sorted(m.items(), key=lambda kv: -abs(kv[1]))[:top_k]
    return [{"gene": g, "disease_lfc": round(v, 4)} for g, v in ranked]


def reversal(target: list[dict], drug: dict[str, float]) -> dict:
    """CMap-style reversal score, after cellgemma-studio routers/rescue.py."""
    wsum = tw = 0.0
    rescued = matched = 0
    orig: list[float] = []
    resid: list[float] = []
    dv: list[float] = []
    pv: list[float] = []
    details: list[dict] = []
    for item in target:
        g, d = item["gene"], float(item["disease_lfc"])
        if g not in drug:
            details.append({"gene": g, "disease_lfc": round(d, 4), "drug_lfc": 0.0,
                            "rescued": False, "in_drug_run": False})
            continue
        matched += 1
        p = drug[g]
        if d * p < -0.005:
            rescued += 1
        oppose = -1.0 if d >= 0 else 1.0
        w = max(0.1, abs(d))
        wsum += math.tanh(p * oppose * 2.5) * w
        tw += w
        orig.append(abs(d))
        resid.append(abs(d + p))
        dv.append(d)
        pv.append(p)
        details.append({"gene": g, "disease_lfc": round(d, 4), "drug_lfc": round(p, 4),
                        "rescued": d * p < -0.005, "in_drug_run": True})
    score = max(-100.0, min(100.0, (wsum / tw * 100.0) if tw > 0 else 0.0))
    cos = 0.0
    if dv:
        a, b = np.array(dv), np.array(pv)
        den = float(np.linalg.norm(a) * np.linalg.norm(b))
        cos = float(-np.dot(a, b) / den) if den > 1e-8 else 0.0
    ob = float(np.mean(orig)) if orig else 0.0
    mr = float(np.mean(resid)) if resid else 0.0
    return {
        "reversal_score": round(score, 2),
        "matched_genes": matched, "rescued_genes": rescued,
        "rescue_rate": round(rescued / matched, 4) if matched else 0.0,
        "residual_reduction_pct": round(((ob - mr) / ob * 100.0) if ob > 1e-8 else 0.0, 2),
        "cosine_reversal": round(cos, 4),
        "gene_details": details,
    }


def main() -> None:
    R = load()
    print(f"{len(R)} runs loaded\n")

    def need(key: str) -> dict | None:
        return R.get(key)

    out: dict = {}

    # ---------------- A. noise floor on founder genes ----------------
    print("=== A. NOISE FLOOR (founder genes, same KO, different seed) ===")
    noise_rows = []
    for gene, seeds in (("AGA", [11, 12, 13]), ("CSTB", [11, 12]), ("TYK2", [11, 12])):
        for i in range(len(seeds)):
            for j in range(i + 1, len(seeds)):
                a, b = need(f"ko:{gene.lower()}:s{seeds[i]}"), need(f"ko:{gene.lower()}:s{seeds[j]}")
                if not a or not b:
                    continue
                ua, da = updown(a)
                ub, db = updown(b)
                d, cos, n = diff_norm(lfc_map(a), lfc_map(b))
                noise_rows.append({
                    "kind": "same KO, different seed", "a": f"{gene} s{seeds[i]}",
                    "b": f"{gene} s{seeds[j]}", "gene": gene,
                    "jaccard_up": round(jac(ua, ub), 4), "jaccard_down": round(jac(da, db), 4),
                    "diff_norm": round(d, 4), "cosine": round(cos, 4), "union_genes": n,
                })
                print(f"  {gene:<8} s{seeds[i]} vs s{seeds[j]}   up J {jac(ua, ub):.3f} "
                      f"down J {jac(da, db):.3f}   ||diff|| {d:9.3f}   cos {cos:+.3f}")

    print("\n  different founder KOs (must beat the rows above to mean anything):")
    cross_rows = []
    pairs = [("AGA", "CSTB"), ("AGA", "PPT1"), ("PPT1", "CLN3"), ("CLN3", "CLN5"),
             ("POLG", "BCS1L"), ("AGA", "POLG"), ("TYK2", "IFIH1"), ("PCSK9", "ANGPTL3"),
             ("AGA", "TYK2")]
    for ga, gb in pairs:
        a, b = need(f"ko:{ga.lower()}:s11"), need(f"ko:{gb.lower()}:s11")
        if not a or not b:
            continue
        ua, da = updown(a)
        ub, db = updown(b)
        d, cos, n = diff_norm(lfc_map(a), lfc_map(b))
        cross_rows.append({
            "kind": "two different KOs", "a": ga, "b": gb,
            "jaccard_up": round(jac(ua, ub), 4), "jaccard_down": round(jac(da, db), 4),
            "diff_norm": round(d, 4), "cosine": round(cos, 4), "union_genes": n,
        })
        print(f"  {ga:<8} vs {gb:<8}      up J {jac(ua, ub):.3f} "
              f"down J {jac(da, db):.3f}   ||diff|| {d:9.3f}   cos {cos:+.3f}")

    self_up = [r["jaccard_up"] for r in noise_rows]
    self_dn = [r["jaccard_down"] for r in noise_rows]
    cross_up = [r["jaccard_up"] for r in cross_rows]
    cross_dn = [r["jaccard_down"] for r in cross_rows]
    floor = {
        "self_jaccard_up_mean": round(float(np.mean(self_up)), 4) if self_up else None,
        "self_jaccard_up_min": round(float(np.min(self_up)), 4) if self_up else None,
        "self_jaccard_up_max": round(float(np.max(self_up)), 4) if self_up else None,
        "self_jaccard_down_mean": round(float(np.mean(self_dn)), 4) if self_dn else None,
        "cross_jaccard_up_mean": round(float(np.mean(cross_up)), 4) if cross_up else None,
        "cross_jaccard_down_mean": round(float(np.mean(cross_dn)), 4) if cross_dn else None,
        "self_diff_norm_mean": round(float(np.mean([r["diff_norm"] for r in noise_rows])), 4) if noise_rows else None,
        "self_diff_norm_min": round(float(np.min([r["diff_norm"] for r in noise_rows])), 4) if noise_rows else None,
        "self_diff_norm_max": round(float(np.max([r["diff_norm"] for r in noise_rows])), 4) if noise_rows else None,
    }
    # A mean-vs-mean comparison hides the cases that matter. The question for each
    # PAIR of different knockdowns is whether that pair is more different from each
    # other than one knockdown is from ITSELF at another seed. Pairs that are not
    # are knockdowns the model does not tell apart, exactly as MYC and TP53 were not.
    if self_up and cross_up:
        self_lo = float(np.min(self_up))
        self_hi = float(np.max(self_up))
        indistinct: list[dict] = []
        for r in cross_rows:
            # overlapping each other at least as much as a run overlaps its own
            # re-sample means the difference between the two genes is not resolved
            if r["jaccard_up"] >= self_lo or r["diff_norm"] <= floor["self_diff_norm_max"]:
                indistinct.append({
                    "a": r["a"], "b": r["b"], "jaccard_up": r["jaccard_up"],
                    "diff_norm": r["diff_norm"],
                    "by_jaccard": r["jaccard_up"] >= self_lo,
                    "by_norm": r["diff_norm"] <= floor["self_diff_norm_max"],
                })
        floor["self_jaccard_up_range"] = [round(self_lo, 4), round(self_hi, 4)]
        floor["n_cross_pairs"] = len(cross_rows)
        floor["n_indistinct_pairs"] = len(indistinct)
        floor["indistinct_pairs"] = indistinct
        floor["ko_identity_separates"] = bool(len(indistinct) == 0)
        print(f"\n  re-sampling the SAME knockdown gives up-Jaccard {self_lo:.3f}-{self_hi:.3f}"
              f" and ||diff|| up to {floor['self_diff_norm_max']:.3f}")
        print(f"  of {len(cross_rows)} different-knockdown pairs, {len(indistinct)} are NOT "
              f"resolved beyond that floor:")
        for p in indistinct:
            why = " + ".join([w for w, on in (("jaccard", p["by_jaccard"]),
                                              ("norm", p["by_norm"])) if on])
            print(f"      {p['a']:<9} vs {p['b']:<9} up J {p['jaccard_up']:.3f}"
                  f"  ||diff|| {p['diff_norm']:.3f}   [{why}]")
        if indistinct:
            print("  -> for these gene pairs, a per-gene claim is not supported. The page says so.")
    out["noise"] = {"replicates": noise_rows, "cross": cross_rows, "floor": floor}

    # ---------------- gene-space overlap, k562 vs tahoe ----------------
    a = need("ko:aga:s11")
    d0 = need("drug:dmso:s11")
    if a and d0:
        ka, kb = set(lfc_map(a)), set(lfc_map(d0))
        out["space"] = {
            "k562_named": len(ka), "tahoe_named": len(kb),
            "shared": len(ka & kb), "jaccard": round(jac(ka, kb), 4),
        }
        print(f"\n  k562 KO named {len(ka)} genes, tahoe vehicle named {len(kb)}, "
              f"{len(ka & kb)} shared: rescue scoring crosses two decoders and two gene spaces.")

    # ---------------- B. feature 1, rescue ----------------
    print("\n=== B. FEATURE 1: founder LoF -> drug rescue ===")
    drugs = {d: need(f"drug:{d}:s11") for d in DRUG_IDS}
    drugs = {k: v for k, v in drugs.items() if v}
    if not drugs:
        print("  no compound runs recorded yet; features 1 and 2 are skipped this pass.")
    heritage_rows = []
    for gene in HERITAGE:
        run = need(f"ko:{gene.lower()}:s11")
        if not run:
            continue
        sig = signature(run)
        scored = []
        for did, drun in drugs.items():
            s = reversal(sig, lfc_map(drun))
            scored.append({"drug": did, **s})
        if not scored:
            continue
        scored.sort(key=lambda r: -r["reversal_score"])
        vehicle = next((s for s in scored if s["drug"] == "dmso"), None)
        vrank = next((i + 1 for i, s in enumerate(scored) if s["drug"] == "dmso"), None)
        res = run["result"]
        heritage_rows.append({
            "gene": gene, "signature": sig,
            "n_up": res["n_up_unique"], "n_down": res["n_down_unique"],
            "n_placed": res["atlas"]["n_moved_total"],
            "generate_seconds": res["generate_seconds"],
            "prompt_tokens": res["prompt_tokens"],
            "programs": res["programs"][:5],
            "islands": res["atlas"]["islands"][:5],
            "ranked": scored,
            "vehicle_score": vehicle["reversal_score"] if vehicle else None,
            "vehicle_rank": vrank, "n_candidates": len(scored),
        })
        top = scored[0]
        print(f"  {gene:<9} best {top['drug']:<14} {top['reversal_score']:+7.2f}   "
              f"vehicle DMSO {vehicle['reversal_score']:+7.2f} (rank {vrank}/{len(scored)})"
              if vehicle else f"  {gene:<9} best {top['drug']} {top['reversal_score']:+.2f}")
    out["heritage"] = heritage_rows

    # How much evidence is each score actually standing on? The signature comes from
    # a k562 run and the compounds from tahoe, and those two gene spaces barely
    # overlap, so most signature genes are simply absent from the drug run and the
    # score is computed over whatever is left. Recorded per gene, because a reversal
    # score built on one matched gene is not the same object as one built on six.
    def match_stats(rows: list[dict]) -> dict:
        per = []
        for r in rows:
            ms = [x["matched_genes"] for x in r["ranked"]]
            best = r["ranked"][0]
            per.append({
                "gene": r["gene"],
                "matched_min": int(min(ms)), "matched_max": int(max(ms)),
                "matched_median": float(np.median(ms)),
                "best_drug_matched": int(best["matched_genes"]),
                "best_drug_rescued": int(best.get("rescued_genes",
                                                  best.get("concordant_genes", 0))),
                "signature_size": len(r["signature"]),
            })
        allmed = [p["matched_median"] for p in per]
        return {
            "per_gene": per,
            "median_matched": round(float(np.median(allmed)), 2) if allmed else 0.0,
            "signature_size": TOP_K,
            "n_thin": sum(1 for p in per if p["best_drug_matched"] <= 3),
            "n_total": len(per),
        }

    if heritage_rows:
        hs = match_stats(heritage_rows)
        out["heritage_match"] = hs
        print(f"\n  EVIDENCE PER SCORE: of {TOP_K} signature genes, the median run matched "
              f"{hs['median_matched']:.0f} in the compound runs; the winning compound "
              f"matched 3 or fewer for {hs['n_thin']}/{hs['n_total']} founder genes.")
        print("  The k562 and tahoe gene spaces share only "
              f"{out.get('space', {}).get('shared', '?')} of ~350 named genes, which is why.")
    if heritage_rows:
        beat = sum(1 for r in heritage_rows if r["vehicle_rank"] and r["vehicle_rank"] <= 3)
        print(f"\n  DMSO vehicle lands in the top 3 for {beat}/{len(heritage_rows)} founder genes."
              f"  {'The ranking is not separating drug from vehicle.' if beat > len(heritage_rows) / 3 else ''}")
        out["heritage_vehicle_top3"] = beat

    # ---------------- C. feature 2, mimicry ----------------
    print("\n=== C. FEATURE 2: FinnGen protective KO -> chemical mimicry ===")
    prot_rows = []
    for gene in PROTECTIVE:
        run = need(f"ko:{gene.lower()}:s11")
        if not run:
            continue
        sig = signature(run)
        # mimicry is reversal with the sign flipped: reproduce, do not oppose
        flipped = [{"gene": s["gene"], "disease_lfc": -s["disease_lfc"]} for s in sig]
        scored = []
        for did, drun in drugs.items():
            s = reversal(flipped, lfc_map(drun))
            scored.append({"drug": did, "mimicry_score": s["reversal_score"],
                           "concordant_genes": s["rescued_genes"],
                           "matched_genes": s["matched_genes"],
                           "concordance": s["rescue_rate"],
                           "cosine_mimicry": s["cosine_reversal"],
                           "gene_details": s["gene_details"]})
        if not scored:
            continue
        scored.sort(key=lambda r: -r["mimicry_score"])
        vehicle = next((s for s in scored if s["drug"] == "dmso"), None)
        vrank = next((i + 1 for i, s in enumerate(scored) if s["drug"] == "dmso"), None)
        res = run["result"]
        prot_rows.append({
            "gene": gene, "signature": sig,
            "n_up": res["n_up_unique"], "n_down": res["n_down_unique"],
            "n_placed": res["atlas"]["n_moved_total"],
            "generate_seconds": res["generate_seconds"],
            "programs": res["programs"][:5], "islands": res["atlas"]["islands"][:5],
            "ranked": scored, "vehicle_score": vehicle["mimicry_score"] if vehicle else None,
            "vehicle_rank": vrank, "n_candidates": len(scored),
        })
        top = scored[0]
        print(f"  {gene:<9} best {top['drug']:<14} {top['mimicry_score']:+7.2f}   "
              f"vehicle DMSO {vehicle['mimicry_score']:+7.2f} (rank {vrank}/{len(scored)})"
              if vehicle else "")
    out["protective"] = prot_rows
    if prot_rows:
        beat = sum(1 for r in prot_rows if r["vehicle_rank"] and r["vehicle_rank"] <= 3)
        out["protective_vehicle_top3"] = beat
        ps = match_stats(prot_rows)
        out["protective_match"] = ps
        print(f"\n  DMSO vehicle in the top 3 for {beat}/{len(prot_rows)} protective genes.")
        print(f"  EVIDENCE PER SCORE: median {ps['median_matched']:.0f} of {TOP_K} signature "
              f"genes matched; winning compound matched 3 or fewer for "
              f"{ps['n_thin']}/{ps['n_total']} genes.")
        if beat > len(prot_rows) / 3:
            print("  -> the vehicle is competitive with the compounds. Feature 2's ranking "
                  "is not separating chemistry from solvent, and the page says so.")

    # ---------------- D. feature 4, PGx difference vector ----------------
    print("\n=== D. FEATURE 4: PGx difference vector vs its own noise floor ===")
    base = {s: need(f"drug:rapamycin:s{s}") for s in (11, 12, 13)}
    base = {k: v for k, v in base.items() if v}
    pgx_noise = []
    for i in (11, 12, 13):
        for j in (11, 12, 13):
            if i >= j or i not in base or j not in base:
                continue
            d, cos, n = diff_norm(lfc_map(base[i]), lfc_map(base[j]))
            ua, da = updown(base[i])
            ub, db = updown(base[j])
            pgx_noise.append({"a": f"rapamycin s{i}", "b": f"rapamycin s{j}",
                              "diff_norm": round(d, 4), "cosine": round(cos, 4),
                              "jaccard_up": round(jac(ua, ub), 4),
                              "jaccard_down": round(jac(da, db), 4), "union_genes": n})
            print(f"  NOISE   rapamycin s{i} vs s{j}            ||diff|| {d:9.3f}  cos {cos:+.3f}"
                  f"  up J {jac(ua, ub):.3f}")
    noise_mean = float(np.mean([r["diff_norm"] for r in pgx_noise])) if pgx_noise else None
    noise_max = float(np.max([r["diff_norm"] for r in pgx_noise])) if pgx_noise else None

    pgx_rows = []
    ref = base.get(11)
    for gene in PGX:
        c = need(f"combo:rapamycin+{gene.lower()}:s11")
        if not c or not ref:
            continue
        d, cos, n = diff_norm(lfc_map(c), lfc_map(ref))
        ua, da = updown(c)
        ub, db = updown(ref)
        ratio = d / noise_mean if noise_mean else None
        top = sorted(((g, lfc_map(c).get(g, 0.0) - lfc_map(ref).get(g, 0.0))
                      for g in set(lfc_map(c)) | set(lfc_map(ref))),
                     key=lambda kv: -abs(kv[1]))[:25]
        pgx_rows.append({
            "gene": gene, "diff_norm": round(d, 4), "cosine": round(cos, 4),
            "union_genes": n, "jaccard_up": round(jac(ua, ub), 4),
            "jaccard_down": round(jac(da, db), 4),
            "signal_to_noise": round(ratio, 3) if ratio else None,
            "above_noise": bool(noise_max and d > noise_max),
            "n_up": c["result"]["n_up_unique"], "n_down": c["result"]["n_down_unique"],
            "generate_seconds": c["result"]["generate_seconds"],
            "programs": c["result"]["programs"][:5],
            "top_shifted": [{"gene": g, "delta": round(v, 4),
                             "lfc_drug": round(lfc_map(ref).get(g, 0.0), 4),
                             "lfc_combo": round(lfc_map(c).get(g, 0.0), 4)} for g, v in top],
        })
        print(f"  SIGNAL  rapamycin + {gene:<9} KO vs drug   ||diff|| {d:9.3f}  cos {cos:+.3f}"
              f"  S/N {ratio:.2f}" if ratio else "")

    # combo self-noise, and whether two different PGx genes differ from each other
    combo_self = None
    c11, c12 = need("combo:rapamycin+slco1b1:s11"), need("combo:rapamycin+slco1b1:s12")
    if c11 and c12:
        d, cos, n = diff_norm(lfc_map(c11), lfc_map(c12))
        combo_self = {"a": "combo SLCO1B1 s11", "b": "combo SLCO1B1 s12",
                      "diff_norm": round(d, 4), "cosine": round(cos, 4), "union_genes": n}
        print(f"  NOISE   combo SLCO1B1 s11 vs s12         ||diff|| {d:9.3f}  cos {cos:+.3f}")

    combo_cross = []
    for i in range(len(PGX)):
        for j in range(i + 1, len(PGX)):
            a, b = need(f"combo:rapamycin+{PGX[i].lower()}:s11"), need(f"combo:rapamycin+{PGX[j].lower()}:s11")
            if not a or not b:
                continue
            d, cos, n = diff_norm(lfc_map(a), lfc_map(b))
            combo_cross.append({"a": PGX[i], "b": PGX[j], "diff_norm": round(d, 4),
                                "cosine": round(cos, 4), "union_genes": n})

    sig_norms = [r["diff_norm"] for r in pgx_rows]
    verdict = None
    if sig_norms and noise_max:
        n_above = sum(1 for v in sig_norms if v > noise_max)
        verdict = {
            "noise_mean": round(noise_mean, 4), "noise_max": round(noise_max, 4),
            "signal_mean": round(float(np.mean(sig_norms)), 4),
            "signal_min": round(float(np.min(sig_norms)), 4),
            "signal_max": round(float(np.max(sig_norms)), 4),
            "n_above_noise_max": n_above, "n_genes": len(sig_norms),
            "mean_signal_to_noise": round(float(np.mean(sig_norms)) / noise_mean, 3),
            "is_signal": bool(n_above == len(sig_norms)),
        }
        print(f"\n  VERDICT: {n_above}/{len(sig_norms)} difference vectors exceed the largest "
              f"re-sampling difference. mean S/N = {verdict['mean_signal_to_noise']:.2f}")
        print(f"  -> the difference vector is {'SIGNAL' if verdict['is_signal'] else 'NOT separable from noise'}")
    out["pgx"] = {"noise": pgx_noise, "combo_self_noise": combo_self,
                  "combo_cross": combo_cross, "genes": pgx_rows, "verdict": verdict}

    # The compound library as gene -> LFC, written out in full. The page needs this
    # to screen a LIVE knockdown against the recorded compounds without re-running
    # them. Reconstructing it from the scored `gene_details` would only recover the
    # 14 signature genes of each recorded knockdown, so a live run whose signature
    # named anything else would silently score against a hole.
    out["drug_lfc"] = {did: {g: round(v, 4) for g, v in lfc_map(run).items()}
                       for did, run in drugs.items()}
    out["drug_meta"] = {did: {
        "name": run["request"].get("drug_name", did),
        "concentration": run["request"].get("concentration", ""),
        "n_genes": len(lfc_map(run)),
        "generate_seconds": run["result"]["generate_seconds"],
    } for did, run in drugs.items()}
    if drugs:
        sizes = [len(lfc_map(r)) for r in drugs.values()]
        print(f"\n  compound library written out: {len(drugs)} compounds, "
              f"{min(sizes)}-{max(sizes)} genes each")

    out["drugs_run"] = sorted(drugs)
    out["budget_tokens"] = 700
    out["n_runs"] = len(R)
    OUT.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(f"\nwrote {OUT}  ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
