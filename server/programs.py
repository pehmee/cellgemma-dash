# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""Curated transcriptional programmes, for reading a prediction as biology.

The atlas islands are *gene families* — ZNF, OR, KRT — because that is what an
unsupervised layout can label from symbols alone. Families are not what a
perturbation moves. The first real test of this tool, a MYC knockdown in K562,
made that obvious: the model correctly produced a collapsing nucleolar programme
(NOLC1, NCL, NPM1, RRP1B) and a rising erythroid one (HBZ, HBG1, ALAS2, HEMGN),
and the island scorer saw neither, because neither is a symbol family.

So programmes are curated here by hand and kept small and defensible. Membership
is by exact symbol, or by prefix where the family genuinely is the programme
(RPL/RPS for the cytoplasmic ribosome, NDUF/COX/UQCR/ATP5 for OXPHOS).

These are standard, well-established gene sets. They are a reading aid, not a
statistical enrichment test: `fraction` says how much of a programme the model
touched, and `mean_lfc` which way it moved it.
"""

from __future__ import annotations

PROGRAMS: dict[str, dict] = {
    "Erythroid differentiation": {
        "genes": ["HBB", "HBA1", "HBA2", "HBG1", "HBG2", "HBZ", "HBD", "HBE1", "ALAS2",
                  "SLC25A37", "HEMGN", "GYPA", "GYPB", "GYPC", "HMBS", "BLVRB", "AHSP",
                  "KLF1", "EPB42", "UROS", "UROD", "FECH", "TFRC", "SLC4A1"],
        "note": "haemoglobins, haem synthesis and red-cell membrane; the K562 differentiation programme",
    },
    "Ribosome biogenesis (nucleolar)": {
        "genes": ["NCL", "NPM1", "NOLC1", "RRP1B", "RRP9", "FBL", "DDX21", "RRS1", "BOP1",
                  "PES1", "WDR12", "GNL3", "NIFK", "UTP20", "POLR1A", "POLR1B", "NOP56",
                  # MKI67IP used to sit here too: it is the old symbol for NIFK, which
                  # is already in this list, so it never matched anything.
                  "NOP58", "GAR1", "DKC1", "BYSL", "PPAN"],
        "note": "the nucleolar machinery MYC drives directly",
    },
    "Cytoplasmic ribosome": {
        "prefixes": ["RPL", "RPS"],
        # The prefix matches 102 symbols in the model's vocabulary, and 14 of them are
        # not ribosomal proteins: the S6 kinases (RPS6KA1-A6, RPS6KB1/2, RPS6KC1,
        # RPS6KL1) are signalling enzymes, RPS19BP1 is a SIRT1 regulator, and three
        # are readthrough transcripts that merge a ribosomal gene with its neighbour.
        # Without these exclusions a kinase response scores as ribosome biogenesis.
        "exclude_prefixes": ["RPS6K", "RPS19BP"],
        "excludes": ["RPL17-C18ORF32", "RPL36A-HNRNPH2", "RPS10-NUDT3"],
        "note": "the 88 structural ribosomal proteins; distinct from the nucleolar programme above",
    },
    "Interferon response": {
        "genes": ["IFIT1", "IFIT2", "IFIT3", "IFIT5", "ISG15", "ISG20", "MX1", "MX2",
                  "OAS1", "OAS2", "OAS3", "OASL", "STAT1", "STAT2", "IRF7", "IRF9",
                  # RIGI was written DDX58 here, a symbol the model's vocabulary does
                  # not carry, so the sensor that names this pathway never scored.
                  "IFI6", "IFI27", "IFI44", "IFI44L", "IFIH1", "RIGI", "DDX60", "XAF1",
                  "BST2", "RSAD2", "CMPK2", "EIF2AK2", "PARP9", "PARP14", "SP110", "PLSCR1"],
        "note": "type I/II interferon-stimulated genes",
    },
    "Heat shock / proteostasis": {
        "genes": ["HSPA1A", "HSPA1B", "HSPA8", "HSPA4", "HSP90AA1", "HSP90AB1", "HSPB1",
                  "DNAJA1", "DNAJB1", "DNAJB6", "HSPE1", "HSPD1", "BAG3", "HSPH1",
                  "CCT2", "CCT5", "CCT6A", "CCT7", "TCP1"],
        "note": "chaperones and the chaperonin complex",
    },
    "Cell cycle (G2/M)": {
        "genes": ["CCNB1", "CCNB2", "CDK1", "PLK1", "AURKA", "AURKB", "BUB1", "BUB1B",
                  "TOP2A", "MKI67", "CCNA2", "CDC20", "UBE2C", "KIF11", "KIF23", "CENPF",
                  "CENPE", "NUSAP1", "TPX2", "PTTG1"],
        "note": "mitotic machinery",
    },
    "p53 / DNA damage": {
        "genes": ["CDKN1A", "MDM2", "GADD45A", "BAX", "SESN1", "SESN2", "TP53I3", "RRM2B",
                  "BTG2", "ZMAT3", "TNFRSF10B", "TP53INP1", "FAS", "PLK3", "TRIAP1"],
        "note": "canonical p53 transcriptional targets",
    },
    "Unfolded protein response": {
        "genes": ["DDIT3", "ATF4", "ATF3", "HSPA5", "XBP1", "TRIB3", "ASNS", "CHAC1",
                  "PPP1R15A", "EIF4EBP1", "SLC7A11", "CEBPB", "NUPR1", "VEGFA"],
        "note": "ATF4 / CHOP integrated stress response",
    },
    "Cholesterol / SREBP": {
        "genes": ["HMGCR", "HMGCS1", "LDLR", "INSIG1", "SQLE", "FDFT1", "IDI1", "MVD",
                  "MVK", "DHCR7", "DHCR24", "MSMO1", "LSS", "CYP51A1", "FDPS", "ACAT2"],
        "note": "sterol biosynthesis, a classic statin and SREBP readout",
    },
    "Hypoxia / glycolysis": {
        "genes": ["VEGFA", "SLC2A1", "PGK1", "LDHA", "CA9", "ADM", "BNIP3", "BNIP3L",
                  "NDRG1", "EGLN3", "P4HA1", "PDK1", "ALDOA", "ENO1", "PFKFB3", "HK2"],
        "note": "HIF-driven programme",
    },
    "NF-kB / inflammatory": {
        "genes": ["NFKBIA", "NFKB1", "NFKB2", "TNFAIP3", "CXCL8", "IL1B", "IL6", "CCL2",
                  "RELB", "BIRC3", "ICAM1", "SOD2", "TRAF1", "CD83", "PLAU", "SERPINE1"],
        "note": "canonical NF-kB targets",
    },
    "Oxidative phosphorylation": {
        "prefixes": ["NDUF", "UQCR", "ATP5", "COX4", "COX5", "COX6", "COX7", "COX8"],
        "genes": ["SDHA", "SDHB", "CYCS", "MT-CO1", "MT-CO2", "MT-CO3", "MT-ATP6",
                  "MT-ND1", "MT-ND2", "MT-ND4", "MT-CYB"],
        "note": "respiratory chain, nuclear- and mitochondrially-encoded",
    },
    "Apoptosis": {
        "genes": ["BAX", "BAK1", "BBC3", "PMAIP1", "BID", "BCL2L11", "CASP3", "CASP7",
                  "CASP8", "CASP9", "APAF1", "DIABLO", "BCL2", "MCL1", "BCL2L1", "BIRC5"],
        "note": "intrinsic pathway, both arms",
    },
    "MYC targets": {
        "genes": ["NPM1", "NCL", "NOLC1", "SRM", "ODC1", "CAD", "CDK4", "TFRC", "EIF4E",
                  "EIF4A1", "RPLP0", "PPAT", "SHMT1", "MTHFD2", "PHB1", "SLC7A5", "SLC1A5"],
        "note": "direct MYC-activated targets; overlaps the nucleolar set by design",
    },
    "Histone / chromatin": {
        # "HIST" was listed as a sixth prefix and matched nothing: the vocabulary uses
        # the current names (H1-2), not the HIST1H1C generation.
        "prefixes": ["H1-", "H2AC", "H2BC", "H3C", "H4C"],
        "note": "replication-dependent histones, a proxy for S-phase",
    },
}


def membership(symbols: list[str]) -> dict[str, set[str]]:
    """Resolve each programme to the genes present in this prediction's gene space."""
    out: dict[str, set[str]] = {}
    pool = set(symbols)
    for name, spec in PROGRAMS.items():
        members = {g for g in spec.get("genes", []) if g in pool}
        for pre in spec.get("prefixes", []):
            members |= {s for s in pool if s.startswith(pre)}
        # A prefix is a blunt instrument: it catches every symbol that merely starts
        # the same way, so a family that is genuinely a programme still needs the
        # look-alikes taken back out. Exclusions run after the prefixes, never before.
        members -= set(spec.get("excludes", []))
        for pre in spec.get("exclude_prefixes", []):
            members -= {s for s in members if s.startswith(pre)}
        if members:
            out[name] = members
    return out


def score(moved: dict[str, float], members: dict[str, set[str]], min_hits: int = 3) -> list[dict]:
    """Score each programme against the genes the model actually moved.

    `moved` maps gene -> log fold change, and holds ONLY genes the model named,
    so `fraction` is the share of the programme the model chose to touch.
    """
    rows = []
    for name, genes in members.items():
        hits = [(g, moved[g]) for g in genes if g in moved]
        if len(hits) < min_hits:
            continue
        vals = [v for _, v in hits]
        up = sum(1 for v in vals if v > 0)
        hits.sort(key=lambda t: -abs(t[1]))
        rows.append({
            "program": name,
            "note": PROGRAMS[name]["note"],
            "n_moved": len(hits),
            "program_size": len(genes),
            "fraction": round(len(hits) / len(genes), 3),
            "mean_lfc": round(sum(vals) / len(vals), 4),
            "n_up": up,
            "n_down": len(vals) - up,
            "coherence": round(abs(up - (len(vals) - up)) / len(vals), 3),
            "top": [{"gene": g, "lfc": round(v, 4)} for g, v in hits[:8]],
        })
    # A programme matters here when it moved coherently and the model touched a lot of it.
    rows.sort(key=lambda r: -(abs(r["mean_lfc"]) * r["coherence"] * (r["fraction"] ** 0.5)))
    return rows
