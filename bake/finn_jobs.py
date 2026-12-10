# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""The single definition of M6's GPU workload, shared by two runners.

bake/11_finnish_runs.py drives the local FastAPI server; colab/finngemma_colab.ipynb
drives server/core.py's Engine directly on a Colab A100. Both import this module,
so the two cannot drift apart and a run recorded on either machine is the same
computation with the same name.

Panels are copied from cellgemma-studio/backend/cellgemma_core/finnish_genomics.py
and compound SMILES from cellgemma-studio/backend/cellgemma_core/datasets.py.
Nothing here is written from memory.
"""

from __future__ import annotations

from typing import Callable

BUDGET = 700   # the budget the rest of the atlas uses; part of the method
CELL = 0

HERITAGE = ["AGA", "CSTB", "AIRE", "PPT1", "CLN3", "CLN5", "BCS1L", "TRIM37",
            "NPHS1", "SLC26A2", "POLG", "CHCHD10", "C9ORF72", "RS1", "CLRN1"]
PROTECTIVE = ["TYK2", "PCSK9", "ANGPTL3", "APOC3", "IFIH1", "SLC30A8", "IL33", "GPR75"]
PGX = ["SLCO1B1", "CYP2C19", "CYP2D6", "DPYD", "TPMT"]

# (id, display name, mechanism, SMILES, concentration)
DRUGS: list[tuple[str, str, str, str, str]] = [
    ("panobinostat", "Panobinostat", "Pan-HDAC inhibitor",
     "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", "0.5 uM"),
    ("vorinostat", "Vorinostat", "HDAC inhibitor (class I/II)",
     "O=C(CCCCCCC(=O)Nc1ccccc1)NO", "1.0 uM"),
    ("bortezomib", "Bortezomib", "26S proteasome inhibitor",
     "CC(C)C[C@H](NC(=O)[C@H](Cc1ccccc1)NC(=O)c2cnccn2)B(O)O", "0.1 uM"),
    ("rapamycin", "Sirolimus (Rapamycin)", "mTORC1 inhibitor",
     "CO[C@@H]1C[C@H]2CC[C@@H](C)[C@@](O)(O2)C(=O)C(=O)N2CCCC[C@H]2C(=O)O[C@H]"
     "([C@H](C)C[C@@H]2CC[C@@H](O)[C@H](OC)C2)CC(=O)[C@H](C)/C=C(\\C)[C@@H](O)"
     "[C@@H](OC)C(=O)[C@H](C)C[C@H](C)/C=C/C=C/C=C/1C", "0.5 uM"),
    ("ruxolitinib", "Ruxolitinib", "JAK1/2 inhibitor",
     "N#CC[C@H](C1CCCC1)n1cc(-c2ncnc3[nH]ccc23)cn1", "1.0 uM"),
    ("dexamethasone", "Dexamethasone", "Glucocorticoid receptor agonist",
     "C[C@@H]1C[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@]4(C)[C@@]3(F)[C@@H](O)C[C@]2(C)"
     "[C@@]1(O)C(=O)CO", "1.0 uM"),
    ("decitabine", "Decitabine", "DNMT inhibitor",
     "Nc1nc(=O)n([C@H]2C[C@H](O)[C@@H](CO)O2)cn1", "1.0 uM"),
    ("venetoclax", "Venetoclax", "BCL-2 selective inhibitor",
     "CC1(C)CCC(CN2CCN(c3ccc(C(=O)NS(=O)(=O)c4ccc(NCC5CCOCC5)c([N+](=O)[O-])c4)"
     "c(Oc4cnc5[nH]ccc5c4)c3)CC2)=C(c2ccc(Cl)cc2)C1", "1.0 uM"),
    ("alpelisib", "Alpelisib", "PI3K-alpha inhibitor",
     "Cc1nc(NC(=O)N2CCC[C@H]2C(N)=O)sc1-c1ccnc(C(C)(C)C(F)(F)F)c1", "1.0 uM"),
    ("olaparib", "Olaparib", "PARP1/2 inhibitor",
     "O=C(c1cc(Cc2n[nH]c(=O)c3ccccc23)ccc1F)N1CCN(C(=O)C2CC2)CC1", "5.0 uM"),
    ("dmso", "DMSO", "vehicle control", "CS(=O)C", "0.1 %"),
]

# The drug the PGx contrast runs with: the pairing cellgemma-studio uses for
# SLCO1B1 (finngemma_pgx.py, example_drug_id "rapamycin").
PGX_DRUG_ID = "rapamycin"


def drug_by_id(did: str) -> tuple[str, str, str, str, str]:
    for d in DRUGS:
        if d[0] == did:
            return d
    raise KeyError(did)


def drug_text(name: str, smiles: str, conc: str) -> str:
    """Byte-identical to server/core.py perturbation_text(kind='drug')."""
    return f"Drug name: {name}\nDrug SMILES: {smiles}\nConcentration: {conc}"


def build_jobs(kg_sentence: Callable[[str], str]) -> list[tuple[str, dict]]:
    """Every run M6 needs, as (name, predict-body) pairs.

    `kg_sentence(gene)` must return the model's knowledge-graph sentence for a
    gene, exactly as server/core.py's `kg()` would: it is what makes the combined
    PGx prompt reproduce cellgemma-studio's concatenation byte for byte.
    """
    def ko(gene: str, seed: int) -> tuple[str, dict]:
        return (f"ko:{gene.lower()}:s{seed}",
                {"dataset": "k562", "kind": "crispr", "genes": [gene],
                 "cell_idx": CELL, "max_new_tokens": BUDGET, "seed": seed})

    def drug(did: str, seed: int) -> tuple[str, dict]:
        _, name, _, smi, conc = drug_by_id(did)
        return (f"drug:{did}:s{seed}",
                {"dataset": "tahoe", "kind": "drug", "drug_name": name, "smiles": smi,
                 "concentration": conc, "cell_idx": CELL,
                 "max_new_tokens": BUDGET, "seed": seed})

    def combo(did: str, gene: str, seed: int) -> tuple[str, dict]:
        _, name, _, smi, conc = drug_by_id(did)
        raw = drug_text(name, smi, conc) + "\n" + f"Gene knockdown: {kg_sentence(gene)}"
        return (f"combo:{did}+{gene.lower()}:s{seed}",
                {"dataset": "tahoe", "kind": "drug", "raw": raw, "cell_idx": CELL,
                 "max_new_tokens": BUDGET, "seed": seed})

    jobs: list[tuple[str, dict]] = []
    # A: founder loss of function, plus a founder-gene noise floor
    jobs += [ko(g, 11) for g in HERITAGE]
    jobs += [ko("AGA", 12), ko("CSTB", 12), ko("AGA", 13)]
    # B: FinnGen protective knockouts
    jobs += [ko(g, 11) for g in PROTECTIVE]
    jobs += [ko("TYK2", 12)]
    # C: the compound library, screened offline against A and B
    jobs += [drug(d[0], 11) for d in DRUGS]
    # D: the PGx contrast and the noise floor that gates it
    jobs += [drug(PGX_DRUG_ID, 12), drug(PGX_DRUG_ID, 13)]
    jobs += [combo(PGX_DRUG_ID, g, 11) for g in PGX]
    jobs += [combo(PGX_DRUG_ID, "SLCO1B1", 12)]
    return jobs
