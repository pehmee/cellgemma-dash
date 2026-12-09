---
title: CellGemma Atlas
emoji: 🧬
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: The gene vocabulary of CellGemma, as a map you can perturb
---

# CellGemma Atlas

`google/cellgemma-e4b` extends the Gemma 4 tokenizer so that **every human gene is a
single token**: 19 881 genes, each one a word. This Space draws the geometry the model
learned over that vocabulary, and lets you perturb a cell and watch which parts of it
move.

## What the map is

Each point is one gene, placed by exact t-SNE over the L2-normalised rows of
`model.embed_tokens.weight`. The geometry encodes **co-expression, not gene function** —
measured, not assumed:

- `INS` → CLPS, PNLIP, CTRB2, CELA3A (cos 0.28–0.42): pancreatic acinar enzymes, not
  islet genes. The model learned tissue, not annotation.
- `STAT1` → PARP9, OAS3, IFIH1, IFIT3: the interferon-stimulated module.
- `MYC`, `TP53`, `HDAC1` → nothing coherent. Ubiquitous regulators have no
  tissue-specific co-expression module, so they have no neighbours. That is consistent
  behaviour, not a failure.

Two results changed how the map was built, and are worth stating because both are
counter to the usual recipe:

- **Removing the leading principal component makes this space worse** (mean gene-family
  lift 0.071 → 0.049; olfactory receptors 0.100 → 0.016), so the usual common-component
  correction is *not* applied.
- **PC1 is an abundance axis**, separating housekeeping genes (EEF1A1, HSPA8) from
  rarely-detected loci (KIR2DL2, FAM90A17). It is signal, not an artifact to strip.

## How far to trust it

The layout preserves k-nearest neighbours **71× better than a random layout** (PCA
manages 12×), but in absolute terms it keeps only ~7.8% of a gene's 20 true neighbours,
which is normal for a space this close to orthogonal. In 2D, mitochondrial genes draw at
0.13 of the field's spread and ribosomal at 0.48 — but **HLA (1.00) and histones (1.02)
do not resolve at all**, because they are co-expressed with many programmes at once.

So: a tight island is evidence. Two genes drawn apart are evidence of nothing.

## Is a prediction about the perturbation?

Generation is sampled, so one run is one draw and any overlap statistic needs a noise
floor. Re-running the same perturbation at a new seed gives Jaccard **0.33–0.72** on the
gene lists. Against that ceiling:

- **Panobinostat vs its own DMSO vehicle** — same dataset, same baseline cell, same seed
  — overlaps at **0.039 up / 0.092 down**, roughly ten times below the noise floor. The
  model is answering the perturbation, not the prompt shape.
- **MYC vs TP53 knockdown in K562** overlaps at **0.295 / 0.286**, which sits *at* the
  noise floor. These two are effectively not told apart, and TP53's top programme comes
  back as "MYC targets". This is the sharpest limitation on the page.

## Every run is truncated

The model emits no stop token. At a 6000-token budget it produced 979 up and 1247 down
genes and was still going after 6.5 minutes. Because `rank`, `len(up)` and `len(down)`
are decoder inputs, the budget is part of the method rather than a detail.

Running MYC at both budgets keeps the **direction** of every programme — proteostasis and
MYC targets down, erythroid up — but reorders them and roughly doubles the erythroid
effect (+0.26 at 700 tokens, +0.53 at 6000). The biology survives truncation; the exact
numbers do not. 700 tokens is what the recorded runs used and what fits in a ZeroGPU
window.

## Reading a perturbation

Predictions are scored against hand-curated transcriptional programmes rather than the
atlas's own gene-family islands, because a perturbation moves programmes, not families.
Each programme reports how much of it the model touched and whether those genes moved
**coherently**. A programme with many genes moved but a near-zero mean is the model
touching it without direction — which is not a result, and is labelled as such.

## Baseline cells

The model repository ships Stage 2 decoders for thirteen datasets but baseline cells for
only **two** (`tahoe`, `k562`). Without a baseline cell there is no `Source:` list and so
no prompt, so the other eleven are listed but not runnable.

## Live inference

Running a new perturbation uses ZeroGPU: the model is ~14.4 GB in bfloat16 and takes
about a minute end to end. The recorded runs load instantly and are genuine outputs from
an RTX 5090, stored with their seeds — not illustrations.

---

## License and attribution

This Space's own code is Copyright (c) 2026 pehmee, under the **Apache License 2.0**.

It builds on [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b)
(Copyright Google LLC, Apache-2.0). No weights are redistributed here — they are pulled
from the Hub at run time. Parts of `engine.py` derive from the example code on that
model's card and have been modified: the prompt preamble, the turn wrapper, the
`ExpressionDecoder` architecture, the mean-shift baseline, the `task_oh` constant and
`parse_genes` are taken close to verbatim, because the model does not answer otherwise.
The atlas coordinates, the programme scoring and everything around them are this
project's own work.

Source: [github.com/pehmee/cellgemma-dash](https://github.com/pehmee/cellgemma-dash)

CellGemma is a statistical model of perturbation screens: everything here is a hypothesis
to test at the bench, not a measurement, and nothing here is for clinical or diagnostic
use.
