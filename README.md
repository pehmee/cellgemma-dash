# CellGemma Atlas

Research tools built on [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b),
run locally on an RTX 5090.

The starting observation: CellGemma extends the Gemma 4 tokenizer so that **every human
gene is a single token**. That gives the model a 19 881-word vocabulary of genes, with a
learned geometry — and that geometry turns out to be worth looking at.

## What the measurements say

Everything below was measured by the scripts in `bake/`, not assumed.

| | |
|---|---|
| Tokenizer | 282 240 tokens vs. base Gemma 4's 262 144 |
| Appended block | 20 096 ids = **19 721 gene symbols** + 375 `<unused_extra_N>` |
| Already atomic in base Gemma | **160** more (ACE, ADA, ADM, AFP… symbols that collide with English) |
| Genes with a KG sentence | **19 881**, and every one of them is a single token |

**The embeddings encode co-expression, not gene function.** Nearest neighbours:

- `INS` → CLPS, PNLIP, PNLIPRP1, CTRB2, CELA3A, CPA1 (cos 0.28–0.42) — pancreatic acinar
  enzymes, not islet genes. The model learned *tissue*, not annotation.
- `STAT1` → PARP9, PARP14, OAS3, IFIH1, DDX60, IFIT3 — the interferon-stimulated module.
- `CD8A` → CD8B, GZMK, GZMA, CD2 — the cytotoxic T-cell programme.
- `MYC`, `TP53`, `HDAC1` → nothing coherent. Ubiquitous regulators have no tissue-specific
  co-expression module, so they have no neighbours. Consistent, not broken.

Two results that changed the pipeline:

- **The top-PC / common-component correction makes this space worse**, so it is not applied.
  Mean family lift drops 0.071 → 0.049; olfactory receptors collapse 0.100 → 0.016.
- **PC1 is an abundance axis** (housekeeping `EEF1A1`/`HSPA8` at one end, rarely-detected
  `KIR2DL2`/`FAM90A17` at the other), so it is kept and used as a colour channel.

## How far to trust the map

Exact GPU t-SNE preserves k-NN **71×** better than a random layout; PCA only 12×. In
absolute terms it keeps ~7.8% of a gene's 20 true nearest neighbours, which is normal for
a space this close to orthogonal. In 2D, mitochondrial genes draw at 0.13 of the field's
spread, ribosomal at 0.48 — but **HLA (1.00) and histones (1.02) do not resolve at all**,
because they are co-expressed with many programmes at once.

So: a tight island is real evidence; two genes drawn apart are evidence of nothing. The
page says this where a reader will see it.

40% of genes (8 018) sit in no dense island. 24 of 320 islands earn an evidence-backed
label — a family must be over-represented 4× over its atlas-wide share. The rest stay
unnamed.

## Layout

```
bake/     01 gene vocab -> 02 embeddings -> 03 diagnostics -> 04 t-SNE layout
          -> 05 validate -> 06 islands -> 07 pack for web
artifacts/  intermediate .json / .pt (not for the browser)
web/        index.html + data/atlas.json (460 KB, 19 881 genes)
```

A bake step needs a Python with `torch`, `transformers` and `huggingface_hub`. The
interpreter below is the one on the machine this was built on; use your own.

```powershell
E:\_dev\_llm_tools\brainscope\.venv\Scripts\python.exe bake\01_gene_vocab.py
```

Serve the page (its data is fetched, so `file://` will not work):

```powershell
E:\_dev\_llm_tools\brainscope\.venv\Scripts\python.exe -m http.server 8799 --bind 127.0.0.1
```

## Is a prediction about the perturbation?

Generation is sampled at temperature 0.7, so one run is one draw and any overlap number
is meaningless without a noise floor. Re-running the same perturbation at a new seed
gives Jaccard **0.308–0.607** up (`bake/10_controls.py`). Measured against that:

| Comparison | Jaccard up | down | verdict |
|---|---|---|---|
| Same perturbation, new seed (n=5) | 0.308–0.607 | 0.227–0.450 | the noise floor |
| Panobinostat vs its own DMSO vehicle | **0.024–0.044** | **0.051–0.070** | 7.5× below the floor — specific |
| MYC vs TP53 knockdown, K562 (n=3 seeds) | 0.113–0.227 | 0.088–0.205 | 1.8× below MYC's own floor |

These are measured on the **residual**, not on LFC. A run's LFC is `mean shift + residual`,
and that shift is identical in every run on the same dataset and cell, so comparing LFC
counts a shared constant as agreement: it put the drug pair at r = 0.588 instead of 0.164.
`bake/09` and `bake/10` subtract it using `bake/14_baseline_shift.py`.

The second row is the result the tool rests on: a drug separates from its own vehicle by
a factor of about seven.

The third row needed three seeds to read correctly. Comparing MYC and TP53 at the *same*
seed gives 0.227/0.205, and comparing the same TP53 run against MYC at two other seeds
gives 0.164/0.160 and 0.113/0.088. The matched pair is the most similar of the three,
because two prompts this alike drawn at one seed share sampling noise on top of whatever
biology they share. Averaged over the three, the two knockdowns sit 1.8× below MYC's own
seed-to-seed floor — further apart than a single matched pair suggested, but still an
order of magnitude less separated than a drug from its vehicle.

So the model does distinguish the two knockdowns. What it does not do is get TP53 right:
knocking it down in a TP53-null line still returns "MYC targets" as the top programme.

## Every run is truncated

At `max_new_tokens=700` and again at 6000, generation used the budget down to the last
token and stopped mid-list (measured by re-tokenising the stored `raw_output`: 700/700
and 6000/6000). At 6000 that is 979 up and 1247 down genes in 6.5 minutes.
`rank`, `len(up)` and `len(down)` are
decoder inputs, so the budget is part of the method, not a detail — the same reasoning
that forbids de-duplicating the gene list.

Running MYC at 700 and 6000 tokens keeps the **direction** of every programme
(proteostasis and MYC targets down, erythroid up) but reorders them and roughly doubles
the erythroid effect (+0.26 → +0.53). The biology survives truncation; the numbers are
budget-dependent. 700 is used throughout, and is also what fits a ZeroGPU window.

## M6 — FinnGemma Lab

`web/finnish.html`. Four Finnish-genetics features on the same model: founder
loss-of-function with a compound rescue screen, FinnGen protective-knockout mimicry,
the panels' geometry in the gene space, and a pharmacogenetic difference vector.
The three gene panels, the compound SMILES and the reversal score are reused from
`cellgemma-studio` (see [NOTICE](NOTICE)); no gene list was written from memory.

All 28 named genes are single tokens in the model's vocabulary. Two of the four
features came back negative, and the page leads with that rather than burying it.

| | measured |
|---|---|
| Founder-KO pairs **not** resolved beyond re-sampling noise | **4 of 9** — incl. `PPT1`/`CLN3`, `CLN3`/`CLN5`, `TYK2`/`IFIH1` |
| Functional groups that cluster in the gene space (p<0.01) | **0 of 6** — only lipid reaches p=0.044 |
| Own-group nearest-neighbour slots, all groups | **0 of 380** |
| PGx difference vectors above the noise floor | **0 of 5**, mean S/N **0.90** |
| Signature genes a rescue score actually matched | median **1 of 14** |

Two of those deserve spelling out, because both were nearly reported as results.

**The baseline shift is not negligible.** A run reports `predicted − control` =
`shift + residual`, where the shift is the dataset's mean-global term. It cancels
only for genes named in *both* runs being compared; a gene named in one contributes
its full shift. The k562 shift vector has an L2 norm of **3.60**, and two k562 runs
differ by about the same amount — so a naive difference between two knockdowns is
mostly a difference in which genes got named. Everything in M6 is therefore computed
on the residual (`bake/14_baseline_shift.py`), which is zero for an unnamed gene by
construction. This departs from `cellgemma-studio`, which scores the raw LFC.

**The PGx feature's own premise fails its test.** The combined perturbation is built
the way the studio builds it, by concatenating a drug block and a knockdown block
into one prompt. That is not a trained format, so it was measured before being shown:
adding a pharmacogene knockdown moves the response *less* than re-rolling the seed on
the drug alone (mean S/N 0.90, 0 of 5 above the floor). The page says so in its
headline and reports the per-gene numbers as a negative control.

The rescue screen's weakness is structural: signatures come from `k562` and the
compounds from `tahoe`, and those gene spaces share only **30** of ~350 named genes.
Running the knockdowns on the compounds' own dataset would fix it; that has not been
done.

```
bake/  11 GPU runs (46) -> 12 geometry + permutation null -> 13 scoring
       14 baseline shift -> 15 overlay for the CellAtlas UE plugin
       16 rescore programs   17 t-SNE seed and perplexity stability
       finn_jobs.py, control_jobs.py   the workload definitions, shared with colab/
colab/ finngemma_colab.ipynb   the same 46 runs on an A100
       controls_colab.ipynb    a negative control and a wider noise floor
       make_bundle.py          packs both bundles from the tracked sources
```

`colab/` exists to move the batch off the local GPU. It imports `server/core.py`
itself rather than reimplementing it, so a Colab run and a local run are the same
computation. It does **not** unlock the other eleven datasets: those are missing
baseline cells in the model's `controls_sample.json`, which is data, not compute.

## The Space

`space/` is the Hugging Face Space
[jan1k/cellgemma-atlas](https://huggingface.co/spaces/jan1k/cellgemma-atlas), public,
on ZeroGPU. Three things about that platform had to be found by testing, and each one
changed the code here:

- **`gr.HTML(server_functions=...)` is unusable on a ZeroGPU Space.** The `spaces`
  package wraps *every* server function in its execution context, GPU-decorated or not,
  and that context expects a Gradio `Request` while `/component_server` passes a raw
  Starlette one (`AttributeError: 'Request' object has no attribute 'request'`). It works
  perfectly in local testing, where `spaces` is absent. Both the data call and the GPU
  call therefore go through `gr.api`, called from the page's own JavaScript.
- **Module state survives between GPU calls** (same pid across calls), so the 14.4 GB
  model loads once per container rather than per click. A live MYC run costs 54 s
  end to end including that first load.
- **The image ships torch 2.13.0+cu130**, so `requirements.txt` pins no torch; pinning an
  older build replaces a CUDA-enabled wheel with one that cannot see the card.

`space/_probe.py` and `space/_smoke.py` are the throwaway apps that established those
three. They stay here as the record and are not pushed to the Space.

Push with:

```powershell
.venv-space\Scripts\python.exe tools\push_space.py "message"
```

The page is open to anyone. From code, `gradio_client.Client("jan1k/cellgemma-atlas")`
reaches `/bundle` for the baked data and `/predict` for a live run. ZeroGPU bills the
caller, not the Space: an anonymous `/predict` gets a small per-address quota and is
refused once it runs out, so pass your own token to get your own.

## Notes on the model

CellGemma is non-conversational and takes a strict prompt format; the preamble must be
used verbatim. Stage 2 uses a dataset-specific `ExpressionDecoder`. In Google's own
example code `task_oh = [0.0] * 7 + [1.0]` is hardcoded with the comment
"mean_global residual task" — it is not a per-dataset index, so the same value is right
for every decoder. Google's `parse_genes` does not de-duplicate; de-duping would change
`rank` and `len(up)` and therefore the decoder's output.

Model is Apache 2.0. Research use; not for clinical or diagnostic decisions.

## License

Copyright (c) 2026 pehmee, licensed under the **Apache License 2.0** — see
[LICENSE](LICENSE).

This project builds on [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b)
(Copyright Google LLC, Apache-2.0). No model weights are redistributed; the Space pulls
them from the Hub at run time. [NOTICE](NOTICE) lists exactly which parts of
`server/core.py` and `space/engine.py` derive from Google's published example, what was
changed, and which data files are derived from the model.

One thing in NOTICE is worth reading before reusing this: the prompt preamble, the
decoder architecture and `parse_genes` are taken close to verbatim because the model does
not answer otherwise. They are Google's work, not this project's.

Everything else here, the PointField canvas module in `web/index.html` included, is the
author's own and carries the license above.

Nothing here is a measurement. CellGemma is a statistical model of perturbation screens,
and every prediction on these pages is a hypothesis to test at the bench — not for
clinical or diagnostic use.
