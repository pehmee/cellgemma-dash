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

Run a bake step with the GPU environment:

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
gives Jaccard **0.33–0.72** (`bake/10_controls.py`). Measured against that:

| Comparison | Jaccard up | down | verdict |
|---|---|---|---|
| Same perturbation, new seed | 0.33–0.72 | 0.40–0.51 | the noise floor |
| Panobinostat vs its own DMSO vehicle | **0.039** | **0.092** | ~10× below the floor — specific |
| MYC vs TP53 knockdown, K562 | 0.295 | 0.286 | *at* the floor — not told apart |

The second row is the result the tool rests on. The third is its sharpest limitation:
TP53 knockdown in a TP53-null line comes back with "MYC targets" as its top programme.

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

## The Space

`space/` is a private Hugging Face Space, `jan1k/cellgemma-atlas`, on ZeroGPU.

Three things were measured there rather than assumed, and all three changed the code:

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

`space/_probe.py` and `space/_smoke.py` are the throwaway apps that established the above;
they are kept because they document what was tested, and are not pushed to the Space.

Push with:

```powershell
E:\_dev\_llm_tools\cellgemma-atlas\.venv-space\Scripts\python.exe tools\push_space.py "message"
```

The Space is private, so opening its page needs a signed-in browser. To drive it from
code instead, `gradio_client.Client("jan1k/cellgemma-atlas", token=get_token())` exposes
`/bundle` and `/predict`.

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

Two things in NOTICE are worth reading before reusing this:

- The prompt preamble, the decoder architecture and `parse_genes` are taken close to
  verbatim because the model does not answer otherwise. They are Google's work.
- `web/index.html` contains a canvas particle module pasted from a locally installed
  "point-field" Claude skill that **ships no license and names no author**. Its terms are
  unknown, so it is not covered by this project's Apache-2.0 grant and is carved out in
  NOTICE. It is confined to that one file and is not part of the Space.

Nothing here is a measurement. CellGemma is a statistical model of perturbation screens,
and every prediction on these pages is a hypothesis to test at the bench — not for
clinical or diagnostic use.
