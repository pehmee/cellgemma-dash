# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""Pack the few files colab/finngemma_colab.ipynb needs into one small zip.

Only ~2 MB travels: the two baked atlas artifacts plus three source files. The
15 GB of model weights are pulled from the Hub on the Colab side, and the big
artifacts (gene_embeddings.pt, pca_basis.pt) are not needed to run predictions —
feature 3's geometry is computed locally with no GPU at all.

The point of shipping source rather than retyping it into the notebook is that
`server/core.py` is the file the local server runs, so a Colab run and a local run
are the same computation.

Run:
    E:\\_dev\\_llm_tools\\brainscope\\.venv\\Scripts\\python.exe colab\\make_bundle.py
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "colab" / "finngemma_bundle.zip"

# Laid out so core.py's own `ARTIFACTS = <parent>/../artifacts` resolves after
# the notebook extracts this to /content/finngemma.
ENGINE: list[tuple[Path, str]] = [
    (ROOT / "server" / "core.py", "server/core.py"),
    (ROOT / "server" / "programs.py", "server/programs.py"),
    (ROOT / "artifacts" / "atlas_layout.json", "artifacts/atlas_layout.json"),
    (ROOT / "artifacts" / "atlas_modules.json", "artifacts/atlas_modules.json"),
]

FILES: list[tuple[Path, str]] = ENGINE + [
    (ROOT / "bake" / "finn_jobs.py", "bake/finn_jobs.py"),
]

# colab/controls_colab.ipynb: the negative control, the thicker noise floor, and the
# t-SNE stability grid. gene_embeddings.pt is 195 MB and is NOT shipped; the notebook
# rebuilds it on the Colab side with bake/02_embed_geometry.py, which only needs the
# gene vocabulary and the weights the notebook has already pulled from the Hub.
CONTROL_FILES: list[tuple[Path, str]] = ENGINE + [
    (ROOT / "bake" / "control_jobs.py", "bake/control_jobs.py"),
    (ROOT / "bake" / "02_embed_geometry.py", "bake/02_embed_geometry.py"),
    (ROOT / "bake" / "04_layout.py", "bake/04_layout.py"),
    (ROOT / "bake" / "05_validate_layout.py", "bake/05_validate_layout.py"),
    (ROOT / "bake" / "17_stability.py", "bake/17_stability.py"),
    (ROOT / "artifacts" / "gene_vocab.json", "artifacts/gene_vocab.json"),
]

BUNDLES: dict[str, list[tuple[Path, str]]] = {
    "finngemma_bundle.zip": FILES,
    "controls_bundle.zip": CONTROL_FILES,
}


def main() -> None:
    missing = [str(src) for files in BUNDLES.values() for src, _ in files
               if not src.exists()]
    if missing:
        raise SystemExit("missing:\n  " + "\n  ".join(sorted(set(missing))))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    for name, files in BUNDLES.items():
        out = OUT.parent / name
        print(f"{name}:")
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for src, arc in files:
                z.write(src, arc)
                print(f"  + {arc:<34} {src.stat().st_size / 1e6:6.2f} MB")
        print(f"  = {out}  ({out.stat().st_size / 1e6:.2f} MB)")
        print(f"    upload to Drive at  MyDrive/finngemma/{name}\n")


if __name__ == "__main__":
    main()
