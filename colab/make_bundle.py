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
FILES: list[tuple[Path, str]] = [
    (ROOT / "server" / "core.py", "server/core.py"),
    (ROOT / "server" / "programs.py", "server/programs.py"),
    (ROOT / "bake" / "finn_jobs.py", "bake/finn_jobs.py"),
    (ROOT / "artifacts" / "atlas_layout.json", "artifacts/atlas_layout.json"),
    (ROOT / "artifacts" / "atlas_modules.json", "artifacts/atlas_modules.json"),
]


def main() -> None:
    missing = [str(src) for src, _ in FILES if not src.exists()]
    if missing:
        raise SystemExit("missing:\n  " + "\n  ".join(missing))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for src, arc in FILES:
            z.write(src, arc)
            print(f"  + {arc:<34} {src.stat().st_size / 1e6:6.2f} MB")

    print(f"\nwrote {OUT}  ({OUT.stat().st_size / 1e6:.2f} MB)")
    print("upload it to Drive at  MyDrive/finngemma/finngemma_bundle.zip")


if __name__ == "__main__":
    main()
