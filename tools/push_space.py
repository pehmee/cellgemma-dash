# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""Publish space/ to the private Hugging Face Space.

The Space repo holds a flattened copy of space/: assets/ is lifted to the root,
because engine.py resolves them relative to itself and the Space has no nesting
to preserve. `_probe.py` and `_smoke.py` stay behind — they are the throwaway
apps that established the deployment constraints, kept as documentation.

    E:\\_dev\\_llm_tools\\cellgemma-atlas\\.venv-space\\Scripts\\python.exe ^
        tools\\push_space.py "commit message"

Needs an `hf` login with write access to the repo below.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

REPO = "jan1k/cellgemma-atlas"
SRC = Path(__file__).resolve().parent.parent / "space"
FILES = ["app.py", "engine.py", "programs.py", "requirements.txt"]
ASSETS = ["atlas.json", "examples.json", "specificity.json", "controls.json"]

FRONTMATTER = """---
title: CellGemma Atlas
emoji: \U0001f9ec
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: The gene vocabulary of CellGemma, as a map you can perturb
---

"""


def main() -> None:
    msg = sys.argv[1] if len(sys.argv) > 1 else "update"
    stage = Path(tempfile.mkdtemp(prefix="cellgemma-space-"))
    try:
        for f in FILES:
            shutil.copy(SRC / f, stage / f)
        (stage / "assets").mkdir()
        for a in ASSETS:
            p = SRC / "assets" / a
            if p.exists():
                shutil.copy(p, stage / "assets" / a)
            else:
                print(f"  (skipping absent asset {a})")

        # The Space's README carries the YAML config, so it is rebuilt from the
        # project copy's prose rather than kept in two places.
        body = (SRC / "README.md").read_text(encoding="utf-8")
        if body.startswith("---"):
            body = body.split("---\n", 2)[-1]
        (stage / "README.md").write_text(FRONTMATTER + body.lstrip(), encoding="utf-8")

        api = HfApi()
        api.upload_folder(folder_path=str(stage), repo_id=REPO, repo_type="space",
                          commit_message=msg, delete_patterns=["*"])
        print(f"pushed to {REPO}: {msg}")
        print("files:", sorted(str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file()))
    finally:
        shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    main()
