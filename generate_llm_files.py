#!/usr/bin/env python3
"""
Generate LLM-friendly repository index and full-context bundle for kBridgeHD:
  - llm-injest.txt : Raw GitHub URL of every tracked file (main branch)
  - llms-full.txt  : Combined raw text bundle of key docs, source code, tests, and reviews
"""

from __future__ import annotations

from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent
RAW_BASE_URL = "https://raw.githubusercontent.com/sketchbook22/kBridgeHD/refs/heads/main"
IGNORE_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv"}
IGNORE_EXTS = {".pyc", ".pyo", ".so", ".o", ".a"}
GENERATED_OUTPUTS = {"llms-full.txt", "llm-injest.txt"}

KEY_FILES: List[str] = [
    "README.md",
    "CITATION.cff",
    "ATTRIBUTIONS.md",
    "pyproject.toml",
    "kbridgehd/__init__.py",
    "kbridgehd/dsu_bottleneck.py",
    "kbridgehd/core.py",
    "csrc/exact_tsp_bb.c",
    "tests/test_kbridgehd.py",
    "reviews/round1_v1_critiques.md",
    "reviews/round2_v2_critiques.md",
]


def main() -> None:
    files: List[Path] = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if any(part in IGNORE_DIRS for part in rel.parts) or path.suffix in IGNORE_EXTS:
            continue
        if rel.as_posix() in GENERATED_OUTPUTS:
            continue
        files.append(rel)

    (ROOT / "llm-injest.txt").write_text(
        "\n".join(f"{RAW_BASE_URL}/{rel.as_posix()}" for rel in files) + "\n",
        encoding="utf-8",
    )

    sections = [
        "# kBridgeHD — Full LLM Context Bundle",
        "# Repository: https://github.com/sketchbook22/kBridgeHD",
        f"# Raw Base URL: {RAW_BASE_URL}",
        "# Zenodo DOI: https://doi.org/10.5281/zenodo.25218121",
        "",
    ]
    for rel_str in KEY_FILES:
        fpath = ROOT / rel_str
        if not fpath.is_file():
            continue
        sections.extend([
            "=" * 80,
            f"FILE: {rel_str}",
            f"RAW_URL: {RAW_BASE_URL}/{rel_str}",
            "=" * 80,
            fpath.read_text(encoding="utf-8", errors="replace").rstrip(),
            "",
        ])
    (ROOT / "llms-full.txt").write_text("\n".join(sections) + "\n", encoding="utf-8")
    print(f"Wrote llm-injest.txt ({len(files)} URLs) and llms-full.txt ({len(KEY_FILES)} files)")


if __name__ == "__main__":
    main()
