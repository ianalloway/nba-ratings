"""The README is part of the public contract: every example must run.

PyPI renders this README as the project description, so an import that the
installed package cannot satisfy breaks the first thing a new user tries.
These tests execute each ```python block and check that every name the README
imports from ``nba_edge`` is exported in ``__all__``.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

import nba_edge

README = Path(__file__).resolve().parent.parent / "README.md"
BLOCKS = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), re.S)


def _documented_names() -> set[str]:
    names: set[str] = set()
    for block in BLOCKS:
        for node in ast.walk(ast.parse(block)):
            if isinstance(node, ast.ImportFrom) and node.module == "nba_edge":
                names.update(alias.name for alias in node.names)
    return names


def test_readme_has_examples() -> None:
    assert BLOCKS, "README.md has no ```python examples"


def test_every_documented_name_is_exported() -> None:
    missing = sorted(_documented_names() - set(nba_edge.__all__))
    assert not missing, f"README imports names nba_edge does not export: {missing}"


@pytest.mark.parametrize("index", range(len(BLOCKS)))
def test_readme_example_runs(index: int) -> None:
    exec(compile(BLOCKS[index], f"README.md example {index + 1}", "exec"), {})
