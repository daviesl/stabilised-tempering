"""Documentation-policy checks for the public source tree."""

from __future__ import annotations

import ast
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DOCUMENTED_ROOTS = (
    REPOSITORY_ROOT / "src" / "sttmcjax",
    REPOSITORY_ROOT / "paper",
    REPOSITORY_ROOT / "tools",
)


def test_every_source_function_has_a_docstring() -> None:
    """Require docstrings on top-level, method, private, and nested functions."""

    missing: list[str] = []
    for source_root in DOCUMENTED_ROOTS:
        for path in sorted(source_root.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and ast.get_docstring(node) is None:
                    relative_path = path.relative_to(REPOSITORY_ROOT)
                    missing.append(f"{relative_path}:{node.lineno} ({node.name})")

    assert not missing, "Functions without docstrings:\n" + "\n".join(missing)
