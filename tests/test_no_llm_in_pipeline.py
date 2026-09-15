"""The computation layers must not be able to reach an LLM.

Carried over from guards-report. Every number is produced by code, never by a
model, and the written notes are computed too. Comments and good intentions do
not enforce that; this does.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "browns_report"

# Unlike guards-report there is no permitted LLM layer at all: the prose is
# computed from the start, so the rule covers the whole package.
FORBIDDEN_ROOTS = {
    "anthropic",
    "claude_agent_sdk",
    "openai",
    "google.generativeai",
    "langchain",
    "transformers",
    "llama_cpp",
    "ollama",
}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def _modules() -> list[Path]:
    return list(SRC.rglob("*.py"))


def test_package_is_scanned():
    # Guards against the suite silently passing on an empty file list.
    assert len(_modules()) >= 3, f"found only {len(_modules())} modules"


def test_nothing_imports_an_llm():
    offenders = [
        f"{path.relative_to(SRC)} imports {name}"
        for path in _modules()
        for name in _imports(path)
        if name.split(".")[0] in FORBIDDEN_ROOTS
    ]
    assert not offenders, (
        "calculations and prose must be computed, never model-generated:\n  "
        + "\n  ".join(offenders))


def test_no_module_reaches_the_network_around_the_rate_limiter():
    """Every request goes through sources/http.py, which owns spacing, retries
    and the archive. A module calling urllib or requests directly gets none of
    them, and fails silently rather than loudly when a host stalls.

    odds/client.py will be exempt once it exists: a metered key of our own, and
    a failure there costs the report only its prices.
    """
    allowed = {"sources/http.py", "odds/client.py"}
    pattern = re.compile(r"\b(urlopen|requests\.(get|post))\s*\(")

    offenders = []
    for path in _modules():
        rel = path.relative_to(SRC).as_posix()
        if rel in allowed:
            continue
        for number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1):
            if line.lstrip().startswith("#"):
                continue
            if pattern.search(line):
                offenders.append(f"{rel}:{number}: {line.strip()}")

    assert not offenders, (
        "these reach the network without the shared limiter or retries:\n  "
        + "\n  ".join(offenders))
