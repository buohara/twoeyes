"""Classify repository paths into kinds used by the partitions and the tasks."""

from __future__ import annotations

from pathlib import PurePosixPath

CODE_SUFFIXES = {
    ".py", ".pyi", ".pyx", ".c", ".h", ".cc", ".cpp", ".hpp", ".rs", ".go", ".js", ".jsx",
    ".ts", ".tsx", ".java", ".kt", ".rb", ".php", ".cs", ".swift", ".scala", ".sh",
}
DOC_SUFFIXES = {".md", ".rst", ".txt", ".adoc"}
DOC_PREFIXES = ("README", "CHANGE", "HISTORY", "LICENSE", "AUTHORS", "CONTRIBUTING", "NEWS",
                "SECURITY", "CODE_OF_CONDUCT")
CONFIG_NAMES = {
    "pyproject.toml", "setup.cfg", "setup.py", "tox.ini", "noxfile.py", "Makefile",
    "requirements.txt", "MANIFEST.in", ".pre-commit-config.yaml", ".readthedocs.yaml",
    ".gitignore", ".gitattributes", ".editorconfig",
}
CONFIG_SUFFIXES = {".toml", ".cfg", ".ini", ".yml", ".yaml", ".json", ".lock"}
TEST_DIRS = {"tests", "test", "testing"}

KINDS = ("source", "test", "testdata", "doc", "config", "other")


def classify(path: str) -> str:
    """Return one of KINDS for a repository-relative POSIX path."""
    p = PurePosixPath(path)
    parts, name, suffix = p.parts, p.name, p.suffix
    if name in CONFIG_NAMES or parts[0] in (".github", ".circleci", ".gitlab"):
        return "config"
    in_test_dir = any(part in TEST_DIRS for part in parts[:-1])
    if in_test_dir or name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py":
        return "test" if suffix in CODE_SUFFIXES else "testdata"
    if parts[0] in ("docs", "doc") or suffix in DOC_SUFFIXES or name.upper().startswith(DOC_PREFIXES):
        return "doc"
    if suffix in CODE_SUFFIXES:
        return "source"
    if suffix in CONFIG_SUFFIXES and len(parts) == 1:
        return "config"
    return "other"


def is_code(path: str) -> bool:
    return classify(path) in ("source", "test")
