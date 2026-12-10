"""Build the restricted views of a snapshot that the agents work from.

Scheme "role" (the main partition):
  A  architecture:   docs, config, Python modules cut down to imports, signatures, docstrings and
                     short constants (bodies become `...`), a file index and an internal import graph.
  B  implementation: config, full source with docstrings and comments removed, all tests and test
                     data, other files, and the commit history up to the snapshot.
  AB both:           the full snapshot plus the index, import graph and history.

Scheme "area" (a control partition): the code is cut into two contiguous halves by path; A and B
each get one half in full, plus the docs, config and file index. AB gets everything.
"""

from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path, PurePosixPath

from .files import classify

DESCRIPTIONS = {
    "role": {
        "A": ("an ARCHITECTURE view: documentation, packaging and CI configuration, every Python "
              "module reduced to its imports, class and function signatures, docstrings and short "
              "constants (function bodies are elided as `...`), a full file index "
              "(_index/files.txt) and the internal import graph (_index/imports.txt). You cannot "
              "see function bodies, the contents of tests, or the project's commit history."),
        "B": ("an IMPLEMENTATION view: full source code with docstrings and comments removed, the "
              "complete test suite and test data, configuration, and the commit history up to the "
              "snapshot with the files each commit touched (_history/log.txt). You cannot see "
              "documentation, docstrings, comments or design notes."),
        "AB": ("the FULL view: the complete snapshot (docs, source with docstrings and comments, "
               "tests, configuration), a file index (_index/files.txt), the internal import graph "
               "(_index/imports.txt) and the commit history up to the snapshot (_history/log.txt)."),
    },
    "area": {
        "A": ("the FIRST HALF of the code (files in path order) in full, plus documentation, "
              "configuration and a full file index (_index/files.txt). The other half of the code "
              "is hidden from you."),
        "B": ("the SECOND HALF of the code (files in path order) in full, plus documentation, "
              "configuration and a full file index (_index/files.txt). The other half of the code "
              "is hidden from you."),
        "AB": ("the FULL snapshot, all code, documentation and configuration, and a file index "
               "(_index/files.txt)."),
    },
}


# ---------------------------------------------------------------- Python transforms

def _docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        return [body[0]]
    return []


def _elided() -> ast.stmt:
    return ast.Expr(ast.Constant(Ellipsis))


def _skeleton_body(body: list[ast.stmt]) -> list[ast.stmt]:
    out = _docstring(body)
    for node in body[len(out):]:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            out.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node.body = _docstring(node.body) + [_elided()]
            out.append(node)
        elif isinstance(node, ast.ClassDef):
            node.body = _skeleton_body(node.body) or [_elided()]
            out.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            if len(ast.unparse(node)) > 120 and node.value is not None:
                node.value = ast.Constant(Ellipsis)
            out.append(node)
        elif isinstance(node, ast.If):
            out.extend(_skeleton_body(node.body) + _skeleton_body(node.orelse))
        elif isinstance(node, ast.Try):
            out.extend(_skeleton_body(node.body))
            for h in node.handlers:
                out.extend(_skeleton_body(h.body))
    return out


def skeleton(source: str) -> str | None:
    """Imports, signatures, docstrings and short constants of a module; None if it does not parse."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    tree.body = _skeleton_body(tree.body)
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n"


class _StripDocstrings(ast.NodeTransformer):
    def _strip(self, node):
        self.generic_visit(node)
        if _docstring(node.body):
            node.body = node.body[1:] or [ast.Pass()]
        return node

    visit_Module = visit_ClassDef = visit_FunctionDef = visit_AsyncFunctionDef = _strip


def strip_docs(source: str) -> str | None:
    """Source without docstrings or comments; None if it does not parse."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    return ast.unparse(ast.fix_missing_locations(_StripDocstrings().visit(tree))) + "\n"


def module_name(path: str) -> str:
    parts = list(PurePosixPath(path).with_suffix("").parts)
    if len(parts) > 1 and parts[0] in ("src", "lib"):
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def import_graph(root: Path, paths: list[str]) -> str:
    """Internal imports between Python modules, one line per module: `a.b -> c, d`."""
    py = [p for p in paths if p.endswith(".py") and classify(p) in ("source", "test")]
    modules = {module_name(p): p for p in py}

    def resolve(name: str) -> str | None:
        while name:
            if name in modules:
                return name
            name = name.rpartition(".")[0]
        return None

    lines = []
    for p in py:
        try:
            tree = ast.parse((root / p).read_text(encoding="utf-8", errors="replace"))
        except (SyntaxError, ValueError):
            continue
        me = module_name(p)
        package = me if p.endswith("__init__.py") else me.rpartition(".")[0]
        targets: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    pkg = package.split(".") if package else []
                    pkg = pkg[: len(pkg) - (node.level - 1)] if node.level > 1 else pkg
                    base = ".".join(pkg + ([node.module] if node.module else []))
                names = [f"{base}.{a.name}" if base else a.name for a in node.names]
            else:
                continue
            for n in names:
                r = resolve(n)
                if r and r != me:
                    targets.add(r)
        lines.append(f"{me or p} -> {', '.join(sorted(targets)) if targets else '(none)'}")
    return "\n".join(sorted(lines)) + "\n"


# ---------------------------------------------------------------- views

def _write(dest: Path, rel: str, text: str) -> None:
    out = dest / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")


def _copy(src_root: Path, dest: Path, rel: str) -> None:
    src = src_root / rel
    if src.is_symlink() or not src.is_file():
        return
    out = dest / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, out)


def _read(root: Path, rel: str) -> str:
    return (root / rel).read_text(encoding="utf-8", errors="replace")


def build(snapshot: Path, out: Path, paths: list[str], history: str, scheme: str = "role") -> dict[str, Path]:
    """Materialise views A, B and AB of `snapshot` under `out`. Returns view name -> directory."""
    if scheme not in DESCRIPTIONS:
        raise ValueError(f"unknown partition scheme {scheme!r}")
    if out.exists():
        shutil.rmtree(out)
    views = {name: out / name for name in ("A", "B", "AB")}
    for d in views.values():
        d.mkdir(parents=True)
    paths = sorted(p for p in paths if (snapshot / p).is_file() and not (snapshot / p).is_symlink())
    index = "\n".join(paths) + "\n"
    graph = import_graph(snapshot, paths)

    for p in paths:
        _copy(snapshot, views["AB"], p)
    _write(views["AB"], "_index/files.txt", index)

    if scheme == "role":
        _write(views["AB"], "_index/imports.txt", graph)
        _write(views["AB"], "_history/log.txt", history)
        for p in paths:
            kind = classify(p)
            if kind in ("doc", "config"):
                _copy(snapshot, views["A"], p)
            if kind == "source" and p.endswith(".py"):
                sk = skeleton(_read(snapshot, p))
                if sk is not None:
                    _write(views["A"], p, sk)
            if kind in ("config", "test", "testdata", "other"):
                _copy(snapshot, views["B"], p)
            elif kind == "source":
                stripped = strip_docs(_read(snapshot, p)) if p.endswith(".py") else None
                if stripped is not None:
                    _write(views["B"], p, stripped)
                else:
                    _copy(snapshot, views["B"], p)
        _write(views["A"], "_index/files.txt", index)
        _write(views["A"], "_index/imports.txt", graph)
        _write(views["B"], "_history/log.txt", history)
    else:  # area
        shared = [p for p in paths if classify(p) in ("doc", "config")]
        code = [p for p in paths if p not in set(shared)]
        sizes = [(snapshot / p).stat().st_size for p in code]
        half, acc, cut = sum(sizes) / 2, 0, len(code)
        for i, s in enumerate(sizes):
            acc += s
            if acc >= half:
                cut = i + 1
                break
        for name, part in (("A", code[:cut]), ("B", code[cut:])):
            for p in shared + part:
                _copy(snapshot, views[name], p)
            _write(views[name], "_index/files.txt", index)

    (out / "descriptions.json").write_text(json.dumps(DESCRIPTIONS[scheme], indent=2))
    return views


def stats(view: Path) -> dict:
    files = [f for f in view.rglob("*") if f.is_file()]
    return {"files": len(files), "bytes": sum(f.stat().st_size for f in files)}
