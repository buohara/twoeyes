import json
import os
import subprocess
from pathlib import Path

import pytest

from twoeyes import cli, metrics, views
from twoeyes.agent import ToolError, View
from twoeyes.files import classify

CORE = '''"""Core module."""
from . import util

SECRET_BODY_MARKER = 1


def add(a, b):
    """Add two numbers."""
    # implementation comment
    return util.normalise(a) + util.normalise(b) + 0 * SECRET_BODY_MARKER


class Box:
    """A box."""
    size = 3

    def open(self):
        return "body-only-string"
'''

UTIL = '''def normalise(x):
    return int(x)
'''

TEST = '''from pkg.core import add


def test_add():
    assert add(1, 2) == 3
'''


def _commit(repo: Path, date: str, msg: str, files: dict[str, str]) -> None:
    for rel, text in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    env = os.environ | {"GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date,
                        "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
                        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, env=env)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", msg], check=True, env=env)


@pytest.fixture
def target(tmp_path) -> Path:
    repo = tmp_path / "target"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    base = {"README.md": "# pkg\nDesign: core uses util.\n", "pyproject.toml": "[project]\nname='pkg'\n",
            "src/pkg/__init__.py": "", "src/pkg/core.py": CORE, "src/pkg/util.py": UTIL,
            "src/pkg/extra.py": "def f():\n    return 1\n", "tests/test_core.py": TEST}
    _commit(repo, "2026-01-01T00:00:00", "initial", base)
    _commit(repo, "2026-02-01T00:00:00", "tweak util", {"src/pkg/util.py": UTIL + "\n# v2\n"})
    # After the snapshot (2026-03-01): the ground-truth changes.
    _commit(repo, "2026-03-05T00:00:00", "core and tests",
            {"src/pkg/core.py": CORE + "\n\ndef sub(a, b):\n    return a - b\n", "tests/test_core.py": TEST + "\n# more\n"})
    _commit(repo, "2026-03-10T00:00:00", "util and core",
            {"src/pkg/util.py": UTIL + "\n\ndef g():\n    return 2\n", "src/pkg/core.py": CORE + "\n# x\n"})
    _commit(repo, "2026-03-15T00:00:00", "extra only", {"src/pkg/extra.py": "def f():\n    return 2\n"})
    return repo


@pytest.fixture
def cfg_file(tmp_path, target) -> Path:
    cfg = f"""
[target]
name = "toy"
url = "{target}"
snapshot_date = "2026-03-01"
horizon_days = 60
model_cutoff = "2025-01-01"
history_commits = 50
[tasks]
n_tasks = 3
candidates_per_task = 4
[partition]
scheme = "role"
[model]
name = "mock"
[budget]
study_turns = 3
study_tokens = 100000
exchange_turns = 2
exchange_tokens = 100000
predict_turns = 2
predict_tokens = 100000
rounds = 2
concurrency = 2
[output]
work_dir = "{tmp_path / 'work'}"
runs_dir = "{tmp_path / 'runs'}"
"""
    p = tmp_path / "toy.toml"
    p.write_text(cfg)
    return p


def test_classify():
    assert classify("src/pkg/core.py") == "source"
    assert classify("tests/test_core.py") == "test"
    assert classify("tests/data/x.json") == "testdata"
    assert classify("docs/index.rst") == "doc"
    assert classify("README.md") == "doc"
    assert classify(".github/workflows/ci.yml") == "config"


def test_views_are_complementary(tmp_path, cfg_file):
    out = cli.cmd_prepare(type("A", (), {"config": str(cfg_file)}))
    a, b, ab = (out / "views" / v for v in ("A", "B", "AB"))
    core_a = (a / "src/pkg/core.py").read_text()
    core_b = (b / "src/pkg/core.py").read_text()
    # A: signatures and docstrings, no bodies, no tests, no history.
    assert "def add(a, b)" in core_a and "Add two numbers" in core_a
    assert "body-only-string" not in core_a and "normalise(a)" not in core_a
    assert not (a / "tests").exists() and not (a / "_history").exists()
    assert "pkg.core -> pkg.util" in (a / "_index/imports.txt").read_text()
    # B: bodies and tests and history, no docs, no docstrings, no comments.
    assert "body-only-string" in core_b and "Add two numbers" not in core_b and "implementation comment" not in core_b
    assert (b / "tests/test_core.py").exists() and not (b / "README.md").exists()
    assert "tweak util" in (b / "_history/log.txt").read_text()
    # Nothing after the snapshot leaks into any view.
    for v in (a, b, ab):
        text = "".join(p.read_text() for p in v.rglob("*") if p.is_file())
        assert "def sub" not in text and "core and tests" not in text
    assert (ab / "README.md").exists() and "implementation comment" in (ab / "src/pkg/core.py").read_text()

    tasks = json.loads((out / "tasks.json").read_text())
    assert [t["title"] for t in tasks] == ["core and tests", "util and core", "extra only"]
    public = (out / "tasks_public.json").read_text()
    assert "outcome" not in public and "commit" not in public


def test_view_sandbox(tmp_path):
    (tmp_path / "v").mkdir()
    (tmp_path / "secret.txt").write_text("x")
    v = View(tmp_path / "v")
    with pytest.raises(ToolError):
        v.read_file("../secret.txt", 1, 0)
    with pytest.raises(ToolError):
        v.grep("x", "..")


def test_metrics():
    rows = [{"qid": f"q{i}", "task_id": f"t{i // 2}", "kind": "cochange", "outcome": i % 2} for i in range(8)]
    perfect = {r["qid"]: float(r["outcome"]) for r in rows}
    base = {r["qid"]: 0.5 for r in rows}
    s = metrics.score(rows, perfect)
    assert s["accuracy"] == 1.0 and s["brier"] == 0.0
    assert s["info_bits"] == pytest.approx(1 - metrics.logloss(0.99, 1))  # H(1/2) minus the clipped loss
    assert metrics.score(rows, base)["info_bits"] == pytest.approx(0.0)
    d = metrics.derived({"A": {"n": 8, "info_bits": 0.2}, "B": {"n": 8, "info_bits": 0.3},
                         "A+B": {"n": 8, "info_bits": 0.6}, "AB": {"n": 8, "info_bits": 0.4},
                         "pool": {"n": 8, "info_bits": 0.45}})
    assert d["S_team"] == pytest.approx(0.1) and d["D_int"] == pytest.approx(0.2) and d["D_pool"] == pytest.approx(0.15)


def test_mock_run_end_to_end(tmp_path, cfg_file):
    cli.cmd_prepare(type("A", (), {"config": str(cfg_file)}))
    run = cli.cmd_run(type("A", (), {"config": str(cfg_file), "prepared": None, "conditions": None, "mock": True}))
    manifest = json.loads((run / "manifest.json").read_text())
    assert not manifest["failures"]
    assert {"A", "B", "pool", "A+B", "AB", "A+B/r1"} <= set(manifest["conditions"])
    assert manifest["ab_budget"]["study_tokens"] > 0
    result = cli.cmd_score(type("A", (), {"run": str(run), "boot": 50}))
    assert result["n_questions"] > 0 and "S_team" in result["derived"] and "D_int" in result["derived"]
    # Tampering with predictions after the run is caught.
    f = next((run / "predictions").glob("A.jsonl"))
    f.write_text(f.read_text().replace('"p": 0', '"p": 1', 1) + "\n")
    with pytest.raises(SystemExit):
        cli.cmd_score(type("A", (), {"run": str(run), "boot": 50}))


def test_context_cap_clears_memory(tmp_path, cfg_file):
    text = cfg_file.read_text().replace("concurrency = 2", "concurrency = 2\ncontext_cap = 300")
    text = text.replace("study_turns = 3", "study_turns = 6")
    cfg_file.write_text(text)
    cli.cmd_prepare(type("A", (), {"config": str(cfg_file)}))
    run = cli.cmd_run(type("A", (), {"config": str(cfg_file), "prepared": None, "conditions": "A,B", "mock": True}))
    manifest = json.loads((run / "manifest.json").read_text())
    assert not manifest["failures"]
    assert manifest["usage"]["A/study"]["compactions"] >= 1
    log = (run / "transcripts" / "A" / "study-A.jsonl").read_text()
    assert "working_notes" in log
