"""Prediction tasks with objectively known outcomes, taken from the history after the snapshot.

Each task is one real change (a first-parent commit; a merged pull request counts as one change)
made after the snapshot. The agents see the change's title and its diff to one "seed" source file,
and give probabilities for binary questions:

  cochange  "The same change also modifies <path>."   for a mix of files the change really
            touched and distractors that existed at the snapshot but were not touched;
  tests     "The change modifies or adds at least one test file."

The outcomes come from git, so they are fixed before any agent runs.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath

from . import repo as R
from .files import classify, is_code


@dataclass
class Question:
    qid: str
    kind: str          # "cochange" | "tests"
    text: str
    outcome: int
    path: str | None = None


@dataclass
class Task:
    task_id: str
    commit: str
    date: str
    title: str
    seed_path: str
    seed_diff: str
    questions: list[Question] = field(default_factory=list)

    def public(self) -> dict:
        """Everything an agent may see: no outcomes, no commit id or date."""
        return {
            "task_id": self.task_id,
            "title": self.title,
            "seed_path": self.seed_path,
            "seed_diff": self.seed_diff,
            "questions": [{"qid": q.qid, "kind": q.kind, "text": q.text} for q in self.questions],
        }


def _evenly(items: list, n: int) -> list:
    if len(items) <= n:
        return list(items)
    step = (len(items) - 1) / (n - 1) if n > 1 else 0
    return [items[round(i * step)] for i in range(n)]


def _truncate(diff: str, max_lines: int) -> str:
    lines = diff.splitlines()
    if len(lines) <= max_lines:
        return diff
    return "\n".join(lines[:max_lines]) + f"\n[... diff truncated: {len(lines) - max_lines} more lines ...]\n"


def generate(repo: Path, snapshot: str, snapshot_date: str, ref: str, cfg: dict) -> list[Task]:
    tcfg = cfg["tasks"]
    horizon = (datetime.fromisoformat(snapshot_date) + timedelta(days=cfg["target"].get("horizon_days", 150)))
    at_snapshot = set(R.tracked_files(repo, snapshot))
    code_at_snapshot = sorted(p for p in at_snapshot if is_code(p))

    eligible = []
    for sha, date in R.commits_after(repo, snapshot, ref, horizon.isoformat()):
        changes = R.changed_paths(repo, sha)
        if not changes or len(changes) > tcfg.get("max_files_per_change", 15):
            continue
        all_paths = {p for _, p in changes}
        sources = sorted(p for s, p in changes if s != "A" and p in at_snapshot and classify(p) == "source")
        if not sources:
            continue
        eligible.append((sha, date, changes, all_paths, sources))

    n = tcfg.get("n_tasks", 20)
    if len(eligible) < n:
        print(f"warning: only {len(eligible)} eligible changes in the horizon (wanted {n})")
    k = tcfg.get("candidates_per_task", 8)
    tasks = []
    for ti, (sha, date, changes, all_paths, sources) in enumerate(_evenly(eligible, n)):
        rng = random.Random(f"{tcfg.get('seed', 7)}:{sha}")
        sizes = R.numstat(repo, sha)
        seed = max(sources, key=lambda p: (sizes.get(p, 0), p))
        touched_code = sorted(p for p in all_paths if p in at_snapshot and is_code(p) and p != seed)
        positives = rng.sample(touched_code, min(len(touched_code), k // 2))
        untouched = [p for p in code_at_snapshot if p not in all_paths]
        seed_dir = str(PurePosixPath(seed).parent)
        near = [p for p in untouched if str(PurePosixPath(p).parent) == seed_dir or classify(p) == "test"]
        far = [p for p in untouched if p not in set(near)]
        n_neg = max(2, k - len(positives))
        negatives = rng.sample(near, min(len(near), (n_neg + 1) // 2))
        negatives += rng.sample(far, min(len(far), n_neg - len(negatives)))
        candidates = positives + negatives
        rng.shuffle(candidates)

        task = Task(task_id=f"t{ti:02d}", commit=sha, date=date, title=R.subject(repo, sha),
                    seed_path=seed, seed_diff=_truncate(R.file_diff(repo, sha, seed), tcfg.get("max_diff_lines", 300)))
        for qi, path in enumerate(candidates):
            task.questions.append(Question(
                qid=f"{task.task_id}q{qi:02d}", kind="cochange", path=path,
                text=f"The same change also modifies `{path}`.", outcome=int(path in all_paths)))
        task.questions.append(Question(
            qid=f"{task.task_id}q{len(candidates):02d}", kind="tests",
            text="The change modifies or adds at least one test file.",
            outcome=int(any(classify(p) in ("test", "testdata") for p in all_paths))))
        tasks.append(task)
    return tasks


def save(tasks: list[Task], out: Path) -> None:
    (out / "tasks.json").write_text(json.dumps([asdict(t) for t in tasks], indent=2))
    (out / "tasks_public.json").write_text(json.dumps([t.public() for t in tasks], indent=2))


def load_public(path: Path) -> list[dict]:
    return json.loads(path.read_text())


def load_outcomes(path: Path) -> dict[str, dict]:
    """qid -> {task_id, kind, outcome}."""
    out = {}
    for t in json.loads(path.read_text()):
        for q in t["questions"]:
            out[q["qid"]] = {"task_id": t["task_id"], "kind": q["kind"], "outcome": q["outcome"]}
    return out
