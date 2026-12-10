"""Git helpers: clone, choose a snapshot, read history after it."""

from __future__ import annotations

import subprocess
import tarfile
import io
from pathlib import Path


def git(repo: Path, *args: str) -> str:
    out = subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
    return out.stdout.decode("utf-8", errors="replace")


def clone(url: str, dest: Path) -> None:
    """Full clone (task generation diffs many commits; lazy blob fetching is far slower)."""
    if (dest / ".git").exists():
        git(dest, "fetch", "--quiet", "origin")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--quiet", "--no-checkout", url, str(dest)],
                   check=True)


def default_ref(repo: Path) -> str:
    try:
        head = git(repo, "symbolic-ref", "refs/remotes/origin/HEAD").strip()
        return head.removeprefix("refs/remotes/")
    except subprocess.CalledProcessError:
        return "HEAD"


def snapshot_commit(repo: Path, ref: str, before: str) -> tuple[str, str]:
    """Last first-parent commit on `ref` committed before `before` (YYYY-MM-DD). Returns (sha, iso date)."""
    line = git(repo, "log", "--first-parent", "-1", f"--before={before}", "--format=%H%x09%cI", ref).strip()
    if not line:
        raise SystemExit(f"no commit on {ref} before {before}")
    sha, date = line.split("\t")
    return sha, date


def commits_after(repo: Path, snapshot: str, ref: str, until: str) -> list[tuple[str, str]]:
    """First-parent commits after `snapshot` up to `until`, oldest first. Merges count as one change."""
    out = git(repo, "log", "--first-parent", "--reverse", f"--until={until}", "--format=%H%x09%cI",
              f"{snapshot}..{ref}")
    return [tuple(line.split("\t")) for line in out.splitlines() if line.strip()]  # type: ignore[misc]


def tracked_files(repo: Path, sha: str) -> list[str]:
    return [p for p in git(repo, "ls-tree", "-r", "--name-only", sha).splitlines() if p]


def subject(repo: Path, sha: str) -> str:
    return git(repo, "log", "-1", "--format=%s", sha).strip()


def changed_paths(repo: Path, sha: str) -> list[tuple[str, str]]:
    """(status, path) for the change sha^1..sha. Renames report the old path (the one at the snapshot)."""
    out = git(repo, "diff", "--name-status", "-M", f"{sha}^1", sha)
    rows = []
    for line in out.splitlines():
        cols = line.split("\t")
        status = cols[0][0]
        rows.append((status, cols[1]))
        if status in "RC" and len(cols) > 2:
            rows.append(("A", cols[2]))
    return rows


def numstat(repo: Path, sha: str) -> dict[str, int]:
    """Lines added plus deleted per path for sha^1..sha (binary files count 0)."""
    sizes = {}
    for line in git(repo, "diff", "--numstat", "--no-renames", f"{sha}^1", sha).splitlines():
        a, d, path = line.split("\t", 2)
        sizes[path] = (int(a) if a.isdigit() else 0) + (int(d) if d.isdigit() else 0)
    return sizes


def file_diff(repo: Path, sha: str, path: str) -> str:
    return git(repo, "diff", "--no-renames", f"{sha}^1", sha, "--", path)


def history_log(repo: Path, sha: str, n: int) -> str:
    """The n first-parent commits up to and including `sha`, with the files each one touched."""
    return git(repo, "log", "--first-parent", "-n", str(n), "--format=commit %h %cs%n    %s",
               "--stat=120", "--stat-graph-width=20", sha)


def export_tree(repo: Path, sha: str, dest: Path) -> None:
    """Write the tree at `sha` into `dest`, skipping symlinks and anything that would escape `dest`."""
    dest.mkdir(parents=True, exist_ok=True)
    data = subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", sha],
                          check=True, capture_output=True).stdout
    root = dest.resolve()
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for member in tar.getmembers():
            if not (member.isfile() or member.isdir()):
                continue
            target = (root / member.name).resolve()
            if not target.is_relative_to(root):
                continue
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            f = tar.extractfile(member)
            if f is not None:
                target.write_bytes(f.read())
