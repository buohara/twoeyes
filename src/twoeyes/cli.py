"""Command line: prepare a snapshot, run the conditions, score a run."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import config as C
from . import metrics as M
from . import repo as R
from . import tasks as T
from . import views as V
from .conditions import Runner, sha256

ALL_CONDITIONS = ["A", "B", "A+B", "AB"]


def cmd_prepare(args) -> Path:
    cfg = C.load(args.config)
    t = cfg["target"]
    clone = C.prepared_dir(cfg) / "repo"
    print(f"clone {t['url']} -> {clone}")
    R.clone(t["url"], clone)
    ref = t.get("ref") or R.default_ref(clone)
    sha, date = R.snapshot_commit(clone, ref, t["snapshot_date"])
    if t.get("model_cutoff") and date[:10] < t["model_cutoff"]:
        print(f"warning: snapshot {date[:10]} is before the model cutoff {t['model_cutoff']}; "
              "the model may have seen the changes used as ground truth")
    out = C.prepared_dir(cfg, sha)
    print(f"snapshot {sha[:12]} ({date}) on {ref} -> {out}")
    snap = out / "snapshot"
    if not snap.exists():
        R.export_tree(clone, sha, snap)
    paths = R.tracked_files(clone, sha)
    history = R.history_log(clone, sha, t.get("history_commits", 300))
    views = V.build(snap, out / "views", paths, history, cfg["partition"].get("scheme", "role"))
    for name, d in views.items():
        s = V.stats(d)
        print(f"  view {name:2s}: {s['files']:5d} files, {s['bytes'] / 1e6:6.2f} MB")
    tasks = T.generate(clone, sha, date, ref, cfg)
    T.save(tasks, out)
    n_q = sum(len(x.questions) for x in tasks)
    pos = sum(q.outcome for x in tasks for q in x.questions)
    print(f"  {len(tasks)} tasks, {n_q} questions, {pos} true ({pos / max(n_q, 1):.0%})")
    (out / "prepared.json").write_text(json.dumps({
        "target": t, "ref": ref, "snapshot": sha, "snapshot_date": date,
        "scheme": cfg["partition"].get("scheme", "role"),
        "tasks_sha256": sha256(out / "tasks.json"),
        "prepared": datetime.now(timezone.utc).isoformat()}, indent=2))
    return out


def _find_prepared(cfg: dict) -> Path:
    base = C.prepared_dir(cfg)
    scheme = cfg["partition"].get("scheme", "role")
    found = sorted(p.parent for p in base.glob(f"*-{scheme}/prepared.json"))
    if not found:
        sys.exit(f"nothing prepared under {base}; run `twoeyes prepare` first")
    if len(found) > 1:
        sys.exit(f"several snapshots under {base}; pass --prepared")
    return found[0]


def cmd_run(args) -> Path:
    cfg = C.load(args.config)
    prepared = Path(args.prepared) if args.prepared else _find_prepared(cfg)
    conditions = args.conditions.split(",") if args.conditions else ALL_CONDITIONS
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(cfg["output"].get("runs_dir", "runs")) / f"{stamp}-{cfg['target']['name']}{'-mock' if args.mock else ''}"
    run_dir.mkdir(parents=True)
    if args.mock:
        from .backends import MockBackend
        backend = MockBackend()
    else:
        from .backends import AnthropicBackend
        backend = AnthropicBackend()
    print(f"run {run_dir} ({'mock' if args.mock else cfg['model']['name']}), conditions {conditions}")
    manifest = asyncio.run(Runner(cfg, prepared, run_dir, backend).run(conditions))
    manifest |= {"config": {k: v for k, v in cfg.items() if not k.startswith("_")}, "prepared": str(prepared),
                 "prepared_info": json.loads((prepared / "prepared.json").read_text()), "mock": args.mock}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"done. score with: twoeyes score {run_dir}")
    return run_dir


def cmd_score(args) -> dict:
    run_dir = Path(args.run)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    for name, digest in manifest["prediction_sha256"].items():
        if sha256(run_dir / "predictions" / name) != digest:
            sys.exit(f"{name} changed after the run; refusing to score")
    prepared = Path(manifest["prepared"])
    if sha256(prepared / "tasks.json") != manifest["prepared_info"]["tasks_sha256"]:
        sys.exit("tasks.json changed since the run was prepared")
    outcomes = T.load_outcomes(prepared / "tasks.json")

    preds = {}
    for cond, fn in manifest["prediction_files"].items():
        preds[cond] = {json.loads(l)["qid"]: json.loads(l)["p"] for l in (run_dir / "predictions" / fn).read_text().splitlines()}
    main = [c for c in ("A", "B", "pool", "A+B", "AB") if c in preds]
    common = set(outcomes)
    for c in main:
        common &= preds[c].keys()
    rows = [{"qid": q, **outcomes[q]} for q in sorted(common)]
    if not rows:
        sys.exit("no question was answered in every condition")

    scores = {c: M.score(rows, p) for c, p in preds.items() if set(p) >= common}
    by_kind = {k: {c: M.score([r for r in rows if r["kind"] == k], preds[c]) for c in main}
               for k in sorted({r["kind"] for r in rows})}
    result = {
        "n_questions": len(rows), "n_tasks": len({r["task_id"] for r in rows}),
        "n_dropped": len(outcomes) - len(rows), "base_rates": M.base_rates(rows),
        "scores": scores, "by_kind": by_kind,
        "derived": M.derived({c: scores[c] for c in main}),
        "ci95": M.bootstrap(rows, {c: preds[c] for c in main}, n_boot=args.boot),
        "complementarity": M.complementarity(rows, preds["A"], preds["B"]) if {"A", "B"} <= preds.keys() else None,
        "usage": manifest.get("usage_by_condition"), "mock": manifest.get("mock"),
    }
    (run_dir / "scores.json").write_text(json.dumps(result, indent=2))
    md = report(result)
    (run_dir / "scores.md").write_text(md)
    print(md)
    return result


def report(r: dict) -> str:
    ci = r["ci95"]
    f = lambda c, k: f"{r['scores'][c][k]:.3f}" + (f" [{ci[f'{c}.{k}'][0]:.3f}, {ci[f'{c}.{k}'][1]:.3f}]" if f"{c}.{k}" in ci else "")
    lines = [f"# Scores{' (MOCK BACKEND: numbers are meaningless)' if r.get('mock') else ''}", "",
             f"{r['n_questions']} questions in {r['n_tasks']} tasks ({r['n_dropped']} dropped: unanswered in some condition). "
             f"Base rates: " + ", ".join(f"{k} {v:.2f}" for k, v in r["base_rates"].items()) + ". "
             "Brackets: 95% intervals from resampling tasks.", "",
             "| condition | accuracy | Brier | log loss (bits) | info gain (bits/question) | tokens | cost ($) |",
             "|---|---|---|---|---|---|---|"]
    usage = r.get("usage") or {}
    order = ["A", "B", "pool", "A+B", "AB"]
    for c in sorted(r["scores"], key=lambda c: (order.index(c.split("/")[0]) if c.split("/")[0] in order else 9, c)):
        u = usage.get("A+B (incl. A, B)" if c == "A+B" else c, {})
        lines.append(f"| {c} | {f(c, 'accuracy')} | {f(c, 'brier')} | {f(c, 'logloss_bits')} | {f(c, 'info_bits')} "
                     f"| {u.get('processed', '')} | {u.get('cost_usd', '')} |")
    lines += ["", "| quantity | value |", "|---|---|"]
    for k, v in r["derived"].items():
        lines.append(f"| {k} | {v:+.3f} [{ci[k][0]:+.3f}, {ci[k][1]:+.3f}] |")
    if r.get("complementarity"):
        lines += ["", "A vs B (independent): " + ", ".join(f"{k} {v:.2f}" for k, v in r["complementarity"].items())]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="twoeyes", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="clone the target, take the snapshot, build views and tasks")
    p.add_argument("--config", default="config/baseline.toml")
    p.set_defaults(func=cmd_prepare)
    p = sub.add_parser("run", help="run the conditions (calls the model unless --mock)")
    p.add_argument("--config", default="config/baseline.toml")
    p.add_argument("--prepared", help="prepared snapshot directory (default: the only one for this config)")
    p.add_argument("--conditions", help=f"comma-separated subset of {','.join(ALL_CONDITIONS)}")
    p.add_argument("--mock", action="store_true", help="offline deterministic backend, for testing the pipeline")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("score", help="score a finished run against the outcomes")
    p.add_argument("run")
    p.add_argument("--boot", type=int, default=2000)
    p.set_defaults(func=cmd_score)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
