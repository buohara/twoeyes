"""The four conditions, plus a free pooling control.

  A      agent A studies its view, then predicts every task alone.
  B      the same for agent B.
  pool   A's and B's independent predictions averaged in log-odds. No extra inference: it measures
         what combining the two information sets mechanically gives, without interaction.
  A+B    starting from the independent A and B results: the agents exchange notes, question each
         other (each answering from its own view), then revise their predictions for each task over
         several rounds, seeing each other's probabilities and reasons. The joint prediction is the
         log-odds mean of their final answers.
  AB     one agent with the full view (both information sets) and no partner. With
         match_ab_to_team it gets the tokens A+B actually used, phase by phase.

Order of a run: A and B (study, predict), then A+B, then AB, so that AB's budget can be matched.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .agent import AgentError, Usage, View, session

SYSTEM = """You are a careful software engineer taking part in a study of how well people can \
predict the consequences of changes to a code repository they know only in part.

You see the repository at a fixed snapshot through {description}

Your tools read only your view; anything outside it is deliberately hidden. Work from evidence in \
your view and say when you are inferring rather than reading. When asked for probabilities, be \
calibrated: of the statements you give 0.8, about four in five should turn out true."""

STUDY = """Study this repository through your view. Build a working model of it that will let you \
predict the consequences of changes you have not seen yet:

- how the project is organised: components, their responsibilities, and how they depend on each other;
- how changes propagate: which files tend to change together, and why;
- where the tests for each component live, and what kinds of change come with test changes;
- conventions, invariants and recurring patterns.

Later you will be shown proposed changes, one at a time, and asked which other files the same change \
touches. You will have your notes and a small tool budget then, so put in your notes what you will \
need. Keep the notes under about 2,500 words. Use your tools as much as is useful; you have \
roughly {turns} tool turns."""

EXCHANGE = """You studied this repository and wrote the notes below. A partner studied the same \
snapshot through a different view: {partner_description}

YOUR NOTES
{own}

YOUR PARTNER'S NOTES
{partner}

Use your own view to check your partner's claims where you can. Then write revised notes that combine \
both. Look in particular for relations between parts of the project that neither view shows alone, \
and record each as a concept: a short name, a statement, and the evidence from each side. Finally, \
list up to five questions for your partner whose answers would most improve your predictions about \
which files change together; they will answer from their view."""

ANSWER = """Your partner, who sees the repository through a different view, asks you the questions \
below. Answer each from your own view, using your tools; say plainly when your view cannot tell.

{questions}"""

PREDICT = """{notes}

A CHANGE MADE AFTER THE SNAPSHOT
Title: {title}
Part of the change, its diff to `{seed_path}`:
```diff
{seed_diff}
```

For each statement below, give the probability that it is true of this same change, with a one- or \
two-sentence reason. The listed files existed at the snapshot; some were modified by the change and \
some were not. You may use your tools to check details.

{questions}"""

REVISE = """{base}

ROUND {round} OF DISCUSSION WITH YOUR PARTNER
Your partner sees the repository through a different view: {partner_description}
Previous answers, yours and your partner's:

{table}

Consider your partner's reasons, check what you can in your own view, and give your revised \
probabilities. Do not simply average: move only as far as the evidence moves you."""

NOTES_SCHEMA = {
    "type": "object",
    "properties": {"notes": {"type": "string"}},
    "required": ["notes"],
    "additionalProperties": False,
}

EXCHANGE_SCHEMA = {
    "type": "object",
    "properties": {
        "notes": {"type": "string"},
        "concepts": {"type": "array", "items": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "statement": {"type": "string"},
                           "evidence": {"type": "string"}},
            "required": ["name", "statement", "evidence"], "additionalProperties": False}},
        "questions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["notes", "concepts", "questions"],
    "additionalProperties": False,
}

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answers": {"type": "array", "items": {
        "type": "object",
        "properties": {"question": {"type": "string"}, "answer": {"type": "string"}},
        "required": ["question", "answer"], "additionalProperties": False}}},
    "required": ["answers"],
    "additionalProperties": False,
}


def predict_schema(task: dict) -> dict:
    item = {"type": "object",
            "properties": {"probability": {"type": "number"}, "reason": {"type": "string"}},
            "required": ["probability", "reason"], "additionalProperties": False}
    qids = [q["qid"] for q in task["questions"]]
    return {"type": "object", "properties": {q: item for q in qids}, "required": qids,
            "additionalProperties": False}


def clamp(p) -> float:
    try:
        p = float(p)
    except (TypeError, ValueError):
        return 0.5
    return 0.5 if math.isnan(p) else min(max(p, 0.0), 1.0)


def logit_mean(ps: list[float], eps: float = 0.01) -> float:
    zs = [math.log(p / (1 - p)) for p in (min(max(p, eps), 1 - eps) for p in ps)]
    return 1 / (1 + math.exp(-sum(zs) / len(zs)))


def _questions(task: dict) -> str:
    return "\n".join(f"{q['qid']}: {q['text']}" for q in task["questions"])


def _table(task: dict, own: dict, partner: dict) -> str:
    rows = []
    for q in task["questions"]:
        a, b = own.get(q["qid"], {}), partner.get(q["qid"], {})
        rows.append(f"{q['qid']}: {q['text']}\n"
                    f"   you:     {a.get('p', 0.5):.2f}  {a.get('reason', '')}\n"
                    f"   partner: {b.get('p', 0.5):.2f}  {b.get('reason', '')}")
    return "\n".join(rows)


def fname(condition: str) -> str:
    """File name for a condition's predictions: A+B/r1 -> AplusB_r1.jsonl."""
    return condition.replace("+", "plus").replace("/", "_") + ".jsonl"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Runner:
    def __init__(self, cfg: dict, prepared: Path, run_dir: Path, backend):
        self.cfg, self.prepared, self.run_dir, self.backend = cfg, prepared, run_dir, backend
        self.model, self.budget = cfg["model"], cfg["budget"]
        self.tasks = json.loads((prepared / "tasks_public.json").read_text())
        self.desc = json.loads((prepared / "views" / "descriptions.json").read_text())
        self.views = {v: View(prepared / "views" / v) for v in ("A", "B", "AB")}
        self.sem = asyncio.Semaphore(self.budget.get("concurrency", 4))
        self.usage: dict[tuple[str, str], Usage] = defaultdict(Usage)
        self.failures: list[dict] = []
        for d in ("transcripts", "predictions", "notes"):
            (run_dir / d).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ plumbing

    async def _session(self, condition: str, phase: str, view: str, name: str, prompt: str,
                       schema: dict, turns: int, tokens: int) -> dict | None:
        system = SYSTEM.format(description=self.desc[view])
        log = self.run_dir / "transcripts" / condition.replace("+", "plus") / f"{phase}-{name}.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        async with self.sem:
            try:
                answer, usage = await session(self.backend, self.views[view], self.model, system, prompt,
                                              schema, turns, tokens, log,
                                              context_cap=self.budget.get("context_cap", 0))
            except AgentError as e:
                self.failures.append({"condition": condition, "phase": phase, "name": name, "error": str(e)})
                print(f"  ! {condition} {phase} {name}: {e}")
                return None
        self.usage[(condition, phase)] += usage
        return answer

    def _save_preds(self, condition: str, preds: dict[str, dict]) -> None:
        path = self.run_dir / "predictions" / fname(condition)
        with path.open("w") as f:
            for t in self.tasks:
                for q in t["questions"]:
                    if q["qid"] in preds:
                        f.write(json.dumps({"qid": q["qid"], "task_id": t["task_id"], **preds[q["qid"]]}) + "\n")

    def _note(self, name: str, data) -> None:
        (self.run_dir / "notes" / f"{name}.json").write_text(json.dumps(data, indent=2))

    @staticmethod
    def _parse(task: dict, answer: dict | None) -> dict[str, dict]:
        if answer is None:
            return {}
        return {q["qid"]: {"p": clamp(answer.get(q["qid"], {}).get("probability")),
                           "reason": answer.get(q["qid"], {}).get("reason", "")}
                for q in task["questions"] if q["qid"] in answer}

    # ------------------------------------------------------------ phases

    async def study(self, condition: str, view: str, turns: int, tokens: int) -> str:
        ans = await self._session(condition, "study", view, view, STUDY.format(turns=turns),
                                  NOTES_SCHEMA, turns, tokens)
        notes = (ans or {}).get("notes", "")
        self._note(f"{condition}-study-{view}", {"notes": notes})
        return notes

    async def predict(self, condition: str, view: str, notes: str, task: dict, turns: int, tokens: int,
                      phase: str = "predict", revise: dict | None = None) -> dict[str, dict]:
        base = PREDICT.format(notes=f"YOUR NOTES FROM STUDYING THE REPOSITORY\n{notes}", title=task["title"],
                              seed_path=task["seed_path"], seed_diff=task["seed_diff"],
                              questions=_questions(task))
        prompt = REVISE.format(base=base, **revise) if revise else base
        ans = await self._session(condition, phase, view, f"{task['task_id']}-{view}", prompt,
                                  predict_schema(task), turns, tokens)
        return self._parse(task, ans)

    async def predict_all(self, condition: str, view: str, notes: str, turns: int, tokens: int) -> dict[str, dict]:
        results = await asyncio.gather(*(self.predict(condition, view, notes, t, turns, tokens) for t in self.tasks))
        return {qid: v for r in results for qid, v in r.items()}

    # ------------------------------------------------------------ conditions

    async def run(self, conditions: list[str]) -> dict:
        b = self.budget
        started = datetime.now(timezone.utc).isoformat()
        out: dict[str, dict] = {}

        print("A, B: study")
        notes = dict(zip("AB", await asyncio.gather(
            self.study("A", "A", b["study_turns"], b["study_tokens"]),
            self.study("B", "B", b["study_turns"], b["study_tokens"]))))
        print("A, B: predict")
        indep = dict(zip("AB", await asyncio.gather(
            self.predict_all("A", "A", notes["A"], b["predict_turns"], b["predict_tokens"]),
            self.predict_all("B", "B", notes["B"], b["predict_turns"], b["predict_tokens"]))))
        out["A"], out["B"] = indep["A"], indep["B"]
        out["pool"] = {q: {"p": logit_mean([indep["A"][q]["p"], indep["B"][q]["p"]]), "reason": ""}
                       for q in indep["A"] if q in indep["B"]}

        if "A+B" in conditions:
            print("A+B: exchange")
            ex = dict(zip("AB", await asyncio.gather(*(
                self._session("A+B", "exchange", v, v,
                              EXCHANGE.format(partner_description=self.desc[o], own=notes[v], partner=notes[o]),
                              EXCHANGE_SCHEMA, b["exchange_turns"], b["exchange_tokens"])
                for v, o in (("A", "B"), ("B", "A"))))))
            ex = {v: e or {"notes": notes[v], "concepts": [], "questions": []} for v, e in ex.items()}
            ans = dict(zip("AB", await asyncio.gather(*(
                self._session("A+B", "answer", v, v,
                              ANSWER.format(questions="\n".join(f"- {q}" for q in ex[o]["questions"]) or "(none)"),
                              ANSWER_SCHEMA, b["exchange_turns"], b["exchange_tokens"])
                for v, o in (("A", "B"), ("B", "A"))))))
            team_notes = {}
            for v, o in (("A", "B"), ("B", "A")):
                qa = "\n".join(f"Q: {x['question']}\nA: {x['answer']}" for x in (ans[o] or {}).get("answers", []))
                team_notes[v] = (f"{ex[v]['notes']}\n\nYOUR QUESTIONS TO YOUR PARTNER, AND THEIR ANSWERS\n{qa or '(none)'}")
            self._note("A+B-exchange", {"exchange": ex, "answers": ans, "team_notes": team_notes})
            self._note("A+B-concepts", {v: ex[v]["concepts"] for v in "AB"})

            print(f"A+B: {b['rounds']} rounds of revision")
            prev = indep
            for r in range(1, b["rounds"] + 1):
                async def revise(task, v, o, r=r, prev=prev):
                    return await self.predict(
                        "A+B", v, team_notes[v], task, b["predict_turns"], b["predict_tokens"], phase=f"round{r}",
                        revise={"round": r, "partner_description": self.desc[o],
                                "table": _table(task, prev[v], prev[o])})
                res = await asyncio.gather(*(revise(t, v, o) for t in self.tasks for v, o in (("A", "B"), ("B", "A"))))
                new = {"A": {}, "B": {}}
                for i, r_ in enumerate(res):
                    new["A" if i % 2 == 0 else "B"].update(r_)
                # A question an agent failed to revise keeps its previous answer.
                prev = {v: {q: new[v].get(q, prev[v][q]) for q in prev[v]} for v in "AB"}
                joint = {q: {"p": logit_mean([prev["A"][q]["p"], prev["B"][q]["p"]]), "reason": ""}
                         for q in prev["A"] if q in prev["B"]}
                out[f"A+B/r{r}"] = joint
            out["A+B"] = out[f"A+B/r{b['rounds']}"]
            out["A+B/A"], out["A+B/B"] = prev["A"], prev["B"]

        if "AB" in conditions:
            study_turns, study_tokens = 2 * b["study_turns"], 2 * b["study_tokens"]
            predict_turns, predict_tokens = 2 * b["predict_turns"], 2 * b["predict_tokens"]
            if b.get("match_ab_to_team", True) and "A+B" in conditions:
                # Team cost = the independent phases plus everything the interaction added.
                team_study = sum(self.usage[(c, p)].processed for c, p in
                                 (("A", "study"), ("B", "study"), ("A+B", "exchange"), ("A+B", "answer")))
                team_predict = sum(u.processed for (c, p), u in self.usage.items()
                                   if (c in ("A", "B") and p == "predict") or (c == "A+B" and p.startswith("round")))
                study_tokens = max(team_study, 1)
                predict_tokens = max(team_predict // max(len(self.tasks), 1), 1)
                study_turns = 2 * b["study_turns"] + 2 * b["exchange_turns"]
                predict_turns = 2 * b["predict_turns"] * (1 + b["rounds"])
            print(f"AB: study (budget {study_tokens:,} tokens), predict ({predict_tokens:,} tokens per task)")
            notes["AB"] = await self.study("AB", "AB", study_turns, study_tokens)
            out["AB"] = await self.predict_all("AB", "AB", notes["AB"], predict_turns, predict_tokens)
            ab_budget = {"study_tokens": study_tokens, "predict_tokens_per_task": predict_tokens,
                         "study_turns": study_turns, "predict_turns": predict_turns}
        else:
            ab_budget = None

        for cond, preds in out.items():
            self._save_preds(cond, preds)
        manifest = {
            "started": started,
            "finished": datetime.now(timezone.utc).isoformat(),
            "conditions": sorted(out),
            "ab_budget": ab_budget,
            "failures": self.failures,
            "usage": {f"{c}/{p}": u.to_dict(self.model) for (c, p), u in sorted(self.usage.items())},
            "usage_by_condition": self._by_condition(),
            # Hashes taken before scoring: `twoeyes score` refuses predictions that changed afterwards.
            "prediction_files": {c: fname(c) for c in sorted(out)},
            "prediction_sha256": {f.name: sha256(f) for f in sorted((self.run_dir / "predictions").glob("*.jsonl"))},
        }
        return manifest

    def _by_condition(self) -> dict:
        total: dict[str, Usage] = defaultdict(Usage)
        for (c, _), u in self.usage.items():
            total[c] += u
        team = Usage()
        for c in ("A", "B", "A+B"):
            team += total.get(c, Usage())
        result = {c: u.to_dict(self.model) for c, u in sorted(total.items())}
        if "A+B" in total:
            result["A+B (incl. A, B)"] = team.to_dict(self.model)
        return result
