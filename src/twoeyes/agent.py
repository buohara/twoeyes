"""One agent working inside one view: a tool loop with a hard budget and full token accounting.

The loop is written out by hand (not the SDK tool runner) so that the harness controls exactly
what each agent can read, stops it at the budget, and logs every request.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

MAX_TOOL_CHARS = 12_000

TOOLS = [
    {
        "name": "list_files",
        "description": "List files and directories under a directory of your view, recursively to the given depth.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory relative to the view root; '.' for the root."},
                "depth": {"type": "integer", "description": "How many levels to descend (1-4)."},
            },
            "required": ["path", "depth"],
            "additionalProperties": False,
        },
    },
    {
        "name": "read_file",
        "description": ("Read lines of a file in your view. Output is capped at about 12,000 characters; "
                        "read long files in ranges."),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer", "description": "1-based first line."},
                "end_line": {"type": "integer", "description": "Last line, inclusive; 0 for end of file."},
            },
            "required": ["path", "start_line", "end_line"],
            "additionalProperties": False,
        },
    },
    {
        "name": "grep",
        "description": "Search the files of your view for a regular expression. Returns path:line: text, up to 200 matches.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Python regular expression."},
                "path": {"type": "string", "description": "Directory or file to search; '.' for the whole view."},
            },
            "required": ["pattern", "path"],
            "additionalProperties": False,
        },
    },
]


class ToolError(Exception):
    pass


class View:
    """Read-only, sandboxed access to one view directory."""

    def __init__(self, root: Path):
        self.root = root.resolve()

    def _resolve(self, rel: str) -> Path:
        p = (self.root / rel).resolve()
        if not p.is_relative_to(self.root):
            raise ToolError(f"{rel}: outside your view")
        if not p.exists():
            raise ToolError(f"{rel}: not in your view")
        return p

    def _rel(self, p: Path) -> str:
        return str(p.relative_to(self.root)) or "."

    def list_files(self, path: str, depth: int) -> str:
        base = self._resolve(path)
        if not base.is_dir():
            raise ToolError(f"{path}: not a directory")
        depth = max(1, min(depth, 4))
        lines = []
        for p in sorted(base.rglob("*")):
            rel = p.relative_to(base)
            if len(rel.parts) > depth:
                continue
            lines.append(self._rel(p) + ("/" if p.is_dir() else f"  ({p.stat().st_size} B)"))
        return _cap("\n".join(lines) or "(empty)")

    def read_file(self, path: str, start_line: int, end_line: int) -> str:
        p = self._resolve(path)
        if not p.is_file():
            raise ToolError(f"{path}: not a file")
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, start_line)
        end = len(lines) if end_line <= 0 else min(end_line, len(lines))
        body = "\n".join(f"{i:5d}  {lines[i - 1]}" for i in range(start, end + 1))
        return _cap(f"{path} (lines {start}-{end} of {len(lines)})\n{body}")

    def grep(self, pattern: str, path: str) -> str:
        try:
            rx = re.compile(pattern)
        except re.error as e:
            raise ToolError(f"bad pattern: {e}")
        base = self._resolve(path)
        files = [base] if base.is_file() else sorted(f for f in base.rglob("*") if f.is_file())
        hits = []
        for f in files:
            for i, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{self._rel(f)}:{i}: {line[:300]}")
                    if len(hits) >= 200:
                        return _cap("\n".join(hits) + "\n[stopped at 200 matches]")
        return _cap("\n".join(hits) or "(no matches)")

    def run(self, name: str, args: dict) -> str:
        if name == "list_files":
            return self.list_files(str(args["path"]), int(args["depth"]))
        if name == "read_file":
            return self.read_file(str(args["path"]), int(args["start_line"]), int(args["end_line"]))
        if name == "grep":
            return self.grep(str(args["pattern"]), str(args["path"]))
        raise ToolError(f"unknown tool {name}")


def _cap(text: str) -> str:
    if len(text) <= MAX_TOOL_CHARS:
        return text
    return text[:MAX_TOOL_CHARS] + f"\n[output capped: {len(text) - MAX_TOOL_CHARS} more characters; narrow the request]"


@dataclass
class Usage:
    requests: int = 0
    input: int = 0
    cache_write: int = 0
    cache_read: int = 0
    output: int = 0
    tool_calls: int = 0
    compactions: int = 0

    @property
    def processed(self) -> int:
        return self.input + self.cache_write + self.cache_read + self.output

    def add_response(self, u) -> None:
        self.requests += 1
        self.input += getattr(u, "input_tokens", 0) or 0
        self.cache_write += getattr(u, "cache_creation_input_tokens", 0) or 0
        self.cache_read += getattr(u, "cache_read_input_tokens", 0) or 0
        self.output += getattr(u, "output_tokens", 0) or 0

    def __iadd__(self, other: "Usage") -> "Usage":
        for k in ("requests", "input", "cache_write", "cache_read", "output", "tool_calls", "compactions"):
            setattr(self, k, getattr(self, k) + getattr(other, k))
        return self

    def cost(self, m: dict) -> float:
        return (self.input * m.get("price_input", 0) + self.output * m.get("price_output", 0)
                + self.cache_write * m.get("price_cache_write", 0)
                + self.cache_read * m.get("price_cache_read", 0)) / 1e6

    def to_dict(self, m: dict | None = None) -> dict:
        d = asdict(self) | {"processed": self.processed}
        if m:
            d["cost_usd"] = round(self.cost(m), 4)
        return d


class AgentError(Exception):
    pass


def _dump(block) -> dict:
    if isinstance(block, dict):
        return block
    if hasattr(block, "model_dump"):
        return block.model_dump(mode="json", exclude_none=True)
    return dict(vars(block))


MEMORY_NOTE = ("Your working memory is full and is about to be cleared. Write down everything from this "
               "step that you will need to finish it: what you have found, with file names and details, "
               "what you still mean to check, and your current answers if you have any. After this, you "
               "will see only the original request and these notes. Keep them under about 1,500 words.")

MEMORY_SCHEMA = {
    "type": "object",
    "properties": {"working_notes": {"type": "string"}},
    "required": ["working_notes"],
    "additionalProperties": False,
}

BUDGET_NOTE = ("Your budget for this step is used up. Do not call any more tools: give your final "
               "answer now, in the required JSON format, from what you have learned.")


async def session(backend, view: View, model: dict, system: str, prompt: str, schema: dict,
                  max_turns: int, max_tokens_budget: int, log: Path | None = None,
                  context_cap: int = 0) -> tuple[dict, Usage]:
    """Run one tool loop until the agent answers in `schema`. Returns (parsed answer, usage).

    context_cap > 0 limits the agent's working memory: once its conversation exceeds that many
    tokens, it writes working notes and the conversation restarts from the request plus the notes.
    """
    usage = Usage()
    messages: list[dict] = [{"role": "user", "content": prompt}]
    logf = log.open("a") if log else None
    try:
        last = 0  # tokens processed by the previous request; the next one is at least as large
        for turn in range(max_turns + 1):
            final = turn == max_turns or usage.processed + last >= max_tokens_budget
            kwargs = dict(
                model=model["name"], max_tokens=model.get("max_tokens", 32000), system=system,
                messages=messages, tools=TOOLS, cache_control={"type": "ephemeral"},
                output_config={"effort": model.get("effort", "high"),
                               "format": {"type": "json_schema", "schema": schema}},
            )
            if final:
                kwargs["tool_choice"] = {"type": "none"}
            resp = await backend.create(**kwargs)
            before = usage.processed
            usage.add_response(resp.usage)
            last = usage.processed - before  # = the conversation's current size in tokens
            if logf:
                logf.write(json.dumps({"turn": turn, "stop_reason": resp.stop_reason,
                                       "usage": _dump(resp.usage),
                                       "content": [_dump(b) for b in resp.content]}) + "\n")
            if resp.stop_reason == "refusal":
                raise AgentError(f"refusal: {getattr(resp, 'stop_details', None)}")
            if resp.stop_reason == "max_tokens":
                raise AgentError("hit max_tokens before answering")
            messages.append({"role": "assistant", "content": resp.content})
            tool_uses = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
            if tool_uses:
                # Leave room for the final answer: stop once one more request would cross the budget.
                over = turn + 1 >= max_turns or usage.processed + 2 * last >= max_tokens_budget
                results = []
                for b in tool_uses:
                    usage.tool_calls += 1
                    if over:
                        results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": True,
                                        "content": "Not run: budget used up."})
                        continue
                    try:
                        out, err = view.run(b.name, b.input), False
                    except ToolError as e:
                        out, err = f"Error: {e}", True
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": out, "is_error": err})
                if over:
                    results.append({"type": "text", "text": BUDGET_NOTE})
                messages.append({"role": "user", "content": results})
                if context_cap and not over and last >= context_cap:
                    messages[-1]["content"].append({"type": "text", "text": MEMORY_NOTE})
                    notes, used = await _write_notes(backend, model, system, messages)
                    usage += used
                    usage.compactions += 1
                    if logf:
                        logf.write(json.dumps({"turn": turn, "compaction": usage.compactions,
                                               "working_notes": notes}) + "\n")
                    messages = [{"role": "user", "content": (
                        f"{prompt}\n\nWORKING NOTES FROM YOUR EARLIER WORK ON THIS REQUEST "
                        f"(your memory was cleared {usage.compactions} time(s); the notes are all you kept):\n{notes}")}]
                    last = 0
                continue
            text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", None) == "text")
            try:
                return json.loads(text), usage
            except json.JSONDecodeError:
                if final:
                    raise AgentError(f"answer is not valid JSON: {text[:200]!r}")
                messages.append({"role": "user", "content": "Answer in the required JSON format."})
        raise AgentError("no answer within the turn limit")
    finally:
        if logf:
            logf.close()


async def _write_notes(backend, model: dict, system: str, messages: list) -> tuple[str, Usage]:
    """Ask the agent to write its working notes before its memory is cleared."""
    used = Usage()
    resp = await backend.create(
        model=model["name"], max_tokens=model.get("max_tokens", 32000), system=system, messages=messages,
        tools=TOOLS, tool_choice={"type": "none"}, cache_control={"type": "ephemeral"},
        output_config={"effort": model.get("effort", "high"),
                       "format": {"type": "json_schema", "schema": MEMORY_SCHEMA}})
    used.add_response(resp.usage)
    text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", None) == "text")
    try:
        return str(json.loads(text)["working_notes"]), used
    except (json.JSONDecodeError, KeyError, TypeError):
        return text, used
