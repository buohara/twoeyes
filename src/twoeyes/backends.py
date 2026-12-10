"""Model backends: the Anthropic API, and a deterministic mock for testing the pipeline offline."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field


class AnthropicBackend:
    """Claude through the Messages API. Credentials: `ant auth login` or ANTHROPIC_API_KEY.

    Refusal fallbacks are deliberately not enabled: a fallback would switch models mid-condition
    and break the same-model control. A refusal is recorded as a failed session instead.
    """

    def __init__(self, max_retries: int = 5):
        import anthropic

        self.client = anthropic.AsyncAnthropic(max_retries=max_retries)

    async def create(self, **kwargs):
        async with self.client.messages.stream(**kwargs) as stream:
            return await stream.get_final_message()


@dataclass
class _Block:
    type: str
    text: str = ""
    id: str = ""
    name: str = ""
    input: dict = field(default_factory=dict)

    def model_dump(self, **_):
        return {k: v for k, v in vars(self).items() if v not in ("", {}, None)}


@dataclass
class _Usage:
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0

    def model_dump(self, **_):
        return dict(vars(self))


@dataclass
class _Response:
    content: list
    stop_reason: str
    usage: _Usage


def _fake(schema: dict, seed: str):
    """A value that satisfies `schema`, varying deterministically with `seed`."""
    t = schema.get("type")
    if t == "object":
        return {k: _fake(v, f"{seed}/{k}") for k, v in schema.get("properties", {}).items()}
    if t == "array":
        return [_fake(schema["items"], f"{seed}/0")]
    if t == "number":
        h = int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16)
        return round(0.05 + 0.9 * (h / 0xFFFFFFFF), 3)
    if t == "integer":
        return 0
    if t == "boolean":
        return False
    return f"mock {seed[-40:]}"


class MockBackend:
    """Calls one tool on the first turn, then answers with schema-valid fake JSON."""

    def __init__(self):
        self.calls = 0

    async def create(self, **kwargs):
        self.calls += 1
        messages = kwargs["messages"]
        text = json.dumps(messages, default=str)
        usage = _Usage(input_tokens=len(text) // 4, output_tokens=200)
        first = sum(1 for m in messages if m["role"] == "assistant") == 0
        if first and kwargs.get("tool_choice", {}).get("type") != "none":
            return _Response([_Block("tool_use", id=f"tu_{self.calls}", name="list_files",
                                     input={"path": ".", "depth": 1})], "tool_use", usage)
        schema = kwargs["output_config"]["format"]["schema"]
        seed = hashlib.sha256(text.encode()).hexdigest()
        return _Response([_Block("text", text=json.dumps(_fake(schema, seed)))], "end_turn", usage)
