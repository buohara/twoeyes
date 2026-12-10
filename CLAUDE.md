# twoeyes

Proposal: do distillations of a corpus from different perspectives, aggregated, expose structure
that single distillations and raw text do not? See [README.md](README.md) and
[docs/paper/contextual-triangulation.tex](docs/paper/contextual-triangulation.tex). The code in `src/twoeyes/` is the harness from an
earlier two-view design; the proposal reuses parts of it.

## Commands

```sh
.venv/bin/pytest                          # offline tests
.venv/bin/twoeyes prepare                 # snapshot, views, tasks (no API calls)
.venv/bin/twoeyes run --mock              # offline pipeline check
.venv/bin/twoeyes run                     # real run: costs money, ask the user first
.venv/bin/twoeyes score runs/<run>
cd docs/paper && make                     # writeup (LuaLaTeX)
```

## Rules

- Report only measured numbers as results; label estimates as estimates. Mock-backend numbers are
  never results.
- Ground truth must stay hidden from agents: nothing after the snapshot in any view, no outcomes in
  `tasks_public.json`, tools sandboxed to the view. Keep the tests that check this passing.
- All conditions use the same model and settings. Do not add refusal fallbacks or model routing.
- `D_int` (A+B vs AB) and `D_pool` (A+B vs pool) are the headline comparisons; `S_team` is
  reported but is not evidence of synergy on its own (it mixes redundancy and synergy).
