# twoeyes

Do two AI agents that see different parts of a software project infer more together than one agent that sees all of it?

Two agents get complementary, incomplete views of a real repository at a snapshot: **A** sees the architecture (docs, signatures, import graph), **B** sees the implementation (function bodies, tests, commit history). They predict the consequences of real changes made *after* the snapshot, alone and together. Their joint predictions are compared with those of a single agent holding both views at the same token budget.

The design and the reasoning behind the measures are in [docs/paper/twoeyes.pdf](docs/paper/twoeyes.pdf).

## Status

The harness is built and tested end to end with an offline mock backend. No model run yet, so there are no results.

## Quick start

```sh
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest                                   # offline tests (toy repository)

.venv/bin/twoeyes prepare                          # clone target, snapshot, views, tasks (no API calls)
.venv/bin/twoeyes run --mock                       # whole pipeline, offline, meaningless numbers
ant auth login                                     # or set ANTHROPIC_API_KEY
.venv/bin/twoeyes run                              # the real run: calls Claude, costs money
.venv/bin/twoeyes score runs/<run>                 # scores.md, scores.json
```

The configuration is [config/baseline.toml](config/baseline.toml): target repository and snapshot date, task counts, partition scheme, model, budgets.

## The experiment

**Tasks.** Each task is one real change (a merged PR or commit) made after the snapshot. Agents see its title and its diff to one source file, then give probabilities for: "the same change also modifies `path`" (8 files per task, a mix of truly co-changed files and distractors) and "the change touches tests". Outcomes come from git, so they are fixed before anything runs. The baseline uses Click (pallets/click), snapshot 2026-07-01: 20 tasks, 180 statements, 54 true. All of these changes come after the model's training cutoff.

**Conditions.**

| | |
|---|---|
| `A`, `B` | each agent studies its view, writes notes, predicts alone |
| `pool` | A's and B's independent predictions averaged in log-odds (combination without interaction, no extra cost) |
| `A+B` | exchange notes, check each other's claims, ask and answer questions, then 2 rounds of per-task revision; joint = log-odds mean |
| `AB` | one agent with the full view; gets the tokens `A+B` actually used, phase by phase |

**Measures.** Accuracy, Brier score, log loss, and the information gain over the base rate, $\hat I$ (bits per statement). From these:

- `S_team = I(A+B) - I(A) - I(B)`: the synergy of the original design;
- `D_int = I(A+B) - I(AB)`: does talking beat holding everything in one head?
- `D_pool = I(A+B) - I(pool)`: does talking beat averaging?

95% intervals come from resampling whole tasks. `D_int` and `D_pool` are the headline numbers: `S_team` mixes redundancy with synergy, and it is positive whenever the individual agents do worse than the base rate. The writeup explains why.

**Controls built in.** Same model and settings everywhere. Independent predictions are recorded before any exchange. Agents read through sandboxed tools that cannot leave their view. Nothing after the snapshot reaches any view (tested). The public task file has no outcomes. Prediction files are hashed at the end of a run, and `score` refuses to read them if they changed. Refusal fallbacks are off, so a model switch can't happen mid-condition. A second partition (`scheme = "area"`: each agent gets half the code) is the control for partition choice.

## Cost (estimate, not measured)

Budgets are caps on tokens processed (input, cached or not, plus output, summed over requests). At the baseline caps a run can process at most about 70M tokens across all conditions. At Opus 5.5 prices, with most input served from the prompt cache, that is roughly $100–150 worst case. A typical run should use well under the caps. The first real run will give the measured figure, which `scores.md` reports per condition.

## Layout

```
config/baseline.toml        experiment configuration
src/twoeyes/repo.py         git: clone, snapshot, history
src/twoeyes/views.py        the A / B / AB views (and the "area" control partition)
src/twoeyes/tasks.py        prediction tasks from post-snapshot history
src/twoeyes/agent.py        sandboxed tools and the budgeted tool loop
src/twoeyes/conditions.py   prompts and the five conditions
src/twoeyes/metrics.py      scores, information gain, synergy, bootstrap
src/twoeyes/cli.py          prepare / run / score
docs/paper/                 the writeup (make, LuaLaTeX)
work/                       clones, snapshots, views, tasks (not committed)
runs/                       one directory per run: predictions, notes, usage, scores
```

## Next

1. Baseline run on Click; check transcripts by hand for leakage or misuse of tools.
2. Extra controls: one agent studying A then B (structure without a partner), two agents with the same full view (diversity without complementarity), the `area` partition.
3. Longitudinal: snapshots at weeks 2, 4 and 8, carrying notes and concepts forward and testing only on changes after each new snapshot.
