# Contextual Triangulation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25053959.svg)](https://doi.org/10.5281/zenodo.25053959)

Proposal for an experiment: can several agents, each holding a disjoint and smaller view of a corpus, extract structure from it and aggregate that structure upward to a central agent more efficiently than a single agent holding the corpus in one large context?

The proposal is [docs/paper/contextual-triangulation.pdf](docs/paper/contextual-triangulation.pdf) (source: [contextual-triangulation.tex](docs/paper/contextual-triangulation.tex)). It defines the measure, six hypotheses, the method, and the results that would reject each hypothesis. It has not been run.

## Measure

Structure extracted is measured as the reduction in a frozen reference model's log-perplexity on held-out files of the corpus. For texts $D$ placed before the held-out files $C_{ho}$:

$$G(D) = \frac{-\log_2 p_M(C_{ho}) + \log_2 p_M(C_{ho} \mid D)}{|C_{ho}|} \quad \text{bits per held-out token.}$$

## Hypotheses

| | Prediction | Rejected if |
|---|---|---|
| H1 | 16 distillations from disjoint views beat one agent reading everything in one context (same reading budget, same output length) | difference ≤ 0 |
| H2 | different-lens pairs have more synergy than same-lens pairs | difference below 0.1 × single-distillation gain |
| H3 | some added distillation helps more than the one before (increasing returns) | every increment difference ≤ 0 |
| H4 | 16 distillations beat the same number of tokens of raw corpus text | difference ≤ 0 |
| H5 | the central agent's one-page synthesis keeps ≥ 80% of the gain of all 16 | ratio below 0.8, or no better than one reader |
| H6 | workers assigned by the central agent beat workers assigned at random | difference ≤ 0 at every size tested |

## Code in This Repository

`src/twoeyes/` is a harness from an earlier design: two agents with complementary views of a repository (architecture vs implementation) predicting co-changes of real commits, alone, in dialogue, and against one agent holding both views. It contains the parts the proposal reuses: repository snapshots, sandboxed views, a budgeted agent loop with token accounting and an optional working-memory cap, and a mock backend for offline tests.

```sh
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest                    # offline tests
.venv/bin/twoeyes prepare           # snapshot, views, tasks (no API calls)
.venv/bin/twoeyes run --mock        # offline pipeline check
cd docs/paper && make               # build the proposal (LuaLaTeX)
```

## Compute

Distillations: Claude Haiku 5.5, under $3 (estimate). Measurement: about 16 million tokens scored per reference model (estimate), which needs a GPU; on an 8-core CPU without a GPU a 1.8B model measured 27 tokens per second.
