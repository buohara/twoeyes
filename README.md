# twoeyes

Proposal for an experiment: do distillations of a corpus written from different perspectives, aggregated in one context, expose structure that no single distillation, and no equal amount of raw corpus text, exposes?

The proposal is [docs/paper/twoeyes.pdf](docs/paper/twoeyes.pdf) (source: [twoeyes.tex](docs/paper/twoeyes.tex)). It defines the measure (reduction in a fixed reference model's code length on held-out files), four hypotheses, the method, and the results that would reject each hypothesis. It has not been run.

## Measure

For distillations $D$ placed before held-out files $C_{ho}$, with a frozen reference model $M$:

$$G(D) = \frac{-\log_2 p_M(C_{ho}) + \log_2 p_M(C_{ho} \mid D)}{|C_{ho}|} \quad \text{bits per held-out token.}$$

## Hypotheses

| | Prediction | Rejected if |
|---|---|---|
| H1 | different-lens pairs have more synergy than same-lens pairs | difference below 0.1 × single-distillation gain |
| H2 | some added distillation helps more than the one before (increasing returns) | every increment difference ≤ 0 |
| H3 | 16 distillations beat 16 × as many tokens of raw corpus text | difference ≤ 0 |
| H4 | a one-page synthesis keeps ≥ 80% of the gain of all 16 | ratio below 0.8 or no better than one reader |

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

Distillations: Claude Haiku 5.5, under $2 (estimate). Measurement: about 15 million tokens scored per reference model (estimate), which needs a GPU; on an 8-core CPU without a GPU a 1.8B model measured 27 tokens per second.
