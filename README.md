# llm-evals-from-scratch

Build an LLM evaluation harness from scratch, one chapter at a time, with the Python standard library only.

When you change a prompt, a model or a retrieval step, how do you know the system got better and not just different? This repository answers that by building the pieces that real evaluation tools are made of: a versioned dataset, a runner with a cache, rule-based metrics, retrieval metrics, a model as the judge with its own checks, statistics that separate a real change from noise, a regression gate for CI, reports, and test-set hygiene.

Every chapter is a small module, a short document and tests. The code has no dependencies, so you can read all of it.

> **Status.** A learning project and an experimental example, not a product, and not deployed anywhere. Every model in it is a plain function, so everything runs offline with no keys and no cost. The code has not been run against a real model or a real provider. The judge in the demos grades by string matching: it shows the mechanics of judging, not how a real model behaves as a judge. CI runs lint, type checks and the tests on GitHub's runners.

## The ten chapters

| # | The question | Document | Code |
|---|---|---|---|
| 1 | What is a test case, and how do you keep a test set honest? | [Dataset](chapters/01-dataset.md) | `dataset.py` |
| 2 | How do you run a model over a dataset, repeatably and cheaply? | [Models and runner](chapters/02-runner.md) | `models.py`, `cache.py`, `runner.py` |
| 3 | Which answers can a rule check? | [Metrics](chapters/03-metrics.md) | `metrics.py` |
| 4 | Was the right passage found? | [Retrieval metrics](chapters/04-retrieval.md) | `retrieval.py` |
| 5 | How far can you trust a model as the judge? | [Judge](chapters/05-judge.md) | `judge.py` |
| 6 | Is a 3-point change real, or noise? | [Statistics](chapters/06-statistics.md) | `stats.py` |
| 7 | How does a pull request fail on a regression, and not on a wobble? | [Gate](chapters/07-gate.md) | `gate.py` |
| 8 | Where are the failures, and what does a correct answer cost? | [Reports](chapters/08-reports.md) | `report.py` |
| 9 | Is the test set itself any good? | [Hygiene](chapters/09-hygiene.md) | `hygiene.py` |
| 10 | How do you put it in CI? | [Command line](chapters/10-cli.md) | `cli.py`, `suite.py`, `demo/` |

All code is in `src/evalkit/`. Every Python block in the chapters is run by the tests, so the documents cannot drift from the code.

## Run it

Python 3.12 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

python -m evalkit demo triage
python -m evalkit demo policy
pytest
```

`demo triage` runs three versions of a toy support-ticket classifier. The baseline scores 1.00 on the dev set and 0.25 on the held-out set. A "prompt change" that loses two rules fails the gate on the floor and on the regression, with the numbers. A one-keyword improvement is reported as "no clear change", and the gate lets it through. `demo policy` shows a system that gives the right facts with altered quotes: the keyword and judge metrics pass it, and only the citation check fails it.

Use it on your own prompt: put a model and a `Suite` in a module and run

```bash
python -m evalkit run  --suite mypkg.mysuite:suite --model mypkg.mymodel:model --out runs/new.jsonl
python -m evalkit gate --suite mypkg.mysuite:suite --run runs/new.jsonl --baseline runs/base.jsonl
```

`gate` exits with 1 when a rule fails, so a CI job can stop the merge.

## Design choices

- **Standard library only.** No numpy, no framework. Resampling instead of formulas, so the statistics are readable code.
- **Raw outputs are kept, scoring is separate.** Change a metric and re-score without calling the model again.
- **A failed call is not a score.** A provider outage is listed as an error, not mixed into the quality number.
- **The dataset has a version, and runs on different versions are never compared.**
- **The gate is noise-aware by default.** A drop fails only when it is larger than you allow and larger than the noise.

## Limits

- The models and the judge are fakes. A real provider goes behind the `Model` interface in a few lines; the harness was not tried with one.
- Token counts are word counts, and the example price in the demo is not a real provider's price.
- The timeout is checked after a call returns. A Python thread cannot be stopped from outside.
- Bootstrap intervals assume the cases are independent and are a fair sample of what you care about. Fifty cases cannot show a 1-point change; `required_sample_size` tells you how many you need.
- Retrieval metrics need cases that list their relevant documents.

## License

Copyright 2026 Ahmed Badawy. Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0-only). You may use, change and share it under those terms, and if you run a changed version as a network service you must offer its source to the users of that service. See [LICENSE](LICENSE).
