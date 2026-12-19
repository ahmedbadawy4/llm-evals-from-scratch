# Chapter 10: The command line, and putting it together

**Code:** [`cli.py`](../src/evalkit/cli.py), [`suite.py`](../src/evalkit/suite.py), [`demo/`](../src/evalkit/demo)

## The problem

A library that only works in a notebook cannot guard a pull request. The last step is a command that a CI job can run and that fails when quality drops.

## What we build

- A `Suite`: a dataset, a prompt template, the metrics and the gate rules, in one object that you point the command at as `package.module:name`.
- `evalkit run`: run a suite against a model and write the raw outputs. `--split dev|test|all`, `--cache` and `--workers` are options.
- `evalkit report`: score a run and print the Markdown report, with `--baseline` to compare.
- `evalkit gate`: the same, with exit code 1 when a rule fails.
- `evalkit hygiene`: the checks of chapter 9.
- Two demos: `evalkit demo triage` shows a keyword classifier whose "prompt change" quietly loses two rules. The gate fails it on the floor and on the regression, and lets a one-keyword improvement through as noise. `evalkit demo policy` shows a system that gives the right facts with altered quotes, which only the citation check catches.

## Try it

```bash
python -m evalkit demo triage
python -m evalkit demo policy

python -m evalkit run  --suite evalkit.demo.triage:suite --model evalkit.demo.triage:baseline  --out runs/base.jsonl
python -m evalkit run  --suite evalkit.demo.triage:suite --model evalkit.demo.triage:candidate --out runs/new.jsonl
python -m evalkit gate --suite evalkit.demo.triage:suite --run runs/new.jsonl --baseline runs/base.jsonl; echo "exit $?"
```

In your own project, put a model object and a suite in a module and add the `run` and `gate` lines to a CI job. Commit the baseline run file, so that the pull request is compared against it.

## Exercises

1. Write a suite for your own prompt and run the gate on it.
2. Put the baseline run in the repository and call `gate` from a GitHub Actions job.
3. Add a `--metric` option to `report` that prints the slices of any metric, not only the primary one.
