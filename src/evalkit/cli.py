"""Chapter 10: the command line.

evalkit demo triage            a regression caught and a tiny change let through
evalkit demo policy            citation and retrieval checks
evalkit run ...                run a suite against a model, write the raw outputs
evalkit report ...             score a run and print a Markdown report
evalkit gate ...               like report, with a pass/fail exit code for CI
evalkit hygiene ...            check a dataset file for problems
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from evalkit.cache import CachedModel, ResponseCache
from evalkit.dataset import Dataset, DatasetError
from evalkit.gate import compare, evaluate_gate, score_run
from evalkit.hygiene import contamination, find_duplicates, label_audit, split_leakage
from evalkit.models import Model
from evalkit.report import render_markdown
from evalkit.retrieval import evaluate_retriever
from evalkit.runner import RunResult, run
from evalkit.stats import mean
from evalkit.suite import Suite, load_object


def _subset(dataset: Dataset, result: RunResult) -> Dataset:
    """The cases that a run actually used, so a run on the dev split is scored on the dev split."""
    return Dataset(dataset.name, tuple(dataset.get(r.case_id) for r in result.records))


def _cmd_run(args: argparse.Namespace) -> int:
    suite: Suite = load_object(args.suite)
    model: Model = load_object(args.model)
    if args.cache:
        model = CachedModel(model, ResponseCache(Path(args.cache)))
    dataset = suite.dataset if args.split == "all" else suite.dataset.select(split=args.split)
    result = run(dataset, model, suite.template, workers=args.workers, retries=args.retries)
    result.to_jsonl(Path(args.out))
    failed = sum(1 for r in result.records if r.completion.error)
    print(f"{len(result.records)} cases, {failed} failed calls, written to {args.out}")
    return 0


def _report(args: argparse.Namespace, *, gate: bool) -> int:
    suite: Suite = load_object(args.suite)
    result = RunResult.from_jsonl(Path(args.run))
    dataset = _subset(suite.dataset, result)
    scores = score_run(result, dataset, suite.metrics)
    comparison = None
    if args.baseline:
        base = RunResult.from_jsonl(Path(args.baseline))
        base_scores = score_run(base, _subset(suite.dataset, base), suite.metrics)
        comparison = compare(base_scores, scores)
    verdict = evaluate_gate(scores, suite.rules, comparison) if gate else None
    print(
        render_markdown(
            result,
            dataset,
            scores,
            comparison,
            verdict,
            primary=suite.primary_metric,
            pass_threshold=suite.pass_threshold,
        )
    )
    return 1 if verdict is not None and not verdict.passed else 0


def _cmd_hygiene(args: argparse.Namespace) -> int:
    dataset = Dataset.from_jsonl(Path(args.dataset))
    problems = 0
    print(f"{dataset.name}: {len(dataset)} cases, version {dataset.version}")
    duplicates = find_duplicates(dataset)
    leaks = split_leakage(dataset)
    audit = label_audit(dataset)
    for d in duplicates:
        print(f"duplicate: {d.id_a} and {d.id_b} ({d.similarity:.2f} similar)")
    for d in leaks:
        print(f"split leakage: {d.id_a} and {d.id_b} are in different splits")
    if audit.missing_expected:
        print(f"no expected value: {', '.join(audit.missing_expected)}")
    if audit.untagged:
        print(f"no tags: {', '.join(audit.untagged)}")
    if audit.imbalance_ratio is not None and audit.imbalance_ratio > 3:
        print(f"label imbalance: the most common label is {audit.imbalance_ratio:.1f} times the rarest")
    flagged: dict[str, float] = {}
    if args.corpus:
        corpus = Path(args.corpus).read_text(encoding="utf-8").splitlines()
        flagged = contamination(dataset, corpus)
        for case_id, overlap in flagged.items():
            print(f"contamination: {case_id} overlaps the corpus by {overlap:.0%}")
    problems = len(duplicates) + len(leaks) + len(audit.missing_expected) + len(flagged)
    print(f"{problems} problem(s) found" if problems else "no problems found")
    return 1 if args.strict and problems else 0


def _split_mean(values: dict[str, float], dataset: Dataset, split: str) -> float:
    return mean([values[c.id] for c in dataset if c.split == split])


def _demo_triage() -> int:
    from evalkit.demo import triage

    suite = triage.suite()
    dataset = suite.dataset
    print(f"Dataset {dataset.name}: {len(dataset)} cases, version {dataset.version}")
    results = {
        m.name: run(dataset, m, suite.template) for m in (triage.baseline, triage.candidate, triage.tweaked)
    }
    scored = {name: score_run(r, dataset, suite.metrics) for name, r in results.items()}
    base = scored["keyword-v1"]
    print("\n1. The baseline looks perfect on the dev set and weaker on the held-out set:")
    for split in ("dev", "test"):
        print(f"   {split:<5} exact_match {_split_mean(base.values['exact_match'], dataset, split):.2f}")
    for name, label in (
        ("keyword-v2", "a prompt change that lost two rules"),
        ("keyword-v1.1", "one extra keyword"),
    ):
        print(f"\n2. {name}: {label}")
        comparison = compare(base, scored[name])
        verdict = evaluate_gate(scored[name], suite.rules, comparison)
        row = comparison.get("exact_match")
        assert row is not None
        interval = f"{row.ci_low:+.3f} to {row.ci_high:+.3f}"
        print(
            f"   exact_match {row.baseline_mean:.3f} -> {row.candidate_mean:.3f} "
            f"({row.diff:+.3f}, 95% interval {interval}), {row.verdict}"
        )
        print(
            f"   gate {'PASSED' if verdict.passed else 'FAILED'} (CI would exit {0 if verdict.passed else 1})"
        )
        for r in verdict.results:
            print(f"     {'pass' if r.passed else 'FAIL'} {r.metric}: {r.message}")
    print("\nFull report of the failing candidate:\n")
    print(
        render_markdown(
            results["keyword-v2"],
            dataset,
            scored["keyword-v2"],
            compare(base, scored["keyword-v2"]),
            evaluate_gate(scored["keyword-v2"], suite.rules, compare(base, scored["keyword-v2"])),
            primary="exact_match",
        )
    )
    return 0


def _demo_policy() -> int:
    from evalkit.demo import policy_qa

    suite = policy_qa.suite()
    print(f"Dataset {suite.dataset.name}: {len(suite.dataset)} cases\n")
    print("Retrieval, ranking the policy passages with a keyword retriever (k=3):")
    for name, value in evaluate_retriever(policy_qa.retriever(), suite.dataset, k=3).items():
        print(f"   {name:<9} {value:.3f}")
    print("\nAnswer quality, two systems with the same facts:")
    for model in (policy_qa.grounded, policy_qa.misquoting):
        scores = score_run(run(suite.dataset, model, suite.template), suite.dataset, suite.metrics)
        row = ", ".join(f"{m} {scores.mean(m):.2f}" for m in scores.values)
        print(f"   {model.name:<14} {row}")
    print("\nThe misquoting system gives the right facts, so 'contains' and the judge pass it.")
    print("Only the citation check sees that its quotes are not in the source.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalkit", description="An LLM evaluation harness built from scratch."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run a worked example")
    demo.add_argument("name", choices=("triage", "policy"))

    run_p = sub.add_parser("run", help="run a suite against a model")
    run_p.add_argument(
        "--suite", required=True, help="package.module:name of a Suite or a function returning one"
    )
    run_p.add_argument("--model", required=True, help="package.module:name of a model")
    run_p.add_argument("--out", required=True, help="where to write the raw outputs (JSON Lines)")
    run_p.add_argument("--split", choices=("dev", "test", "all"), default="all")
    run_p.add_argument("--cache", help="a JSON Lines file that stores answers between runs")
    run_p.add_argument("--workers", type=int, default=4)
    run_p.add_argument("--retries", type=int, default=1)

    for name, text in (
        ("report", "score a run and print a report"),
        ("gate", "report, and exit 1 if the gate fails"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("--suite", required=True)
        p.add_argument("--run", required=True, help="the run to score")
        p.add_argument("--baseline", help="an earlier run to compare against")

    hyg = sub.add_parser("hygiene", help="check a dataset file")
    hyg.add_argument("--dataset", required=True)
    hyg.add_argument("--corpus", help="a text file, one reference text per line, to check for contamination")
    hyg.add_argument("--strict", action="store_true", help="exit 1 when a problem is found")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "demo":
            return _demo_triage() if args.name == "triage" else _demo_policy()
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "hygiene":
            return _cmd_hygiene(args)
        return _report(args, gate=args.command == "gate")
    except (DatasetError, ValueError, FileNotFoundError, KeyError, ImportError, AttributeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
