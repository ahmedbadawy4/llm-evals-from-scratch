import json
from pathlib import Path

import pytest

from evalkit.cli import main

SUITE = "evalkit.demo.triage:suite"


def run_model(tmp_path: Path, model: str, name: str, *extra: str) -> Path:
    out = tmp_path / f"{name}.jsonl"
    code = main(
        ["run", "--suite", SUITE, "--model", f"evalkit.demo.triage:{model}", "--out", str(out), *extra]
    )
    assert code == 0 and out.exists()
    return out


def test_run_writes_one_record_per_case(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = run_model(tmp_path, "baseline", "base")
    assert "24 cases, 0 failed calls" in capsys.readouterr().out
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 25 and "header" in json.loads(lines[0])


def test_run_can_use_one_split_and_a_cache(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cache = tmp_path / "cache.jsonl"
    run_model(tmp_path, "baseline", "t", "--split", "test", "--cache", str(cache))
    assert "4 cases" in capsys.readouterr().out
    assert cache.exists() and len(cache.read_text(encoding="utf-8").splitlines()) == 4


def test_report_scores_a_run_on_the_split_it_used(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = run_model(tmp_path, "baseline", "dev", "--split", "dev")
    capsys.readouterr()
    assert main(["report", "--suite", SUITE, "--run", str(out)]) == 0
    text = capsys.readouterr().out
    assert "# Evaluation report" in text and "20 cases" in text and "Gate" not in text


def test_gate_fails_the_regression_and_passes_the_tiny_change(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = run_model(tmp_path, "baseline", "base")
    bad = run_model(tmp_path, "candidate", "bad")
    ok = run_model(tmp_path, "tweaked", "ok")
    capsys.readouterr()
    assert main(["gate", "--suite", SUITE, "--run", str(bad), "--baseline", str(base)]) == 1
    assert "## Gate: FAILED" in capsys.readouterr().out
    assert main(["gate", "--suite", SUITE, "--run", str(ok), "--baseline", str(base)]) == 0
    assert "## Gate: PASSED" in capsys.readouterr().out


def test_gate_without_a_baseline_checks_the_floors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = run_model(tmp_path, "candidate", "bad")
    capsys.readouterr()
    assert main(["gate", "--suite", SUITE, "--run", str(bad)]) == 1
    assert "below the floor" in capsys.readouterr().out


def test_comparing_runs_on_different_splits_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dev = run_model(tmp_path, "baseline", "dev", "--split", "dev")
    test = run_model(tmp_path, "baseline", "test", "--split", "test")
    capsys.readouterr()
    assert main(["gate", "--suite", SUITE, "--run", str(test), "--baseline", str(dev)]) == 1
    assert "different dataset versions" in capsys.readouterr().out


def test_bad_arguments_exit_with_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", "--suite", "nope", "--model", "x:y", "--out", "o"]) == 2
    assert main(["run", "--suite", "no_such_module:s", "--model", "x:y", "--out", "o"]) == 2
    assert main(["report", "--suite", SUITE, "--run", "/does/not/exist.jsonl"]) == 2
    assert "error:" in capsys.readouterr().err


def test_hygiene_on_a_clean_and_a_dirty_dataset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    demo = Path(__file__).parents[1] / "src" / "evalkit" / "demo" / "triage.jsonl"
    assert main(["hygiene", "--dataset", str(demo), "--strict"]) == 0
    assert "no problems found" in capsys.readouterr().out
    dirty = tmp_path / "dirty.jsonl"
    dirty.write_text(
        '{"id": "a", "input": "Please reset my password now"}\n'
        '{"id": "b", "input": "please reset my password now", "split": "test"}\n',
        encoding="utf-8",
    )
    assert main(["hygiene", "--dataset", str(dirty)]) == 0
    assert main(["hygiene", "--dataset", str(dirty), "--strict"]) == 1
    out = capsys.readouterr().out
    assert "duplicate: a and b" in out and "split leakage" in out and "no expected value" in out


def test_hygiene_corpus_check(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = tmp_path / "d.jsonl"
    data.write_text(
        '{"id": "a", "input": "what is the capital of france and why is it famous", "expected": "x"}\n',
        "utf-8",
    )
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("what is the capital of france and why is it famous\n", "utf-8")
    assert main(["hygiene", "--dataset", str(data), "--corpus", str(corpus), "--strict"]) == 1
    assert "contamination: a overlaps" in capsys.readouterr().out


def test_demos_run(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["demo", "triage"]) == 0
    out = capsys.readouterr().out
    assert "gate FAILED (CI would exit 1)" in out and "gate PASSED (CI would exit 0)" in out
    assert main(["demo", "policy"]) == 0
    out = capsys.readouterr().out
    assert "misquoting-qa  contains 1.00, citation_quotes 0.00, judge_correct 1.00" in out
