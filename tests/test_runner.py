import dataclasses
from pathlib import Path

import pytest

from evalkit.cache import CachedModel, ResponseCache, cache_key
from evalkit.dataset import Case, Dataset
from evalkit.models import Completion, FlakyModel, FunctionModel, PriceList, count_tokens
from evalkit.runner import RunResult, render_prompt, run


def dataset(n: int = 10) -> Dataset:
    return Dataset("d", tuple(Case(f"c{i}", f"q{i}", context=("alpha", "beta")) for i in range(n)))


class Counting:
    name = "counting"

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, prompt: str) -> Completion:
        self.calls += 1
        return Completion(text=prompt.upper(), input_tokens=1, output_tokens=1, cost_usd=0.5)


class Slow:
    name = "slow"

    def complete(self, prompt: str) -> Completion:
        return Completion(text="late", latency_s=2.0)


class Failing:
    name = "failing"

    def complete(self, prompt: str) -> Completion:
        return Completion(text="", error="rate limited")


def test_render_prompt_numbers_the_context_and_keeps_json_braces() -> None:
    case = Case("a", "why?", context=("one", "two"))
    out = render_prompt('Reply as {"answer": ...}\nQ: {input}\n{context}', case)
    assert out == 'Reply as {"answer": ...}\nQ: why?\n[1] one\n[2] two'


def test_records_come_back_in_dataset_order() -> None:
    result = run(dataset(), FunctionModel("m", lambda p: p), "{input}", workers=8)
    assert [r.case_id for r in result.records] == [f"c{i}" for i in range(10)]
    assert [r.completion.text for r in result.records] == [f"q{i}" for i in range(10)]
    assert result.dataset_version == dataset().version
    assert all(r.completion.latency_s >= 0 for r in result.records)


def test_a_flaky_provider_is_retried() -> None:
    model = FlakyModel(FunctionModel("m", lambda p: "ok"), failures=1)
    result = run(dataset(3), model, retries=1)
    assert all(r.completion.ok and r.attempts == 2 for r in result.records)


def test_without_retries_the_failure_is_recorded_not_raised() -> None:
    model = FlakyModel(FunctionModel("m", lambda p: "ok"), failures=1)
    result = run(dataset(3), model, retries=0)
    assert all(r.completion.error and "ConnectionError" in r.completion.error for r in result.records)
    assert all(r.attempts == 1 for r in result.records)


def test_an_error_result_counts_as_a_failure() -> None:
    result = run(dataset(2), Failing(), retries=2)
    assert all(r.completion.error == "rate limited" and r.attempts == 3 for r in result.records)


def test_a_slow_call_is_a_timeout() -> None:
    result = run(dataset(2), Slow(), retries=0, timeout_s=1.0)
    assert all(r.completion.error and r.completion.error.startswith("timeout") for r in result.records)
    ok = run(dataset(2), Slow(), retries=0, timeout_s=5.0)
    assert all(r.completion.ok for r in ok.records)


def test_cache_serves_repeats_and_reports_them() -> None:
    inner = Counting()
    model = CachedModel(inner, ResponseCache())
    first = run(dataset(4), model)
    second = run(dataset(4), model)
    assert inner.calls == 4
    assert not any(r.completion.cached for r in first.records)
    assert all(r.completion.cached and r.completion.cost_usd == 0.0 for r in second.records)
    assert [r.completion.text for r in first.records] == [r.completion.text for r in second.records]


def test_cache_survives_a_restart_and_never_stores_failures(tmp_path: Path) -> None:
    path = tmp_path / "cache" / "c.jsonl"
    inner = Counting()
    CachedModel(inner, ResponseCache(path)).complete("hello")
    again = Counting()
    hit = CachedModel(again, ResponseCache(path)).complete("hello")
    assert hit.cached and again.calls == 0
    cache = ResponseCache()
    CachedModel(Failing(), cache).complete("x")
    assert len(cache) == 0


def test_cache_key_depends_on_model_and_prompt() -> None:
    assert cache_key("a", "p") != cache_key("b", "p")
    assert cache_key("a", "p") != cache_key("a", "q")
    assert cache_key("a", "p") == cache_key("a", "p")


def test_price_list_and_token_count() -> None:
    assert PriceList(1.0, 2.0).cost(1_000_000, 500_000) == pytest.approx(2.0)
    model = FunctionModel("m", lambda p: "one two", PriceList(10.0, 20.0))
    done = model.complete("a b c")
    assert (done.input_tokens, done.output_tokens) == (3, 2)
    assert done.cost_usd == pytest.approx((3 * 10 + 2 * 20) / 1_000_000)
    assert count_tokens("") == 0


def test_run_result_roundtrip(tmp_path: Path) -> None:
    result = run(dataset(3), FunctionModel("m", lambda p: p))
    path = tmp_path / "out" / "run.jsonl"
    result.to_jsonl(path)
    loaded = RunResult.from_jsonl(path)
    assert loaded.model == "m"
    assert [dataclasses.asdict(r) for r in loaded.records] == [dataclasses.asdict(r) for r in result.records]
    assert loaded.output_for("c1").text == "q1"
    with pytest.raises(KeyError):
        loaded.output_for("nope")
