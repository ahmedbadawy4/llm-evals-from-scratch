"""Chapter 2, part 3: running a dataset through a model.

The runner renders a prompt for each case, calls the model in parallel, retries failures,
measures latency, and returns every call as a record. Nothing is scored here. Keeping the
raw outputs lets you change a metric later and re-score without calling the model again.
"""

from __future__ import annotations

import dataclasses
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from evalkit.dataset import Case, Dataset
from evalkit.models import Completion, Model


def render_prompt(template: str, case: Case) -> str:
    """Fill {input} and {context} in the template.

    Plain replacement is used instead of str.format so that a template can contain JSON braces.
    """
    context = "\n".join(f"[{i}] {passage}" for i, passage in enumerate(case.context, start=1))
    return template.replace("{input}", case.input).replace("{context}", context)


@dataclass(frozen=True)
class Record:
    case_id: str
    prompt: str
    completion: Completion
    attempts: int


@dataclass(frozen=True)
class RunResult:
    model: str
    dataset: str
    dataset_version: str
    records: tuple[Record, ...]

    def output_for(self, case_id: str) -> Completion:
        for record in self.records:
            if record.case_id == case_id:
                return record.completion
        raise KeyError(case_id)

    def to_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        header = {"model": self.model, "dataset": self.dataset, "version": self.dataset_version}
        with path.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps({"header": header}) + "\n")
            for r in self.records:
                row = {
                    "case_id": r.case_id,
                    "prompt": r.prompt,
                    "attempts": r.attempts,
                    "completion": dataclasses.asdict(r.completion),
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    @classmethod
    def from_jsonl(cls, path: Path) -> RunResult:
        with path.open(encoding="utf-8") as handle:
            lines = [json.loads(line) for line in handle if line.strip()]
        header = lines[0]["header"]
        records = tuple(
            Record(row["case_id"], row["prompt"], Completion(**row["completion"]), row["attempts"])
            for row in lines[1:]
        )
        return cls(header["model"], header["dataset"], header["version"], records)


def _call(
    model: Model, prompt: str, retries: int, backoff_s: float, timeout_s: float | None
) -> tuple[Completion, int]:
    """Call the model, retrying exceptions, error results and calls that were too slow.

    A Python thread cannot be stopped from outside, so the timeout is checked after the call
    returns. A real provider SDK takes a timeout argument and should be given one as well.
    """
    last_error = "no attempt was made"
    for attempt in range(1, retries + 2):
        started = time.perf_counter()
        try:
            completion = model.complete(prompt)
        except Exception as error:
            last_error = f"{type(error).__name__}: {error}"
        else:
            measured = time.perf_counter() - started
            if not completion.cached and completion.latency_s == 0.0:
                completion = dataclasses.replace(completion, latency_s=measured)
            if timeout_s is not None and completion.latency_s > timeout_s:
                last_error = f"timeout: {completion.latency_s:.2f}s is over {timeout_s}s"
            elif completion.error is not None:
                last_error = completion.error
            else:
                return completion, attempt
        if attempt <= retries and backoff_s > 0:
            time.sleep(backoff_s * 2 ** (attempt - 1))
    return Completion(text="", error=last_error), retries + 1


def run(
    dataset: Dataset,
    model: Model,
    template: str = "{input}",
    *,
    workers: int = 4,
    retries: int = 1,
    backoff_s: float = 0.0,
    timeout_s: float | None = None,
) -> RunResult:
    """Run every case. The records come back in dataset order, whatever the thread timing."""
    prompts = [(case.id, render_prompt(template, case)) for case in dataset]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(_call, model, prompt, retries, backoff_s, timeout_s) for _, prompt in prompts]
        outcomes = [future.result() for future in futures]
    records = tuple(
        Record(case_id, prompt, completion, attempts)
        for (case_id, prompt), (completion, attempts) in zip(prompts, outcomes, strict=True)
    )
    return RunResult(model.name, dataset.name, dataset.version, records)
