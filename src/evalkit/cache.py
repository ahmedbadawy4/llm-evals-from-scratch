"""Chapter 2, part 2: a response cache.

A model call costs money and returns slightly different text each time. The cache stores the
first answer for each (model, prompt) pair. A rerun of the same evaluation is then free, fast
and identical, which is what a CI check needs. Delete the cache to measure the model again.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import threading
from pathlib import Path

from evalkit.models import Completion, Model


def cache_key(model_name: str, prompt: str) -> str:
    return hashlib.sha256(f"{model_name}\x00{prompt}".encode()).hexdigest()


class ResponseCache:
    """In memory, and optionally backed by an append-only JSON Lines file."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._items: dict[str, Completion] = {}
        self._lock = threading.Lock()
        if path is not None and path.exists():
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        self._items[row["key"]] = Completion(**row["completion"])

    def __len__(self) -> int:
        return len(self._items)

    def get(self, key: str) -> Completion | None:
        with self._lock:
            return self._items.get(key)

    def put(self, key: str, completion: Completion) -> None:
        with self._lock:
            self._items[key] = completion
            if self._path is not None:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                row = {"key": key, "completion": dataclasses.asdict(completion)}
                with self._path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")


class CachedModel:
    """Serves repeated prompts from the cache. Failed calls are never stored."""

    def __init__(self, inner: Model, cache: ResponseCache) -> None:
        self.name = inner.name
        self._inner = inner
        self._cache = cache

    def complete(self, prompt: str) -> Completion:
        key = cache_key(self.name, prompt)
        hit = self._cache.get(key)
        if hit is not None:
            return dataclasses.replace(hit, cached=True, latency_s=0.0, cost_usd=0.0)
        completion = self._inner.complete(prompt)
        if completion.ok:
            self._cache.put(key, completion)
        return completion
