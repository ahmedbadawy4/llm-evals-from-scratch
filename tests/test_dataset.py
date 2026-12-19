import json
from pathlib import Path

import pytest

from evalkit.dataset import Case, Dataset, DatasetError, assign_split, with_splits


def make(n: int = 4) -> Dataset:
    return Dataset("d", tuple(Case(f"c{i}", f"question {i}", f"answer {i}", tags=("t",)) for i in range(n)))


def test_roundtrip_keeps_every_field(tmp_path: Path) -> None:
    case = Case("a", "q", "e", ("passage",), ("x", "y"), "test", {"relevant": ["p1"]})
    path = tmp_path / "d.jsonl"
    Dataset("d", (case,)).to_jsonl(path)
    loaded = Dataset.from_jsonl(path)
    assert loaded.cases == (case,)
    assert loaded.name == "d"


def test_version_changes_when_a_case_changes_and_ignores_order() -> None:
    base = make()
    edited = Dataset("d", (*base.cases[:-1], Case("c3", "question 3", "a different answer", tags=("t",))))
    shuffled = Dataset("d", tuple(reversed(base.cases)))
    assert base.version != edited.version
    assert base.version == shuffled.version
    assert len(base.version) == 12


def test_duplicate_ids_are_rejected() -> None:
    with pytest.raises(DatasetError, match="duplicate case ids"):
        Dataset("d", (Case("a", "q"), Case("a", "q2")))


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"input": "q"}, "'id'"),
        ({"id": "a"}, "'input'"),
        ({"id": "a", "input": "q", "split": "val"}, "'split'"),
        ({"id": "a", "input": "q", "tags": "x"}, "'tags'"),
        ({"id": "a", "input": "q", "expectd": "typo"}, "unknown field"),
        ({"id": "a", "input": "q", "expected": 5}, "'expected'"),
    ],
)
def test_bad_cases_say_what_is_wrong(data: dict[str, object], message: str) -> None:
    with pytest.raises(DatasetError, match=message):
        Case.from_dict(data)


def test_file_errors_name_the_line(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"id": "a", "input": "q"}\n{not json}\n', encoding="utf-8")
    with pytest.raises(DatasetError, match="line 2"):
        Dataset.from_jsonl(path)


def test_empty_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="no cases"):
        Dataset.from_jsonl(path)


def test_select_by_split_and_tag() -> None:
    d = Dataset(
        "d",
        (
            Case("a", "q", split="dev", tags=("x",)),
            Case("b", "q2", split="test", tags=("x", "y")),
            Case("c", "q3"),
        ),
    )
    assert [c.id for c in d.select(split="test")] == ["b"]
    assert [c.id for c in d.select(tag="x")] == ["a", "b"]
    assert d.tag_counts() == {"x": 2, "y": 1}
    assert d.get("c").input == "q3"
    with pytest.raises(KeyError):
        d.get("missing")


def test_split_assignment_is_stable_when_cases_are_added() -> None:
    first = {f"id-{i}": assign_split(f"id-{i}") for i in range(200)}
    again = {f"id-{i}": assign_split(f"id-{i}") for i in range(400)}
    assert all(again[i] == split for i, split in first.items())


def test_split_fraction_is_close_to_the_request() -> None:
    splits = [assign_split(f"id-{i}", 0.3) for i in range(2000)]
    share = splits.count("test") / len(splits)
    assert 0.27 < share < 0.33
    assert assign_split("x", 0.0) == "dev"
    assert assign_split("x", 1.0) == "test"
    with pytest.raises(ValueError, match="between 0 and 1"):
        assign_split("x", 1.5)


def test_salt_changes_the_assignment() -> None:
    a = [assign_split(f"id-{i}", 0.5, "one") for i in range(100)]
    b = [assign_split(f"id-{i}", 0.5, "two") for i in range(100)]
    assert a != b


def test_with_splits_assigns_every_case() -> None:
    d = with_splits(make(100), 0.5)
    assert {c.split for c in d} == {"dev", "test"}
    assert d.version != make(100).version


def test_case_dict_is_json_serializable() -> None:
    assert json.dumps(Case("a", "q").to_dict())
