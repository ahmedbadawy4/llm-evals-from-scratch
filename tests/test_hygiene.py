from evalkit.dataset import Case, Dataset
from evalkit.hygiene import (
    contamination,
    diff_datasets,
    find_duplicates,
    jaccard,
    label_audit,
    split_leakage,
)


def test_exact_and_near_duplicates_are_found() -> None:
    d = Dataset(
        "d",
        (
            Case("a", "How many vacation days do new employees get?"),
            Case("b", "how many vacation days do new employees get"),
            Case("c", "How many vacation days do new employees really get?"),
            Case("d", "What is the notice period?"),
        ),
    )
    pairs = {(p.id_a, p.id_b): p.similarity for p in find_duplicates(d, threshold=0.6)}
    assert pairs[("a", "b")] == 1.0
    assert ("a", "c") in pairs and ("c", "d") not in pairs and ("a", "d") not in pairs


def test_split_leakage_needs_different_splits() -> None:
    text = "What is the refund policy for annual plans?"
    leaking = Dataset("d", (Case("a", text, split="dev"), Case("b", text, split="test")))
    same = Dataset("d", (Case("a", text, split="dev"), Case("b", text, split="dev")))
    assert [(p.id_a, p.id_b) for p in split_leakage(leaking)] == [("a", "b")]
    assert split_leakage(same) == []


def test_contamination_finds_questions_that_are_in_the_reference_text() -> None:
    corpus = ["few-shot example: what is the capital of france and why is it famous for tourists"]
    d = Dataset(
        "d",
        (
            Case("seen", "What is the capital of France and why is it famous for tourists?"),
            Case("fresh", "Explain how a binary heap keeps its smallest element on top."),
        ),
    )
    flagged = contamination(d, corpus, n=4)
    assert list(flagged) == ["seen"] and flagged["seen"] == 1.0


def test_label_audit() -> None:
    d = Dataset(
        "d",
        (
            Case("a", "q1", "yes", tags=("x",)),
            Case("b", "q2", "yes", tags=("x",)),
            Case("c", "q3", "yes"),
            Case("d", "q4", "yes"),
            Case("e", "q5", "no"),
            Case("f", "q6"),
        ),
    )
    audit = label_audit(d)
    assert audit.missing_expected == ["f"] and audit.untagged == ["c", "d", "e", "f"]
    assert audit.label_counts == {"no": 1, "yes": 4} and audit.imbalance_ratio == 4.0
    assert audit.distinct_labels == 2 and audit.tag_counts == {"x": 2}
    assert label_audit(Dataset("d", (Case("a", "q", "yes"),))).imbalance_ratio is None


def test_diff_datasets() -> None:
    old = Dataset("d", (Case("a", "q1", "x"), Case("b", "q2", "y"), Case("c", "q3", "z")))
    new = Dataset("d", (Case("a", "q1", "x"), Case("b", "q2", "CHANGED"), Case("d", "q4", "w")))
    diff = diff_datasets(old, new)
    assert (diff.added, diff.removed, diff.changed) == (["d"], ["c"], ["b"])
    assert not diff.same and diff_datasets(old, old).same


def test_jaccard_edge_cases() -> None:
    assert jaccard(set(), set()) == 1.0
    assert jaccard({("a",)}, {("b",)}) == 0.0
