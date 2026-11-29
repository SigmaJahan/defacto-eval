import pytest

from defacto.judge import classification_report, confusion_matrix


def test_confusion_matrix():
    gold = ["a", "a", "b", "b"]
    judge = ["a", "a", "b", "a"]
    cm, labels = confusion_matrix(gold, judge)
    assert labels == ["a", "b"]
    assert cm.tolist() == [[2, 0], [1, 1]]


def test_confusion_matrix_excludes_abstentions():
    gold = ["a", "a", "b", "b"]
    judge = ["a", None, "b", "a"]
    cm, _ = confusion_matrix(gold, judge)
    assert cm.tolist() == [[1, 0], [1, 1]]


def test_classification_report_values():
    gold = ["a", "a", "b", "b"]
    judge = ["a", "a", "b", "a"]
    rep = classification_report(gold, judge)
    assert rep["accuracy"] == pytest.approx(0.75)
    assert rep["labels"]["a"]["precision"] == pytest.approx(2 / 3)
    assert rep["labels"]["a"]["recall"] == pytest.approx(1.0)
    assert rep["labels"]["b"]["precision"] == pytest.approx(1.0)
    assert rep["labels"]["b"]["recall"] == pytest.approx(0.5)
    assert rep["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 2)


def test_classification_report_empty():
    rep = classification_report([], [])
    assert rep["n"] == 0
