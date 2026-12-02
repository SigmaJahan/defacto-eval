import pytest

from defacto.leakage import (
    MinHash,
    identity_probe,
    near_duplicates,
    near_duplicates_minhash,
    ngram_containment,
)


def test_containment_identical():
    train = ["the quick brown fox jumps over the lazy dog"]
    test = ["the quick brown fox jumps over the lazy dog"]
    res = ngram_containment(train, test, n=2)
    assert res["per_test"][0]["max_containment"] == pytest.approx(1.0)
    assert res["per_test"][0]["max_jaccard"] == pytest.approx(1.0)


def test_containment_subset():
    train = ["a b c d e f"]
    test = ["a b c"]
    res = ngram_containment(train, test, n=2)
    assert res["per_test"][0]["max_containment"] == pytest.approx(1.0)


def test_containment_disjoint():
    train = ["a b c d"]
    test = ["x y z w"]
    res = ngram_containment(train, test, n=2)
    assert res["per_test"][0]["max_containment"] == pytest.approx(0.0)


def test_near_duplicates():
    pairs = near_duplicates(["a b c d", "a b c d", "x y"], n=2, threshold=0.8)
    assert len(pairs) == 1
    assert {pairs[0]["i"], pairs[0]["j"]} == {0, 1}
    assert pairs[0]["jaccard"] == pytest.approx(1.0)


def test_minhash_jaccard():
    mh = MinHash(num_perm=256, seed=0)
    s1 = mh.signature(["a b", "b c", "c d"])
    s2 = mh.signature(["a b", "b c", "c d"])
    assert mh.jaccard(s1, s2) == pytest.approx(1.0)
    s3 = mh.signature(["x y", "y z", "z w"])
    assert mh.jaccard(s1, s3) < 0.3


def test_minhash_near_duplicates():
    texts = ["a b c d e f g h i j", "a b c d e f g h i j", "x y z w v"]
    pairs = near_duplicates_minhash(texts, n=2, threshold=0.8)
    assert len(pairs) == 1
    assert {pairs[0]["i"], pairs[0]["j"]} == {0, 1}
    assert pairs[0]["jaccard"] == pytest.approx(1.0)


def test_identity_probe_signal():
    texts = ["alpha beta gamma delta"] * 20 + ["epsilon zeta eta theta"] * 20
    groups = [0] * 20 + [1] * 20
    res = identity_probe(texts=texts, groups=groups, n_bootstrap=100, n_permutations=100, seed=0)
    assert res["chance"] == pytest.approx(0.5)
    assert res["balanced_accuracy"] > 0.9
    assert res["verdict"] in ("group_identity_signal", "strong_group_identity_signal")


def test_identity_probe_no_signal():
    texts = ["same exact text"] * 20
    groups = [0] * 10 + [1] * 10
    res = identity_probe(texts=texts, groups=groups, n_bootstrap=50, n_permutations=50, seed=0)
    assert res["balanced_accuracy"] == pytest.approx(0.5)
    assert res["verdict"] == "no_group_identity_signal"


def test_identity_probe_held_out():
    texts = ["alpha beta gamma delta"] * 20 + ["epsilon zeta eta theta"] * 20
    groups = ["a"] * 20 + ["b"] * 20
    clusters = list(range(40))
    res = identity_probe(
        texts=texts,
        groups=groups,
        clusters=clusters,
        n_bootstrap=50,
        n_permutations=50,
        seed=0,
        held_out=0.25,
    )
    assert res["probe"] == "ridge"
    assert res["balanced_accuracy"] > 0.9
    assert res["n_train"] + res["n_test"] == 40
    assert res["p_value"] < 0.05
