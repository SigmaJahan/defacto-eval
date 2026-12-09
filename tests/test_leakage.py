import numpy as np
import pytest

from defacto.leakage import (
    MinHash,
    identity_probe,
    near_duplicates,
    near_duplicates_minhash,
    ngram_containment,
)
from defacto.leakage.text import COPY_LEVEL
from defacto.report import contamination_findings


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


def test_item_copied_past_boilerplate_cutoff_is_still_found():
    # A long test item copied into more train items than max_train_freq has
    # every n-gram marked boilerplate. Whole-item exact match must still find it.
    rng = np.random.default_rng(0)
    vocab = [f"w{i}" for i in range(5000)]
    train = [" ".join(rng.choice(vocab, size=30)) for _ in range(500)]
    copied = " ".join(rng.choice(vocab, size=30))
    train += [copied] * 20
    clean = " ".join(rng.choice(vocab, size=30))
    res = ngram_containment(train, [copied, clean], n=13, max_train_freq=10)
    assert res["per_test"][0]["coverage"] == 1.0
    assert res["per_test"][0]["match"] == "exact"
    assert res["per_test"][1]["coverage"] in (0.0,) or res["per_test"][1]["max_containment"] == 0.0


def _swap(text, frac, rng):
    words = text.split()
    for i in rng.choice(len(words), max(1, round(frac * len(words))), replace=False):
        words[i] = words[i] + "x"
    return " ".join(words)


def test_copies_with_several_replaced_words_are_found():
    # GSM8K study: with 4 of 45 words replaced, few 13-grams survive and
    # n-gram coverage fell to a median near 0.47. Aligned coverage finds them.
    rng = np.random.default_rng(0)
    vocab = [f"w{i}" for i in range(3000)]
    train = [" ".join(rng.choice(vocab, size=45)) for _ in range(400)]
    copies = [_swap(train[i], 0.10, rng) for i in range(40)]
    clean = [" ".join(rng.choice(vocab, size=45)) for _ in range(40)]
    res = ngram_containment(train, copies + clean, n=13)
    score = np.array([r["match_score"] for r in res["per_test"]])
    assert np.mean(score[:40] >= 0.8) >= 0.9
    assert np.all(score[40:] < 0.5)
    assert res["summary"]["n_match_ge_0_8"] >= 36
    assert contamination_findings(res)[0]["severity"] == "high"
    off = ngram_containment(train, copies, n=13, align=False)
    assert off["summary"]["n_match_ge_0_8"] < 20


def test_copy_level_finds_copies_with_a_quarter_of_words_replaced():
    # With 25% of words replaced no copy reaches a match score of 0.8. The
    # copy level of 0.6 finds most of them and no clean item.
    rng = np.random.default_rng(3)
    vocab = [f"w{i}" for i in range(3000)]
    train = [" ".join(rng.choice(vocab, size=45)) for _ in range(400)]
    copies = [_swap(train[i], 0.25, rng) for i in range(40)]
    clean = [" ".join(rng.choice(vocab, size=45)) for _ in range(40)]
    res = ngram_containment(train, copies + clean, n=13)
    s = res["summary"]
    assert s["copy_level"] == COPY_LEVEL == 0.6
    assert s["n_match_ge_0_8"] == 0
    assert s["n_match_ge_copy_level"] >= 30
    score = np.array([r["match_score"] for r in res["per_test"]])
    assert np.all(score[40:] < COPY_LEVEL)
    finding = contamination_findings(res)[0]
    assert finding["severity"] == "high"
    assert "at least 60%" in finding["summary"]
    assert finding["metrics"]["copy_level"] == COPY_LEVEL


def test_alignment_ignores_a_shared_template():
    rng = np.random.default_rng(1)
    vocab = [f"w{i}" for i in range(3000)]
    tpl = "the following is a problem read it carefully and answer with one number at the end"
    train = [f"{tpl} " + " ".join(rng.choice(vocab, size=30)) + " final answer" for _ in range(400)]
    test = [f"{tpl} " + " ".join(rng.choice(vocab, size=30)) + " final answer" for _ in range(50)]
    res = ngram_containment(train, test, n=13)
    assert max(r["aligned_coverage"] for r in res["per_test"]) < 0.3
    assert contamination_findings(res)[0]["severity"] == "low"


def test_reordered_copies_are_found():
    rng = np.random.default_rng(2)
    vocab = [f"w{i}" for i in range(3000)]
    sents = [[" ".join(rng.choice(vocab, size=12)) + " ." for _ in range(4)] for _ in range(300)]
    train = [" ".join(s) for s in sents]
    copies = [" ".join(s[::-1]) for s in sents[:30]]
    res = ngram_containment(train, copies, n=13)
    assert np.mean([r["match_score"] >= 0.8 for r in res["per_test"]]) >= 0.9


def _templated_pool(n_items, rng, vocab=5000):
    """Problems that reuse earlier problems with a few new words, as many benchmarks do."""
    words = [f"w{i}" for i in range(vocab)]
    bases = [list(rng.choice(words, 30)) for _ in range(n_items // 2)]
    out = []
    for _ in range(n_items):
        t = list(bases[rng.integers(len(bases))])
        for pos in rng.choice(30, 4, replace=False):
            t[pos] = str(rng.choice(words))
        out.append(" ".join(t))
    return out


def _bag_embed(texts, dim=256):
    out = np.zeros((len(texts), dim))
    for i, t in enumerate(texts):
        for w in t.split():
            out[i, hash(w) % dim] += 1.0
    return out


def test_contamination_test_holds_its_level_when_the_benchmark_reuses_templates():
    from defacto.leakage import contamination_test

    shares, flagged_level = [], []
    for seed in range(4):
        rng = np.random.default_rng(seed)
        pool = _templated_pool(1500, rng)
        train, test = pool[:1200], pool[1200:]
        res = contamination_test(train, test, level=0.05, reference_size=300, seed=seed)
        shares.append(res["summary"]["share_flagged"])
        flagged_level.append(np.mean([d["match_score"] >= COPY_LEVEL for d in res["per_test"]]))
    assert np.mean(shares) <= 0.08
    # A fixed copy level calls far more of these fresh items copies.
    assert np.mean(flagged_level) > 2 * np.mean(shares)


def test_contamination_test_flags_edited_copies_and_the_set():
    from defacto.leakage import contamination_test

    rng = np.random.default_rng(5)
    pool = _templated_pool(1400, rng)
    train, fresh = pool[:1200], pool[1200:1380]
    copies = []
    for j in rng.choice(1200, 20, replace=False):
        toks = train[j].split()
        for pos in rng.choice(len(toks), 1, replace=False):
            toks[pos] = "edited"
        copies.append(" ".join(toks))
    test = fresh + copies
    emb = _bag_embed(train + test)
    res = contamination_test(
        train, test, emb[: len(train)], emb[len(train) :], level=0.01, reference_size=300
    )
    flags = [d["flagged"] for d in res["per_test"]]
    assert np.mean(flags[len(fresh) :]) >= 0.9
    assert np.mean(flags[: len(fresh)]) <= 0.05
    assert res["summary"]["p_value"] < 1e-6
    assert res["summary"]["score"] == "match score and cosine"
    assert "cosine" in res["per_test"][0]


def test_contamination_test_rejects_bad_inputs():
    from defacto._validate import InputError
    from defacto.leakage import contamination_test

    rng = np.random.default_rng(0)
    pool = _templated_pool(400, rng)
    emb = _bag_embed(pool)
    with pytest.raises(InputError, match="both"):
        contamination_test(pool[:300], pool[300:], train_embeddings=emb[:300])
    with pytest.raises(InputError, match="shape"):
        contamination_test(pool[:300], pool[300:], emb[:299], emb[300:])
    with pytest.raises(InputError, match="reference_size"):
        contamination_test(pool[:300], pool[300:], level=0.01, reference_size=50)


_TIE_SCRIPT = """
from defacto.leakage import ngram_containment
test = " ".join(f"w{i}" for i in range(16))
# Six train items share one 5-gram each with the test item and tie for five
# alignment candidates. Items 0 to 4 share its last 5 words. Item 5 shares its
# first 5 words and also a 3-word run, so it aligns better.
train = [" ".join(f"z{j}_{k}" for k in range(8)) + " w11 w12 w13 w14 w15" for j in range(5)]
train.append("w0 w1 w2 w3 w4 q0 w6 w7 w8 q1")
print(ngram_containment(train, [test], n=13)["per_test"][0]["aligned_coverage"])
"""


def test_match_score_does_not_depend_on_string_hashing():
    # Ties among train items were broken in set iteration order, so the same
    # data gave different scores in different processes.
    import os
    import subprocess
    import sys

    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    out = set()
    for seed in range(8):
        env = {**os.environ, "PYTHONHASHSEED": str(seed), "PYTHONPATH": src}
        res = subprocess.run(
            [sys.executable, "-c", _TIE_SCRIPT], env=env, capture_output=True, text=True
        )
        assert res.returncode == 0, res.stderr
        out.add(res.stdout.strip())
    assert len(out) == 1
