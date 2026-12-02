"""Stress tests for defacto.leakage with planted ground truth.

Run from the repo root:

    PYTHONPATH=src ../defacto-verifier/.venv/bin/python validation/stress_leakage.py [section ...]

Sections: power rates false_alarms neardup edges probe_null probe_power
probe_contam scale. With no argument every section runs. Results merge into
validation/results/leakage.json, so sections can run one at a time.

Data: GSM8K questions from ~/.cache/defacto/gsm8k (already on disk) and
wikitext-2 from the local Hugging Face cache. Everything else is synthetic.
"""

from __future__ import annotations

import json
import os
import re
import resource
import subprocess
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np

from defacto.leakage import (
    MinHash,
    identity_probe,
    near_duplicates,
    near_duplicates_minhash,
    ngram_containment,
)
from defacto.leakage.text import _tokenize
from defacto.report.build import contamination_findings

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "leakage.json"
GSM_DIR = Path.home() / ".cache" / "defacto" / "gsm8k"


# --------------------------------------------------------------------------- utils
def load_results() -> dict:
    if OUT.exists():
        return json.loads(OUT.read_text())
    return {}


def save_section(name: str, payload: dict) -> None:
    res = load_results()
    res[name] = payload
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2, default=_json_default))
    print(f"[saved] {name}")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def load_gsm(split: str) -> list[str]:
    out = []
    with (GSM_DIR / f"{split}.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line)["question"])
    return out


def example_normalize(t: str) -> str:
    """The normalization examples/gsm8k_overlap.py applies (lower + whitespace)."""
    return " ".join(t.lower().split())


def zipf_doc(rng, vocab_size: int, length: int, a: float = 1.2) -> str:
    ids = rng.zipf(a, size=length) % vocab_size
    return " ".join(f"w{i}" for i in ids)


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(c - h, 4), round(c + h, 4)]


# --------------------------------------------------------------------------- edits
HOMO = {"a": "а", "e": "е", "o": "о", "c": "с", "p": "р"}


def e_verbatim(t, rng):
    return t


def e_upper(t, rng):
    return t.upper()


def e_lower(t, rng):
    return t.lower()


def e_strip_punct(t, rng):
    return re.sub(r"[^\w\s]", "", t)


def e_space_punct(t, rng):
    return re.sub(r"\s+", " ", re.sub(r"([^\w\s])", r" \1 ", t)).strip()


def e_whitespace(t, rng):
    seps = [" ", "  ", "\n", "\t", " \n "]
    words = t.split()
    return "".join(w + seps[int(rng.integers(0, len(seps)))] for w in words)


def e_nbsp(t, rng):
    return t.replace(" ", " ")


def e_zwsp(t, rng):
    words = t.split()
    out = []
    for w in words:
        if len(w) > 2 and rng.random() < 0.15:
            w = w[0] + "​" + w[1:]
        out.append(w)
    return " ".join(out)


def e_homoglyph(t, rng):
    return "".join(HOMO[ch] if ch in HOMO and rng.random() < 0.05 else ch for ch in t)


def e_fullwidth_digits(t, rng):
    return "".join(chr(ord(ch) - 48 + 0xFF10) if "0" <= ch <= "9" else ch for ch in t)


def e_ligature(t, rng):
    return t.replace("fi", "ﬁ").replace("fl", "ﬂ")


def e_numbers(t, rng):
    return re.sub(r"\d+", lambda m: str(int(m.group()) + int(rng.integers(1, 9))), t)


def e_reorder(t, rng):
    sents = re.split(r"(?<=[.?!])\s+", t.strip())
    if len(sents) < 2:
        return t
    for _ in range(10):
        order = rng.permutation(len(sents))
        if not np.array_equal(order, np.arange(len(sents))):
            break
    return " ".join(sents[i] for i in order)


def _syn(frac):
    def f(t, rng):
        words = t.split()
        k = max(1, int(round(frac * len(words))))
        idx = rng.choice(len(words), size=min(k, len(words)), replace=False)
        for i in idx:
            words[i] = words[i] + "_syn"
        return " ".join(words)

    return f


def e_truncate50(t, rng):
    words = t.split()
    return " ".join(words[: max(1, len(words) // 2)])


def e_wrap(t, rng):
    return "Question: " + t + "\nLet's think step by step. Answer:"


EDITS = {
    "verbatim": e_verbatim,
    "upper": e_upper,
    "lower": e_lower,
    "strip_punct": e_strip_punct,
    "space_before_punct": e_space_punct,
    "whitespace_mix": e_whitespace,
    "nbsp_spaces": e_nbsp,
    "zero_width_space": e_zwsp,
    "homoglyph_5pct_chars": e_homoglyph,
    "fullwidth_digits_nfkc": e_fullwidth_digits,
    "ligatures_nfkc": e_ligature,
    "number_change": e_numbers,
    "sentence_reorder": e_reorder,
    "one_word_swap": lambda t, r: _syn(0.0)(t, r),
    "synonym_10pct": _syn(0.10),
    "synonym_20pct": _syn(0.20),
    "truncate_50pct": e_truncate50,
    "prompt_wrap": e_wrap,
}


# --------------------------------------------------------------------------- 1. power
def build_planted(train, n_items, seeds):
    """For each seed, edited variants of n_items train items for every edit type."""
    pool = {}
    for s in seeds:
        rng = np.random.default_rng(1000 + s)
        src = rng.choice(len(train), size=n_items, replace=False)
        for name, fn in EDITS.items():
            erng = np.random.default_rng(10_000 * s + zlib.crc32(name.encode()) % 9973)
            pool.setdefault(name, []).extend((s, int(j), fn(train[j], erng)) for j in src)
    return pool


def section_power():
    train = load_gsm("train")
    test = load_gsm("test")
    seeds = list(range(5))
    pool = build_planted(train, 200, seeds)
    out = {"setup": "GSM8K: 1319 real test items + 200 edited copies of train items per edit, 5 seeds"}
    per_item = {}
    for norm_name, norm in (("raw", lambda x: x), ("example_normalize", example_normalize)):
        tr = [norm(t) for t in train]
        for n in (13, 8):
            items = [norm(t) for t in test]
            labels = [("clean", -1, -1)] * len(test)
            for name, lst in pool.items():
                for s, j, txt in lst:
                    items.append(norm(txt))
                    labels.append((name, s, j))
            t0 = time.time()
            res = ngram_containment(tr, items, n=n)
            dt = time.time() - t0
            conts = np.array([r["max_containment"] for r in res["per_test"]])
            best = [r["best_train_index"] for r in res["per_test"]]
            key = f"{norm_name}_n{n}"
            rows = {}
            clean = conts[: len(test)]
            rows["clean_gsm8k_test"] = {
                "n": len(test),
                "frac_ge_0_8": float(np.mean(clean >= 0.8)),
                "frac_ge_0_5": float(np.mean(clean >= 0.5)),
                "mean": float(clean.mean()),
            }
            for name in pool:
                idx = [i for i, lab in enumerate(labels) if lab[0] == name]
                c = conts[idx]
                src_ok = np.mean([best[i] == labels[i][2] for i in idx])
                by_seed = [
                    float(np.mean(c[[k for k, i in enumerate(idx) if labels[i][1] == s]] >= 0.8))
                    for s in seeds
                ]
                rows[name] = {
                    "recall_ge_0_8": float(np.mean(c >= 0.8)),
                    "recall_ge_0_8_seed_sd": float(np.std(by_seed)),
                    "recall_ge_0_5": float(np.mean(c >= 0.5)),
                    "mean_containment": float(c.mean()),
                    "median_containment": float(np.median(c)),
                    "best_match_is_source": float(src_ok),
                }
            per_item[key] = conts.tolist()
            out[key] = {"seconds": round(dt, 2), "by_edit": rows}
            print(key, {k: round(v.get("recall_ge_0_8", v.get("frac_ge_0_8")), 3) for k, v in rows.items()})
    # Single-word substitution: containment vs n for GSM8K-length items
    lens = [len(t.split()) for t in test]
    out["gsm8k_test_word_length"] = {
        "median": float(np.median(lens)),
        "p10": float(np.percentile(lens, 10)),
        "p90": float(np.percentile(lens, 90)),
        "frac_lt_13_words": float(np.mean(np.array(lens) < 13)),
    }
    save_section("power", out)


# --------------------------------------------------------------------------- 2. rates
def section_rates():
    """Set-level detection at contamination rates 1, 5, 20, 50 percent.

    Rebuilds the planted pool, computes per-item containment once per
    configuration, then forms 100 random test sets per rate by mixing clean
    GSM8K test items with planted items. A set is 'flagged high' when the
    report severity would be high (any item >= 0.8).
    """
    train = load_gsm("train")
    test = load_gsm("test")
    seeds = list(range(5))
    pool = build_planted(train, 200, seeds)
    edits = ["verbatim", "lower", "strip_punct", "homoglyph_5pct_chars", "number_change",
             "one_word_swap", "synonym_10pct", "sentence_reorder", "truncate_50pct"]
    out = {"setup": "test sets of 1319 items; clean part drawn from real GSM8K test, planted part from edited train copies; 100 draws per cell"}
    for n in (13, 8):
        items = list(test)
        tags = ["clean"] * len(test)
        for name in edits:
            for s, j, txt in pool[name]:
                items.append(txt)
                tags.append(name)
        res = ngram_containment(train, items, n=n)
        conts = np.array([r["max_containment"] for r in res["per_test"]])
        tags = np.array(tags)
        clean = conts[tags == "clean"]
        N = len(test)
        cfg = {}
        rng = np.random.default_rng(0)
        for name in ["none"] + edits:
            planted = conts[tags == name] if name != "none" else np.array([])
            for f in ([0.0] if name == "none" else [0.01, 0.05, 0.2, 0.5]):
                k = int(round(f * N))
                flags_high, flags_med, est, means = [], [], [], []
                for _ in range(100):
                    c = rng.choice(clean, size=N - k, replace=False)
                    p = rng.choice(planted, size=k, replace=True) if k else np.array([])
                    allc = np.concatenate([c, p])
                    summ = {"n_test": N, "mean_max_containment": float(allc.mean()),
                            "max_containment": float(allc.max()),
                            "n_containment_ge_0_5": int(np.sum(allc >= 0.5)),
                            "n_containment_ge_0_8": int(np.sum(allc >= 0.8))}
                    sev = contamination_findings({"summary": summ})[0]["severity"]
                    flags_high.append(sev == "high")
                    flags_med.append(sev in ("high", "medium"))
                    est.append(summ["n_containment_ge_0_8"] / N)
                    means.append(summ["mean_max_containment"])
                cfg[f"{name}@{f}"] = {
                    "true_rate": f,
                    "p_severity_high": float(np.mean(flags_high)),
                    "p_severity_medium_or_high": float(np.mean(flags_med)),
                    "est_rate_ge_0_8_mean": float(np.mean(est)),
                    "mean_max_containment_mean": float(np.mean(means)),
                }
        out[f"n{n}"] = cfg
        print(f"n={n}", {k: (v["p_severity_high"], round(v["est_rate_ge_0_8_mean"], 4)) for k, v in cfg.items() if k.endswith("@0.05") or k.startswith("none")})
    save_section("rates", out)


# --------------------------------------------------------------------------- 3. false alarms
def section_false_alarms():
    out = {}
    train = load_gsm("train")
    test = load_gsm("test")

    # 3a. Clean GSM8K at defaults
    r = ngram_containment(train, test)
    s = r["summary"]
    out["gsm8k_clean_default"] = {**{k: s[k] for k in ("mean_max_containment", "max_containment",
                                  "n_containment_ge_0_5", "n_containment_ge_0_8")},
                                  "severity": contamination_findings(r)[0]["severity"]}

    # 3b. Shared prompt template around disjoint questions (eval prompt formats)
    prefix = ("The following is a grade school math word problem. Read the problem carefully, "
              "reason step by step, and give the final numeric answer on the last line.")
    suffix = "Show your work. Final answer:"
    trw = [f"{prefix} {q} {suffix}" for q in train]
    tew = [f"{prefix} {q} {suffix}" for q in test]
    for n in (13, 8):
        r = ngram_containment(trw, tew, n=n)
        c = np.array([x["max_containment"] for x in r["per_test"]])
        out[f"gsm8k_template_wrapped_n{n}"] = {
            "prefix_words": len(prefix.split()), "suffix_words": len(suffix.split()),
            "true_contamination": 0.0,
            "frac_ge_0_5": float(np.mean(c >= 0.5)), "frac_ge_0_8": float(np.mean(c >= 0.8)),
            "mean_max_containment": float(c.mean()),
            "severity": contamination_findings(r)[0]["severity"],
        }

    # 3c. Short multiple-choice items with shared boilerplate, disjoint content
    rng = np.random.default_rng(3)
    head = "The following are multiple choice questions about high school mathematics. Choose the single best answer."
    def mc(rng):
        q = zipf_doc(rng, 20000, 9, a=1.05)
        opts = " ".join(f"{L}. {zipf_doc(rng, 20000, 2, a=1.05)}" for L in "ABCD")
        return f"{head} Question: {q} {opts} Answer:"
    trm = [mc(rng) for _ in range(5000)]
    tem = [mc(rng) for _ in range(1000)]
    for n in (13, 8):
        r = ngram_containment(trm, tem, n=n)
        c = np.array([x["max_containment"] for x in r["per_test"]])
        out[f"mc_boilerplate_n{n}"] = {
            "true_contamination": 0.0,
            "frac_ge_0_5": float(np.mean(c >= 0.5)), "frac_ge_0_8": float(np.mean(c >= 0.8)),
            "mean_max_containment": float(c.mean()),
            "severity": contamination_findings(r)[0]["severity"],
        }

    # 3d. Short texts: clean (no alarm) but also zero power on exact copies
    rng = np.random.default_rng(4)
    short_train = [zipf_doc(rng, 5000, int(rng.integers(5, 12))) for _ in range(3000)]
    short_test_clean = [zipf_doc(rng, 5000, int(rng.integers(5, 12))) for _ in range(500)]
    short_test_copy = list(rng.choice(short_train, 500, replace=False))
    r = ngram_containment(short_train, short_test_clean + short_test_copy)
    c = np.array([x["max_containment"] for x in r["per_test"]])
    out["short_texts_5_to_11_words_default_n13"] = {
        "clean_frac_ge_0_8": float(np.mean(c[:500] >= 0.8)),
        "verbatim_copy_recall_ge_0_8": float(np.mean(c[500:] >= 0.8)),
        "severity_with_50pct_verbatim": contamination_findings(r)[0]["severity"],
        "mean_max_containment_with_50pct_verbatim": r["summary"]["mean_max_containment"],
    }
    for n in (5, 3):
        r = ngram_containment(short_train, short_test_clean + short_test_copy, n=n)
        c = np.array([x["max_containment"] for x in r["per_test"]])
        out[f"short_texts_n{n}"] = {"clean_frac_ge_0_8": float(np.mean(c[:500] >= 0.8)),
                                    "clean_frac_ge_0_5": float(np.mean(c[:500] >= 0.5)),
                                    "verbatim_copy_recall_ge_0_8": float(np.mean(c[500:] >= 0.8))}
    # real short items: GSM8K final question sentences
    last = lambda q: re.split(r"(?<=[.?!])\s+", q.strip())[-1]
    trl = [last(q) for q in train]
    tel = [last(q) for q in test]
    lens = np.array([len(t.split()) for t in tel])
    for n in (13, 8, 5):
        r = ngram_containment(trl, tel, n=n)
        c = np.array([x["max_containment"] for x in r["per_test"]])
        out[f"gsm8k_last_sentence_n{n}"] = {
            "median_words": float(np.median(lens)),
            "frac_shorter_than_n": float(np.mean(lens < n)),
            "frac_ge_0_8_distinct_problems": float(np.mean(c >= 0.8)),
        }

    # 3e. Very long texts: wikitext-2 articles, train vs test (different articles)
    try:
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from datasets import load_dataset
        d = load_dataset("wikitext", "wikitext-2-raw-v1")

        def articles(split):
            arts, cur = [], []
            for line in d[split]["text"]:
                if re.match(r"^ = [^=].* = $", line.rstrip("\n")):
                    if cur:
                        arts.append(" ".join(cur))
                    cur = [line.strip()]
                elif line.strip():
                    cur.append(line.strip())
            if cur:
                arts.append(" ".join(cur))
            return arts

        wtr, wte = articles("train"), articles("test")
        wl = [len(a.split()) for a in wte]
        for n in (13, 8):
            r = ngram_containment(wtr, wte, n=n)
            c = np.array([x["max_containment"] for x in r["per_test"]])
            out[f"wikitext_long_n{n}"] = {
                "n_train_articles": len(wtr), "n_test_articles": len(wte),
                "median_test_words": float(np.median(wl)),
                "frac_ge_0_5": float(np.mean(c >= 0.5)), "frac_ge_0_8": float(np.mean(c >= 0.8)),
                "mean_max_containment": float(c.mean()), "max": float(c.max()),
                "severity": contamination_findings(r)[0]["severity"],
            }
        # 3f. Dilution: copy a passage of a train article into a clean long test doc
        rng = np.random.default_rng(5)
        dil = {}
        for frac in (0.05, 0.2, 0.5, 1.0, 4.0):
            items, shares = [], []
            for _ in range(100):
                host = wte[int(rng.integers(0, len(wte)))].split()
                donor = wtr[int(rng.integers(0, len(wtr)))].split()
                k = max(13, int(frac * len(host)))
                start = int(rng.integers(0, max(1, len(donor) - k)))
                passage = donor[start:start + k]
                pos = int(rng.integers(0, len(host)))
                items.append(" ".join(host[:pos] + passage + host[pos:]))
                shares.append(len(passage) / (len(host) + len(passage)))
            r = ngram_containment(wtr, items, n=13)
            c = np.array([x["max_containment"] for x in r["per_test"]])
            dil[f"copied_share_{frac}"] = {"actual_copied_share_mean": float(np.mean(shares)),
                                           "recall_ge_0_8": float(np.mean(c >= 0.8)),
                                           "recall_ge_0_5": float(np.mean(c >= 0.5)),
                                           "mean_containment": float(c.mean())}
        out["long_doc_partial_copy_n13"] = dil
    except Exception as exc:  # pragma: no cover
        out["wikitext_error"] = repr(exc)

    # 3g. max_jaccard is not the max Jaccard
    train_mj = ["a b c d e f g h i j k l m n o p q r s t u v w x y z " * 4, "a b c d e f"]
    r = ngram_containment(train_mj, ["a b c d e f"], n=2)
    row = r["per_test"][0]
    out["max_jaccard_mislabel"] = {
        "reported_best_train_index": row["best_train_index"],
        "reported_max_jaccard": row["max_jaccard"],
        "true_max_jaccard": 1.0,
        "note": "test item equals train[1] exactly; ties on intersection go to the first train doc",
    }
    for k, v in out.items():
        print(k, v)
    save_section("false_alarms", out)


# --------------------------------------------------------------------------- 4. near duplicates
def section_neardup():
    out = {}
    train = load_gsm("train")
    rng = np.random.default_rng(11)
    src = rng.choice(len(train), 300, replace=False)
    # 4a. Jaccard at default n=13 vs number of word substitutions (GSM8K lengths)
    curve = {}
    for k in (0, 1, 2, 3, 5):
        js = []
        for j in src:
            w = train[j].split()
            w2 = list(w)
            for i in rng.choice(len(w), size=min(k, len(w)), replace=False):
                w2[i] = w2[i] + "_x"
            a, b = _tokenize(" ".join(w), 13, "word"), _tokenize(" ".join(w2), 13, "word")
            if a and b:
                js.append(len(a & b) / len(a | b))
        js = np.array(js)
        curve[f"{k}_word_edits"] = {"mean_jaccard_n13": float(js.mean()),
                                    "frac_ge_0_8": float(np.mean(js >= 0.8))}
    out["jaccard_vs_edits_gsm8k_n13"] = curve
    # same via near_duplicates() default on a mixed corpus
    texts, truth = [], set()
    for idx, j in enumerate(src[:150]):
        w = train[j].split()
        w2 = list(w)
        w2[int(rng.integers(0, len(w)))] += "_x"
        texts += [train[j], " ".join(w2)]
        truth.add((2 * idx, 2 * idx + 1))
    pairs = near_duplicates(texts)
    found = {(p["i"], p["j"]) for p in pairs}
    out["near_duplicates_default_one_edit"] = {"planted_pairs": len(truth),
                                               "found": len(found & truth),
                                               "recall": len(found & truth) / len(truth)}
    pairs8 = near_duplicates(texts, n=8)
    found8 = {(p["i"], p["j"]) for p in pairs8}
    out["near_duplicates_n8_one_edit"] = {"recall": len(found8 & truth) / len(truth)}

    # 4b. MinHash LSH recall vs exact, planted pairs at controlled Jaccard, 20 seeds
    def pair_with_jaccard(rng, target, m=200):
        # sets of shingles via n=1 tokens: base m unique tokens, keep shared s, add new
        # J = s / (2m - s)  =>  s = 2mJ/(1+J)
        s = int(round(2 * m * target / (1 + target)))
        base = [f"t{rng.integers(1e12)}" for _ in range(m)]
        other = base[:s] + [f"u{rng.integers(1e12)}" for _ in range(m - s)]
        return " ".join(base), " ".join(other)

    lsh = {}
    for target in (0.8, 0.82, 0.85, 0.9, 0.95):
        rec = []
        for seed in range(20):
            prng = np.random.default_rng(seed)
            texts = []
            for _ in range(50):
                a, b = pair_with_jaccard(prng, target)
                texts += [a, b]
            exact = {(p["i"], p["j"]) for p in near_duplicates(texts, n=1, threshold=0.0) if p["jaccard"] >= 0.8 and p["j"] == p["i"] + 1 and p["i"] % 2 == 0}
            mh = {(p["i"], p["j"]) for p in near_duplicates_minhash(texts, n=1, threshold=0.8, seed=seed)}
            if exact:
                rec.append(len(mh & exact) / len(exact))
        theo = 1 - (1 - target ** 8) ** 16
        lsh[f"J={target}"] = {"minhash_recall_mean": float(np.mean(rec)) if rec else None,
                              "minhash_recall_min": float(np.min(rec)) if rec else None,
                              "theory_128perm_16bands": round(theo, 4), "seeds": len(rec)}
    out["minhash_recall_vs_exact"] = lsh

    # 4c. MinHash Jaccard estimator bias
    mhobj = MinHash(num_perm=128, seed=0)
    errs = {}
    prng = np.random.default_rng(1)
    for target in (0.2, 0.5, 0.8):
        e = []
        for _ in range(200):
            a, b = pair_with_jaccard(prng, target)
            sa, sb = set(a.split()), set(b.split())
            tj = len(sa & sb) / len(sa | sb)
            e.append(mhobj.jaccard(mhobj.signature(sa), mhobj.signature(sb)) - tj)
        e = np.array(e)
        errs[f"J={target}"] = {"bias": float(e.mean()), "sd": float(e.std()),
                               "binomial_sd_expected": float(np.sqrt(target * (1 - target) / 128))}
    out["minhash_estimator_error"] = errs

    # 4d. Parameter footguns
    texts = [zipf_doc(np.random.default_rng(i), 3000, 40) for i in range(400)]
    t0 = time.time()
    r1 = near_duplicates_minhash(texts, num_perm=8, num_bands=16)
    t1 = time.time() - t0
    from defacto.leakage.minhash import _lsh_candidates
    sig = np.stack([MinHash(8, 0).signature(_tokenize(t, 13, "word")) for t in texts])
    cands_bad = len(_lsh_candidates(sig, 16))
    sig2 = np.stack([MinHash(128, 0).signature(_tokenize(t, 13, "word")) for t in texts])
    cands_ok = len(_lsh_candidates(sig2, 16))
    out["num_bands_gt_num_perm"] = {"n_docs": 400, "candidate_pairs_num_perm8_bands16": cands_bad,
                                    "all_pairs": 400 * 399 // 2, "candidate_pairs_default": cands_ok,
                                    "seconds": round(t1, 2), "warning_raised": False}
    # num_perm not divisible by bands: trailing rows silently dropped
    out["num_perm_100_bands_16_rows_used"] = (100 // 16) * 16
    print(json.dumps(out, indent=1, default=_json_default))
    save_section("neardup", out)


# --------------------------------------------------------------------------- 5. edges
def _try(fn):
    try:
        v = fn()
        return {"ok": True, "result": v}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def section_edges():
    E = {}
    s = lambda r: {k: r["summary"][k] for k in ("n_test", "mean_max_containment", "max_containment", "n_containment_ge_0_8")}
    E["containment_empty_both"] = _try(lambda: s(ngram_containment([], [])))
    E["containment_empty_train"] = _try(lambda: s(ngram_containment([], ["a b c d e f g h i j k l m n o"])))
    E["containment_empty_test_severity"] = _try(lambda: contamination_findings(ngram_containment(["x"], []))[0]["severity"])
    E["containment_empty_strings"] = _try(lambda: s(ngram_containment([""], [""])))
    E["containment_single_item_exact"] = _try(lambda: s(ngram_containment(["a b c d e f g h i j k l m"], ["a b c d e f g h i j k l m"])))
    E["containment_12_word_exact_copy_default_n13"] = _try(lambda: s(ngram_containment(["one two three four five six seven eight nine ten eleven twelve"], ["one two three four five six seven eight nine ten eleven twelve"])))
    zh = "小明有五个苹果，他给了小红两个苹果，然后又买了三个苹果。请问小明现在有几个苹果？"
    E["containment_chinese_exact_copy_word_n13"] = _try(lambda: s(ngram_containment([zh], [zh])))
    E["containment_chinese_exact_copy_char_n13"] = _try(lambda: s(ngram_containment([zh], [zh], tokenizer="char")))
    E["containment_tokenizer_typo_Word"] = _try(lambda: {"tokenizer": "Word", **s(ngram_containment(["a b c d"], ["x y a b"], n=3, tokenizer="Word"))})
    E["containment_tokenizer_typo_whitespace_disjoint_words"] = _try(lambda: s(ngram_containment(["the cat sat on the mat today"], ["dog ran far away from the cat sat"], n=5, tokenizer="words")))
    E["containment_n0_disjoint"] = _try(lambda: s(ngram_containment(["apple banana"], ["zebra yak"], n=0)))
    E["containment_n_negative_disjoint"] = _try(lambda: s(ngram_containment(["apple banana cherry"], ["zebra yak xylophone"], n=-1)))
    E["containment_huge_n_exact_copy"] = _try(lambda: s(ngram_containment(["a b c"] , ["a b c"], n=10**9)))
    E["containment_duplicates_within_test"] = _try(lambda: s(ngram_containment(["a b c d e"], ["a b c d e"] * 3, n=2)))
    E["containment_whitespace_only"] = _try(lambda: s(ngram_containment(["   "], ["\n\t "], n=1)))
    E["containment_none_item"] = _try(lambda: s(ngram_containment(["a b"], [None], n=1)))
    E["containment_string_instead_of_list"] = _try(lambda: s(ngram_containment("a b c d", "a b c d", n=2)))
    E["near_duplicates_empty"] = _try(lambda: near_duplicates([]))
    E["near_duplicates_short_exact_dups_default"] = _try(lambda: near_duplicates(["what is two plus two"] * 3))
    E["minhash_empty"] = _try(lambda: near_duplicates_minhash([]))
    E["minhash_single"] = _try(lambda: near_duplicates_minhash(["a b c"]))
    E["minhash_short_exact_dups_default"] = _try(lambda: near_duplicates_minhash(["what is two plus two"] * 3))
    E["minhash_threshold_gt_1"] = _try(lambda: near_duplicates_minhash(["a b c d"] * 2, n=2, threshold=1.5))
    E["minhash_num_bands_0"] = _try(lambda: near_duplicates_minhash(["a b c d"] * 2, n=2, num_bands=0))
    # probe edges
    P = dict(n_bootstrap=50, n_permutations=50, seed=0)
    E["probe_empty"] = _try(lambda: identity_probe(texts=[], groups=[], **P)["verdict"])
    E["probe_single_item"] = _try(lambda: identity_probe(texts=["a b c"], groups=[0], **P)["verdict"])
    E["probe_two_items"] = _try(lambda: {k: v for k, v in identity_probe(texts=["a b c", "d e f"], groups=[0, 1], **P).items() if k in ("balanced_accuracy", "p_value", "ci_lower", "ci_upper", "verdict")})
    E["probe_one_group"] = _try(lambda: {k: v for k, v in identity_probe(texts=[f"t{i} u v w" for i in range(20)], groups=[0] * 20, **P).items() if k in ("balanced_accuracy", "chance", "p_value", "verdict")})
    E["probe_texts_shorter_than_n"] = _try(lambda: {k: v for k, v in identity_probe(texts=["a b"] * 20, groups=[0, 1] * 10, **P).items() if k in ("balanced_accuracy", "p_value", "verdict")})
    E["probe_none_and_int_groups_mixed"] = _try(lambda: identity_probe(texts=["a b c d"] * 20, groups=[None, 1] * 10, **P)["verdict"])
    E["probe_nan_features"] = _try(lambda: {k: v for k, v in identity_probe(features=np.full((20, 3), np.nan), groups=[0, 1] * 10, **P).items() if k in ("balanced_accuracy", "p_value", "ci_lower", "verdict")})
    E["probe_callable_tokenizer"] = _try(lambda: identity_probe(texts=["a b c d"] * 20, groups=[0, 1] * 10, tokenizer=str.split, **P)["verdict"])
    E["probe_chinese_word_tokenizer_disjoint_groups"] = _try(lambda: {k: v for k, v in identity_probe(texts=["小明有五个苹果"] * 20 + ["今天天气很好啊"] * 20, groups=[0] * 20 + [1] * 20, **P).items() if k in ("balanced_accuracy", "p_value", "verdict")})
    for k, v in E.items():
        print(k, v)
    save_section("edges", E)


# --------------------------------------------------------------------------- 6. probe null
def _probe_summary(rows, alpha=0.05, truth=None):
    p = np.array([r["p_value"] for r in rows])
    ba = np.array([r["balanced_accuracy"] for r in rows])
    v = np.array([r["verdict"] != "no_group_identity_signal" for r in rows])
    d = {"runs": len(rows),
         "fpr_p_lt_alpha": float(np.mean(p < alpha)), "fpr_ci95": wilson(int(np.sum(p < alpha)), len(rows)),
         "verdict_flag_rate": float(np.mean(v)),
         "p_le_0.01": float(np.mean(p <= 0.01)), "p_le_0.10": float(np.mean(p <= 0.10)),
         "p_quartiles": [float(x) for x in np.percentile(p, [25, 50, 75])],
         "mean_ba": float(ba.mean()), "sd_ba": float(ba.std()),
         "mean_null_sd": float(np.mean([r["null_std"] for r in rows]))}
    if truth is not None:
        lo = np.array([r["ci_lower"] for r in rows])
        hi = np.array([r["ci_upper"] for r in rows])
        ok = (lo <= truth) & (truth <= hi)
        d["ci_coverage"] = float(np.mean(ok))
        d["ci_coverage_ci95"] = wilson(int(np.sum(ok)), len(rows))
        d["ci_nan_rate"] = float(np.mean(np.isnan(lo) | np.isnan(hi)))
        d["ci_mean_width"] = float(np.nanmean(hi - lo))
        d["ci_miss_below_truth"] = float(np.mean(hi < truth))
        d["ci_miss_above_truth"] = float(np.mean(lo > truth))
    return d


def section_probe_null():
    R = int(os.environ.get("PROBE_SEEDS", "200"))
    kw = dict(n_permutations=200, n_bootstrap=200)
    out = {"seeds": R, "alpha": 0.05, "n_permutations": 200, "n_bootstrap": 200}

    # 6a iid null: 200 texts, same distribution, random balanced labels
    rows = []
    for s in range(R):
        rng = np.random.default_rng(s)
        texts = [zipf_doc(rng, 300, 30) for _ in range(200)]
        groups = rng.permutation([0] * 100 + [1] * 100)
        rows.append(identity_probe(texts=texts, groups=groups, seed=s, **kw))
    out["iid_text_n200"] = _probe_summary(rows, truth=0.5)
    print("iid", out["iid_text_n200"])

    # 6b clustered null: 40 clusters x 5 rows, cluster-specific vocabulary, labels per cluster
    rows = []
    for s in range(R):
        rng = np.random.default_rng(10_000 + s)
        texts, groups, clusters = [], [], []
        lab = rng.permutation([0] * 20 + [1] * 20)
        for c in range(40):
            topic = [f"c{c}_{i}" for i in range(15)]
            for _ in range(5):
                w = list(rng.choice(topic, 15)) + [f"w{x}" for x in rng.zipf(1.2, 15) % 300]
                rng.shuffle(w)
                texts.append(" ".join(w))
                groups.append(int(lab[c]))
                clusters.append(c)
        rows.append(identity_probe(texts=texts, groups=groups, clusters=clusters, seed=s, **kw))
    out["clustered_text_40x5_labels_per_cluster"] = _probe_summary(rows, truth=0.5)
    print("clustered", out["clustered_text_40x5_labels_per_cluster"])

    # 6c clustered null, features mode, strong within-cluster correlation
    rows = []
    for s in range(R):
        rng = np.random.default_rng(20_000 + s)
        nc, m, d = 30, 6, 10
        lab = rng.permutation([0] * 15 + [1] * 15)
        cent = rng.normal(size=(nc, d)) * 2.0
        X = np.repeat(cent, m, axis=0) + rng.normal(size=(nc * m, d)) * 0.5
        g = np.repeat(lab, m)
        cl = np.repeat(np.arange(nc), m)
        rows.append(identity_probe(features=X, groups=g, clusters=cl, seed=s, **kw))
    out["clustered_features_30x6_labels_per_cluster"] = _probe_summary(rows, truth=0.5)
    print("clustered feats", out["clustered_features_30x6_labels_per_cluster"])

    # 6d imbalanced 90/10, n=60
    rows = []
    for s in range(R):
        rng = np.random.default_rng(30_000 + s)
        texts = [zipf_doc(rng, 300, 30) for _ in range(60)]
        groups = rng.permutation([0] * 54 + [1] * 6)
        rows.append(identity_probe(texts=texts, groups=groups, seed=s, **kw))
    out["imbalanced_90_10_n60"] = _probe_summary(rows, truth=0.5)
    print("imb", out["imbalanced_90_10_n60"])

    # 6e k=5 groups
    rows = []
    for s in range(R):
        rng = np.random.default_rng(40_000 + s)
        texts = [zipf_doc(rng, 300, 30) for _ in range(150)]
        groups = rng.permutation(np.repeat(np.arange(5), 30))
        rows.append(identity_probe(texts=texts, groups=groups, seed=s, **kw))
    out["k5_n150"] = _probe_summary(rows, truth=0.2)
    print("k5", out["k5_n150"])

    # 6f real GSM8K null: random halves of GSM8K train
    train = load_gsm("train")
    rows = []
    for s in range(min(R, 100)):
        rng = np.random.default_rng(50_000 + s)
        idx = rng.choice(len(train), 400, replace=False)
        texts = [example_normalize(train[i]) for i in idx]
        groups = [0] * 200 + [1] * 200
        rows.append(identity_probe(texts=texts, groups=groups, seed=s, **kw))
    out["gsm8k_random_halves_n400"] = _probe_summary(rows, truth=0.5)
    print("gsm", out["gsm8k_random_halves_n400"])
    save_section("probe_null", out)


# --------------------------------------------------------------------------- 7. probe power + coverage
def _ridge_truth(make, n, lam=1.0, reps=200, big=20000, seed=0):
    """Expected held-out balanced accuracy of a ridge fit on 0.8n rows (Monte Carlo)."""
    from defacto.leakage.probe import _balanced_accuracy, _ridge_fit, _ridge_predict
    rng = np.random.default_rng(seed)
    Xb, yb = make(rng, big)
    accs = []
    for _ in range(reps):
        X, y = make(rng, int(round(0.8 * n)))
        fit = _ridge_fit(X, y, lam)
        accs.append(_balanced_accuracy(yb, _ridge_predict(fit, Xb)))
    return float(np.mean(accs))


def section_probe_power():
    R = int(os.environ.get("PROBE_SEEDS", "100"))
    kw = dict(n_permutations=200, n_bootstrap=200)
    out = {"seeds": R}

    # 7a features: planted memorization feature (one informative dim among 20)
    for delta in (0.0, 0.3, 0.6, 1.0):
        def make(rng, m, delta=delta):
            y = rng.integers(0, 2, m)
            X = rng.normal(size=(m, 20))
            X[:, 0] += delta * y
            return X, y
        truth = _ridge_truth(make, 200) if delta > 0 else 0.5
        rows = []
        for s in range(R):
            X, y = make(np.random.default_rng(60_000 + s), 200)
            rows.append(identity_probe(features=X, groups=y, seed=s, **kw))
        d = _probe_summary(rows, truth=truth)
        d["truth_expected_heldout_ba"] = truth
        d["power_p_lt_0.05"] = d.pop("fpr_p_lt_alpha")
        out[f"features_delta_{delta}"] = d
        print("delta", delta, d)

    # 7b text: planted canary phrase in a share q of group-1 texts
    for q in (0.0, 0.1, 0.25, 0.5):
        rows = []
        for s in range(R):
            rng = np.random.default_rng(70_000 + s)
            texts, groups = [], []
            for i in range(200):
                g = i % 2
                t = zipf_doc(rng, 300, 30)
                if g == 1 and rng.random() < q:
                    w = t.split()
                    pos = int(rng.integers(0, len(w)))
                    t = " ".join(w[:pos] + ["canary", "string", "xq7", "memorized", "token"] + w[pos:])
                texts.append(t)
                groups.append(g)
            rows.append(identity_probe(texts=texts, groups=groups, seed=s, **kw))
        d = _probe_summary(rows)
        d["power_p_lt_0.05"] = d.pop("fpr_p_lt_alpha")
        d["oracle_ba_if_canary_perfectly_used"] = 0.5 + q / 2
        out[f"text_canary_share_{q}"] = d
        print("canary", q, d)

    # 7c split-variance check: how much does the observed BA move with the probe split seed?
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 20)); y = rng.integers(0, 2, 200); X[:, 0] += 0.6 * y
    bas = [identity_probe(features=X, groups=y, seed=s, n_permutations=1, n_bootstrap=20)["balanced_accuracy"] for s in range(50)]
    out["same_data_split_seed_spread"] = {"min": float(min(bas)), "max": float(max(bas)), "sd": float(np.std(bas))}
    save_section("probe_power", out)


# --------------------------------------------------------------------------- 8. probe vs contamination
def section_probe_contam():
    train = load_gsm("train")
    test = load_gsm("test")
    out = {}
    for frac in (0.0, 0.2, 0.5, 1.0):
        rows, flags = [], []
        for s in range(20):
            rng = np.random.default_rng(80_000 + s)
            trs = [train[i] for i in rng.choice(len(train), 400, replace=False)]
            tes = [test[i] for i in rng.choice(len(test), 400, replace=False)]
            k = int(frac * 400)
            # contaminate: replace k test items with verbatim copies of other train items
            other = [train[i] for i in rng.choice(len(train), k, replace=False)]
            tes = other + tes[k:]
            texts = [example_normalize(t) for t in trs + tes]
            groups = ["train"] * 400 + ["test"] * 400
            rows.append(identity_probe(texts=texts, groups=groups, seed=s, n_permutations=200, n_bootstrap=100))
            c = ngram_containment([example_normalize(t) for t in train], [example_normalize(t) for t in tes])
            flags.append(contamination_findings(c)[0]["severity"])
        d = _probe_summary(rows)
        out[f"verbatim_contamination_{frac}"] = {
            "probe_mean_ba": d["mean_ba"], "probe_flag_rate": d["verdict_flag_rate"],
            "containment_severity_high_rate": float(np.mean([f == "high" for f in flags])),
        }
        print(frac, out[f"verbatim_contamination_{frac}"])
    save_section("probe_contam", out)


# --------------------------------------------------------------------------- 9. scale
def _scale_worker(kind: str, n_train: int, n_test: int, extra: str):
    rng = np.random.default_rng(0)
    L = 60
    boiler = ("Answer the following question carefully and show every step of your "
              "reasoning before you write the final answer below .").split()
    def doc():
        d = zipf_doc(rng, 50000, L, a=1.1)
        return (" ".join(boiler) + " " + d) if extra == "boilerplate" else d
    t0 = time.time()
    if kind == "containment":
        tr = [doc() for _ in range(n_train)]
        te = [doc() for _ in range(n_test)]
        gen = time.time() - t0
        t0 = time.time()
        r = ngram_containment(tr, te, n=13)
        info = {"n_ge_0_8": r["summary"]["n_containment_ge_0_8"]}
    elif kind == "neardup":
        tr = [doc() for _ in range(n_train)]
        gen = time.time() - t0
        t0 = time.time()
        info = {"pairs": len(near_duplicates(tr))}
    elif kind == "minhash":
        if extra == "short":
            tr = [zipf_doc(rng, 50000, 8, a=1.1) for _ in range(n_train)]
        else:
            tr = [doc() for _ in range(n_train)]
        gen = time.time() - t0
        t0 = time.time()
        info = {"pairs": len(near_duplicates_minhash(tr))}
    elif kind == "probe":
        tr = [doc() for _ in range(n_train)]
        g = rng.integers(0, 2, n_train)
        gen = time.time() - t0
        t0 = time.time()
        r = identity_probe(texts=tr, groups=g)
        info = {"ba": r["balanced_accuracy"], "p": r["p_value"]}
    dt = time.time() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024
    print(json.dumps({"seconds": round(dt, 2), "gen_seconds": round(gen, 2), "peak_rss_mb": round(rss_mb, 1), **info}))


def section_scale():
    cases = [
        ("containment", 10_000, 10_000, "plain", 900),
        ("containment", 100_000, 10_000, "plain", 1800),
        ("containment", 10_000, 10_000, "boilerplate", 1800),
        ("containment", 100_000, 10_000, "boilerplate", 1800),
        ("neardup", 1_000, 0, "plain", 600),
        ("neardup", 3_000, 0, "plain", 900),
        ("minhash", 10_000, 0, "plain", 900),
        ("minhash", 100_000, 0, "plain", 1800),
        ("minhash", 3_000, 0, "short", 900),
        ("minhash", 10_000, 0, "short", 900),
        ("probe", 2_000, 0, "plain", 1800),
        ("probe", 10_000, 0, "plain", 1800),
    ]
    only = os.environ.get("SCALE_ONLY")
    out = load_results().get("scale", {})
    for kind, a, b, extra, to in cases:
        key = f"{kind}_{a}x{b}_{extra}"
        if only and only not in key:
            continue
        print("running", key, flush=True)
        try:
            p = subprocess.run([sys.executable, __file__, "_worker", kind, str(a), str(b), extra],
                               capture_output=True, text=True, timeout=to,
                               env={**os.environ})
            if p.returncode != 0:
                out[key] = {"error": p.stderr[-800:], "returncode": p.returncode}
            else:
                out[key] = json.loads(p.stdout.strip().splitlines()[-1])
        except subprocess.TimeoutExpired:
            out[key] = {"timeout_seconds": to}
        print(key, out[key], flush=True)
        save_section("scale", out)


SECTIONS = {
    "power": section_power,
    "rates": section_rates,
    "false_alarms": section_false_alarms,
    "neardup": section_neardup,
    "edges": section_edges,
    "probe_null": section_probe_null,
    "probe_power": section_probe_power,
    "probe_contam": section_probe_contam,
    "scale": section_scale,
}

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_worker":
        _scale_worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
        sys.exit(0)
    names = sys.argv[1:] or list(SECTIONS)
    for name in names:
        t0 = time.time()
        print(f"=== {name}")
        try:
            SECTIONS[name]()
        except Exception:
            traceback.print_exc()
        print(f"=== {name} done in {time.time() - t0:.1f}s")
