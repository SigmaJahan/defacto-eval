# Case study: contamination recovery

This page shows DeFacto detecting a known, injected amount of benchmark
contamination. The experiment is controlled and reproducible, and it makes no claim about
any production system.

## Method

We build a synthetic corpus. Documents come from several sources, each with its
own disjoint vocabulary. A test set is assembled from two kinds of item:

- Uncontaminated items drawn from sources the training set never saw.
- Contaminated items that are near-copies of training documents, with one word
  replaced.

We vary the share of contaminated items from 0 to 100 percent and run DeFacto's
n-gram containment on each level. If the metric works, the mean containment and
the count of flagged items should track the injected share.

## Results

Run with `python examples/contamination_recovery.py`.

| Injected share | Mean containment | Items with containment 0.8 or more |
|---|---|---|
| 0% | 0.000 | 0 |
| 25% | 0.220 | 50 |
| 50% | 0.439 | 100 |
| 75% | 0.657 | 150 |
| 100% | 0.875 | 200 |

The metric tracks the injected share closely. At 25 percent injection, 50 of 200
items reach containment 0.8. At 100 percent, all 200 do. The uncontaminated baseline stays
at zero.

## Identity probe

The second half of the script runs the held-out identity probe on documents from
two sources with disjoint vocabularies. Clusters are split into probe-train and
probe-test, a ridge probe fits on train, and it is scored on test.

| Metric | Value |
|---|---|
| Balanced accuracy, held-out | 0.933 |
| Chance (1/K) | 0.500 |
| Permutation p-value | 0.005 |
| Verdict | strong_group_identity_signal |

The probe predicts source identity at 0.933 on documents it never trained on,
against a 0.500 chance baseline. The permutation test, which shuffles group
labels and refits, puts the result at p = 0.005, the smallest value 200 permutations can give.

## What this shows and what it does not

Mean containment and the count of items at 0.8 both rise in step with the
injected share. That result is consistent with a correct implementation on easy
synthetic data.

The experiment does not show real-world recall, because the corpus is synthetic and
the contamination is verbatim near-copy. Semantic leakage, where a test example
is a paraphrase of a train item, is not captured by n-gram containment.
`contamination_test` accepts sentence embeddings for that case.

## Reproduce

```bash
pip install "defacto-eval[all]"
python examples/contamination_recovery.py
```

The script is deterministic. Its random seeds are fixed, so the numbers above
reproduce exactly.
