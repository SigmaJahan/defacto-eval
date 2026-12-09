# GSM8K train/test overlap

We ran three DeFacto leakage tests on the questions in the GSM8K train and
test splits. The run needs no GPU and no model. The run takes about two minutes on
a laptop CPU.

## Why GSM8K

GSM8K (Cobbe et al., 2021) is a set of grade-school math word problems with
7,473 train questions and 1,319 test questions. The set is small enough for the
exact pairwise near-duplicate scan. Human writers produced the problems, and
some problems share a template with different names and numbers. A template
used on both sides of the split would appear as n-gram overlap between a test
question and a train question. We did not find a published count of train/test
duplicates for GSM8K, so we treated the amount of overlap as an open question.

## Setup

- The data is `train.jsonl` and `test.jsonl` from
  [openai/grade-school-math](https://github.com/openai/grade-school-math) at
  commit `3101c7d`, MIT license. The script verifies the SHA-256 hash of each
  file.
- We used the `question` field only and left the answers out. We lowercased
  each question and collapsed its whitespace. DeFacto then normalizes the
  text (NFKC, case folding, punctuation and zero-width characters removed)
  before matching.
- Containment uses word 8-grams and word 13-grams. The 13-gram length follows
  the GPT-3 contamination analysis (Brown et al., 2020).
- The near-duplicate scan uses word 8-grams and a Jaccard threshold of 0.8. It
  compares every pair among all 8,792 questions, with train and test pooled.
- The identity probe compares a random sample of 1,319 train questions (seed 0)
  with all 1,319 test questions. The probe uses word 3-grams, 256 hashed features, 20
  percent of items held out, 1,000 permutations, and 1,000 bootstrap
  resamples.

## Results

### N-gram containment

For each test question, containment is the largest share of its n-grams found
in any single train question.

| n | Mean max containment | Max | Test items with any overlap | Test items at 0.5 or more | Test items at 0.8 or more |
|---|---|---|---|---|---|
| 8 | 0.0032 | 0.667 | 77 | 1 | 0 |
| 13 | 0.0007 | 0.538 | 3 | 1 | 0 |

At n = 13, 3 of the 1,319 test questions share any 13-gram with a train
question. No test question reaches 0.8 containment at either length.

The test question with the highest 13-gram containment (0.538) shares its
sentence frame with a train question. The vehicle and the numbers differ.

- Test 602 reads "a plane travels 1200 miles in 3 hours. at the same rate, how many
  additional hours would it take to travel an additional 2000 miles?"
- Train 1314 reads "a train travels 270 miles in 3 hours. at the same rate, how many
  additional hours would it take to travel an additional 180 miles?"

The second-highest (0.295) repeats a five-sentence template with a different
name and different numbers. Test 632 and train 20 both describe a person buying
snowflake, truck, and rose stamps at the post office. The changed numbers
break most 13-grams, so this template match scores lower than the first pair.

### Near duplicates

| Pair type | Pairs | Of which Jaccard = 1.0 |
|---|---|---|
| Within train | 1 | 0 |
| Within test | 0 | 0 |
| Across split | 0 | 0 |

The one pair at Jaccard 0.8 or above lies inside the train split. Train 2483
and train 6691 have Jaccard 0.920 and differ only in the name ("josie" and
"amanda"). No pair crosses the split.

### Identity probe

The probe asks whether a ridge classifier on hashed n-gram features can tell a
train question from a test question on questions it did not fit.

| Metric | Value |
|---|---|
| Balanced accuracy, held-out | 0.522 |
| 95% CI (cluster bootstrap, BCa) | 0.487 to 0.592 |
| Chance (1/K) | 0.500 |
| Permutation null mean | 0.499 |
| Permutation p-value | 0.140 |
| Probe train / test items | 2,110 / 528 |
| Verdict | `no_group_identity_signal` |

The held-out balanced accuracy is 0.522 against a chance level of 0.500. The
permutation p-value is 0.140, and the 95 percent interval includes chance.

## What these numbers cover

With these settings, we found no test question that is a verbatim copy of a
train question. At the default copy level of 0.6, the 13-gram match score
(the larger of token coverage and aligned coverage) flags 3 test questions,
602, 632 and 824, and the report rates the split medium. All three reuse a
train problem with new names and numbers.

These tests have limits.

- N-gram tests measure word-for-word overlap. A test question that reuses a
  train template with new numbers can score low on raw containment, as the
  stamps pair does at 0.295. Aligned coverage raises its match score to 0.80.
  A paraphrase scores near zero.
- The tests compare the two GSM8K splits with each other. They say nothing
  about whether a given model saw GSM8K test questions during pretraining.
- The probe result means this ridge probe, at this sample size, separated the
  splits no better than chance. Other features or a larger sample might
  separate them.

## Reproduce

From a clone of the repository:

```bash
pip install -e .
python examples/gsm8k_overlap.py
```

The first run downloads about 4.9 MB into `~/.cache/defacto/gsm8k`. Pass
`--data-dir` to use another folder. The seeds are fixed, so the numbers above
reproduce exactly.

## References

- Cobbe et al. 2021. Training Verifiers to Solve Math Word Problems.
  arXiv:2110.14168.
- Brown et al. 2020. Language Models are Few-Shot Learners. arXiv:2005.14165.
