# Evaluation

Does caching and routing between a small and a large model save money without hurting the
answers? This study measures it on public data with real questions, and changed the design
in several places.

**Findings**

1. **The cache needs a model to check it.** Similarity alone returns the wrong question's
   answer in 19% of hits on Quora questions. Letting the large model compare the two
   questions first nearly halves the number of false hits, for less than a fifth of the
   price of an answer.
2. **A 1.7B model answers as well as a 4B model when the answer is in the documents**
   (72.2% against 72.5%). The whole gap comes from questions the documents do *not*
   answer: the small model makes something up more than half of the time.
3. **Hand-written routing rules did not work** on these questions (AUC 0.51, a coin toss).
   A classifier that looks at the small model's own confidence does better (AUC 0.67),
   but only moderately.
4. **Routing is a trade, not a free lunch.** At the default setting it costs 52% of
   always using the large model and gives up 8 points of accuracy. It gets more attractive
   the further apart the two prices are.

## Setup

| | |
|---|---|
| Routing data | SQuAD 2.0 dev: 500 questions, 320 answerable and 180 not, from 16 articles |
| Cache data | 2,000 Quora question pairs, 300 PAWS pairs |
| Models | `qwen3:0.6b`, `qwen3:1.7b` (small), `qwen3:4b-instruct` (large), `qwen3-embedding:0.6b` |
| Hardware | Laptop, RTX 3050 with 4 GB |
| Prices | Illustrative: the large model costs 4 times as much per token |

All 16 articles form one knowledge base, so retrieval has to find the right passage first.
Every question is answered once by every model. Strategies are then compared on the same
answers, which removes random variation between them.

- **Scoring**: an answer is correct if it contains one of SQuAD's reference answers after
  the official normalisation. For an unanswerable question, the model must say that it
  could not find the answer. Truncated answers count as wrong.
- **No leakage**: classifiers are scored on out-of-fold predictions with whole articles
  held out.
- **Uncertainty**: 95% intervals from 5,000 paired bootstrap samples over questions.

## Routing

![Cost against quality](figures/cost_quality.png)

With `qwen3:1.7b` as the small model:

| Strategy | Correct | 95% interval | Difference to large | Cost | Sent to large |
|---|---|---|---|---|---|
| Always small | 61.0% | 57 to 65% | -15.2 (-19.6 to -11.0) | 26% | 0% |
| Rules only | 64.6% | 60 to 69% | -11.6 (-15.4 to -7.8) | 51% | 28% |
| Verifier, threshold 0.35 | 64.4% | 60 to 69% | -11.8 (-15.6 to -8.0) | 35% | 10% |
| **Verifier, threshold 0.25** | **68.0%** | 64 to 72% | -8.2 (-11.4 to -5.0) | **52%** | 27% |
| Verifier, threshold 0.15 | 73.8% | 70 to 78% | -2.4 (-4.4 to -0.4) | 89% | 63% |
| Always large | 76.2% | 72 to 80% | | 100% | 100% |
| Oracle | 81.0% | 78 to 84% | +4.8 (+3.0 to +6.8) | 40% | 20% |

"Rules only" is the previous version of this project: keyword rules, plus escalation when
the answer looked ungrounded. For the same money, the verifier gets 3.4 points more.

The dashed line in the figure is the fair baseline: picking the model at random in some
proportion. The verifier is above it at low budgets and meets it near 70% of the cost,
because an escalated question pays for both models. Beyond that point, simply use the large
model for everything.

The oracle shows what is possible: with perfect decisions, routing would be both cheaper
*and* better than the large model alone. Decisions are the bottleneck, not the models.

### On simple company policies

The same comparison on 65 questions about the bundled sample documents, 41 of which were used
to adjust the rules: routing gets 94% right, as many as the large model, at 74% of its cost.
Rules help here, because many questions apply a figure to a policy ("a 6 hour flight"). These
questions were written for this project, so they are weaker evidence than SQuAD.

### Which signal predicts that the large model will help?

| Signal | AUC |
|---|---|
| Groundedness (word overlap with the sources) | 0.43 |
| Rules | 0.51 |
| Classifier on question and retrieval features, before answering | 0.51 |
| Lowest token probability | 0.61 |
| Mean token probability | 0.62 |
| **Verifier: all answer signals combined** | **0.67** |

Looking at the question is useless here; looking at the answer helps. A random forest was
no better than logistic regression, so more training tricks will not help much. Better
signals would.

The verifier's probabilities can be taken at face value, which is what makes the threshold
meaningful:

![Calibration](figures/calibration.png)

### Where the errors come from

| | 0.6B | 1.7B | 4B |
|---|---|---|---|
| Correct on answerable questions | 56.6% | 72.2% | 72.5% |
| Correct on unanswerable questions | 32.2% | 41.1% | 82.8% |
| Answered although there was no answer | 122 | 106 | 31 |
| Retrieval missed the passage | 33 | 34 | 33 |
| Declined although the answer was there | 26 | 11 | 33 |
| Wrong answer from the right passage | 80 | 44 | 22 |

This table is the reason the default small model changed from 0.6B to 1.7B. It also says
where to work next: recognising unanswerable questions, then retrieval.

The difference between the 1.7B and the 4B model is significant (McNemar's exact test,
p < 0.001: 100 questions only the large model got right, 24 only the small one).

### When does routing pay off?

![Price ratio](figures/price_ratio.png)

The table above assumes a price ratio of 4. With a free local small model and an expensive
hosted large one, keeping 74% accuracy costs about two thirds of always using the large
model. Below a ratio of about 3, that setting costs more than it saves.

## Semantic cache

![Cache precision](figures/cache_precision.png)

2,000 Quora pairs, 796 of them duplicates, at a similarity threshold of 0.90:

| Check | Duplicates recognised | False hits | Precision |
|---|---|---|---|
| Similarity only | 44% | 82 | 81% |
| + intent guard (numbers, negation, opposites) | 42% | 72 | 82% |
| + guard + 0.6B judge | 40% | 64 | 83% |
| **+ guard + 4B judge** | **37%** | **42** | **88%** |

PAWS is a stress test: pairs made of almost the same words, half with a different meaning
("flights from New York to Florida" against "from Florida to New York").

| Check | Same meaning recognised | False hits (of 150) | Precision |
|---|---|---|---|
| Similarity only | 93% | 126 | 52% |
| + intent guard | 93% | 125 | 53% |
| **+ guard + 4B judge** | **77%** | **29** | **80%** |

- The intent guard looked perfect on 32 pairs written for this project (0 false hits) and
  removes only 10 of 82 here. It is kept because it is free, not because it is enough.
- The 0.6B model is no use as a judge: it says yes to nearly everything.
- The judge costs 180 ms and about 95 tokens. Repeating a question word for word skips it.
- Precision is probably higher than 88%. Many remaining "false" hits look like labelling
  errors, for example "best books to learn data structures" and "best books for learning
  data structures".

A trained classifier on word overlap, names, numbers and word order was tried as a cheaper
judge. It barely improved Quora (average precision 0.81 against 0.78) and was worse than
plain similarity on PAWS, so it was dropped.

## Under load

`scripts/load_test.py` sends 300 requests from 4 parallel clients. Questions follow a Zipf
distribution (a few are very popular), as FAQ traffic tends to. There are 37 distinct ones,
starting from an empty cache:

| Route | Share | Median | 95th percentile |
|---|---|---|---|
| Cache | 78% | 14 ms | 1.5 s |
| Small model | 8% | 0.7 s | 2.7 s |
| Large model | 8% | 8.7 s | 19.2 s |
| Declined, no relevant document | 6% | 18 ms | 4.6 s |
| **All** | | **16 ms** | **7.9 s** |

3.5 requests per second, and 87% cheaper than sending everything to the large model. The hit
rate is a property of this workload, not a promise: more distinct questions mean fewer hits.
The large model is slow here because four clients queue for one laptop GPU.

## Limits

- Containing the reference answer is a lenient test: a rambling answer can pass, and a
  correct paraphrase can fail. It treats all models alike.
- Wikipedia questions are not support tickets. The bundled verifier was trained on them, so
  retrain it on your own questions before relying on its threshold.
- The threshold 0.25 was chosen after looking at these results, which flatters it slightly.
- Prices are illustrative, and latency is from one laptop.

## Reproduce

```bash
pip install -r requirements-dev.txt
ollama pull qwen3:0.6b    # only used for the comparison
make study                # about an hour on a 4 GB GPU, resumable
```

`python -m evaluation.analyze` rebuilds all tables and figures in seconds from the collected
answers. The numbers are in [results.json](results.json).

Datasets: [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) (CC BY-SA 4.0),
[Quora Question Pairs](https://huggingface.co/datasets/nyu-mll/glue) through GLUE,
[PAWS](https://huggingface.co/datasets/google-research-datasets/paws). They are downloaded
on demand and not redistributed here.
