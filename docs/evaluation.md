# Evaluation

> All results are for answers from documents (`mode: documents`). Answers from general knowledge
> and follow-up questions were added later and have not been evaluated.

Does caching and routing between a small and a large model save money without hurting the
answers? This study measures it on public data with real questions, and changed the design
in several places.

The study used **local models** (Qwen3 through Ollama) because it needs thousands of calls
and token probabilities. The application now uses larger models hosted by Groq; a smaller
comparison with those [follows](#hosted-models-on-groq). The benchmarks of [retrieval](#retrieval),
the [embedding model](#choice-of-the-embedding-model) and the
[pipeline's overhead](#overhead-of-the-pipeline) cover the current application and need no
language model.

**Findings from the local models**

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

**Finding from the retrieval benchmark**

5. **Embeddings alone miss passages that keywords find.** Hybrid search puts the right passage
   first for 76% of questions instead of 64%. It is now the default.

## Setup

| | |
|---|---|
| Routing data | SQuAD 2.0 dev: 500 questions, 320 answerable and 180 not, from 16 articles |
| Cache data | 2,000 Quora question pairs, 300 PAWS pairs |
| Models | `qwen3:0.6b`, `qwen3:1.7b` (small), `qwen3:4b-instruct` (large), `qwen3-embedding:0.6b` |
| Hardware | Laptop, RTX 3050 with 4 GB |
| Prices | Illustrative: the large model costs 4 times as much per token |

All 16 articles form one knowledge base, so retrieval has to find the right passage first. The
study used embedding search only; hybrid search came later.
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

## Retrieval

A model cannot answer from a passage it never receives. This benchmark asks whether the
passage with the answer is among those retrieved, for the 320 answerable SQuAD questions over
1,525 passages. It calls no language model, so anyone can repeat it for free.

![Retrieval](figures/retrieval.png)

| Method | Ranked first | In the top 5 | 95% interval (top 5) | MRR |
|---|---:|---:|---:|---:|
| Embeddings, chunks of 200 characters | 60.6% | 80.6% | 76 to 85% | 0.69 |
| Embeddings, chunks of 800 | 62.8% | 86.2% | 82 to 90% | 0.72 |
| Embeddings, chunks of 400 | 63.7% | 88.1% | 84 to 92% | 0.74 |
| Embeddings, 400, without the instruction | 63.1% | 89.4% | 86 to 92% | 0.74 |
| `qwen3-embedding:0.6b`, 400 | 64.4% | 89.4% | 86 to 92% | 0.74 |
| Keywords (BM25), 400, exact words | 71.9% | 88.8% | 85 to 92% | 0.79 |
| Keywords (BM25), 400, word stems | 73.1% | 90.3% | 87 to 93% | 0.80 |
| **Hybrid, as built into the application** | **76.2%** | **91.2%** | **88 to 94%** | **0.83** |

MRR (mean reciprocal rank) is 1 if the right passage always comes first, and lower the further
down it is. A passage counts if it comes from the right article and contains the answer.

- **The application searched by embeddings only. This result changed that.** Keyword search is a
  strong baseline, and the two make different mistakes. Combining them puts the right passage
  first 12 points more often (95% interval 9 to 17) and into the top five 3.1 points more
  often (0.6 to 5.9).
- **How they are combined:** by reciprocal rank fusion, which adds up 1 / (60 + rank). 60 is the
  usual constant and was not tuned here.
- **Filler words are ignored and words reduced to their stem.** This hardly matters on SQuAD, but
  without it the application failed on "From what amount do I need a receipt?": "receipt" did not
  match "Receipts", and "from" and "what" decided the ranking. Of the 55 policy questions with a
  known source, hybrid search now finds the document for all, embeddings alone for 54.
- **SQuAD favours keywords.** Its authors wrote each question while looking at the passage and
  reused its words. Expect a smaller gain when people phrase questions freely.
- **Chunks of 400 characters** are clearly better than 200. The lead over 800 is within the
  uncertainty, but 800 would double the text that every question pays for. The instruction that
  `bge-small` expects before a question makes no measurable difference here.
- **Better retrieval was not tested end to end.** The answers in the routing study come from
  embedding search. Whether they improve with hybrid search needs new model calls.

### When to decline without a model

If no passage is similar enough, the application declines at no cost. Shown is how many of the
500 questions that affects:

| Floor | Answerable questions declined | Unanswerable questions declined |
|---|---:|---:|
| 0.50 | 0.0% | 0.0% |
| **0.55** | **0.6%** | **0.6%** |
| 0.60 | 1.9% | 5.6% |
| 0.65 | 7.5% | 22.8% |
| 0.70 | 22.8% | 50.0% |

The default of 0.55 loses almost no answerable question, but it also catches almost none of the
unanswerable ones here: SQuAD's are written to look answerable. A higher floor would reject
too many good questions. The floor only stops questions about something else entirely, and the
model has to recognise the rest.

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

## Overhead of the pipeline

The language models are replaced by instant fakes here, so this is the time the application
itself needs. Hits repeat one question word for word; every miss is a new question that has to be
embedded. Sample documents, SQLite and embedded Qdrant on a laptop CPU:

| Request | Clients | Median | 95th percentile | Requests per second |
|---|---:|---:|---:|---:|
| Cache hit | 1 | 6 ms | 7 ms | 171 |
| Cache miss | 1 | 28 ms | 33 ms | 35 |
| Cache hit | 8 | 23 ms | 151 ms | 187 |
| Cache miss | 8 | 103 ms | 164 ms | 72 |

Next to a model call of about 350 ms, a cache miss adds little. The embedded Qdrant compares
every passage, so its time grows with the collection: with 1,525 passages, retrieval takes
150 ms, against 47 ms with embeddings only. Use a Qdrant server for collections of that size; it
has an index for both searches. That setup was not measured.

## Hosted models on Groq

The application's defaults are `openai/gpt-oss-20b` (small) and `openai/gpt-oss-120b` (large),
with `bge-small-en-v1.5` for embeddings. Groq's free tier allows 100 requests per model and
day, so this comparison uses only the 65 policy questions and not SQuAD. 41 of the questions
had been used to adjust the routing rules. It was measured before hybrid search was added.

| Strategy | Correct | Cost |
|---|---|---|
| Always small | 62 of 65 (95%) | 49% |
| **Routing (default)** | **63 of 65 (97%)** | **73%** |
| Always large | 63 of 65 (97%) | 100% |

Prices are Groq's list prices in December 2026. The median answer took 0.35 s with either model.

- **The three strategies are equally good here.** One question is not a difference. These
  questions are too easy to separate the two models, so they cannot show what routing is worth.
- **Routing has less to gain than in the local study.** The large model costs only twice as
  much as the small one, so an escalated question costs about 1.5 times a direct large answer.
  For documents this simple, always using the small model would be the better choice.
- **The trained verifier does not run**, because Groq returns no token probabilities. An
  answer escalates if it was cut off, says that nothing was found or is not supported by the
  sources. That happened to 4 of 46 small answers, all of them questions without an answer.
- **Harder questions separate the models more.** In a trial with 15 SQuAD questions the small
  model got 10 right and the large one 12. That is far too few to conclude anything (the 95%
  intervals are 42 to 85% and 55 to 93%), but it shows where to continue.
- **Not measured:** SQuAD at a useful size, the 20B model as a judge of cache matches, and a load
  test. They need more requests than the free tier allows in a day. SQuAD questions can be
  collected over several days, see [Reproduce](#reproduce).

The answers are in [results_groq.json](results_groq.json).

### Choice of the embedding model

Groq has no embedding models, so a small one runs inside the application. This compares it with
the one from the study on 2,000 Quora and 1,000 PAWS pairs, by average precision with 95%
intervals. The last two columns are cache matches after the intent guard and before a model
confirms them.

| Model | Quora | PAWS | Duplicates found (Quora, 0.90) | False hits |
|---|---|---|---:|---:|
| **`bge-small-en-v1.5`** (default) | 0.79 (0.76 to 0.82) | 0.62 (0.57 to 0.66) | 54% | 100 |
| `qwen3-embedding:0.6b` (study) | 0.78 (0.75 to 0.82) | 0.71 (0.67 to 0.74) | 42% | 72 |

![Embedding models for the cache](figures/cache_embeddings.png)

- **On real questions the two are equally good.** At the same threshold `bge-small` finds more
  duplicates and makes more mistakes, but both lie on the same curve. A threshold belongs to
  one model and cannot be carried over to another.
- **`bge-small` is worse at reordered words** (PAWS). Neither model can be trusted there, which
  is why a model confirms each match.
- `bge-small` needs about 8 ms per question on the CPU and no extra service.

## Limits

- Containing the reference answer is a lenient test: a rambling answer can pass, and a
  correct paraphrase can fail. It treats all models alike.
- Wikipedia questions are not support tickets. The bundled verifier was trained on them, so
  retrain it on your own questions before relying on its threshold.
- The threshold 0.25 was chosen after looking at these results, which flatters it slightly.
- Prices in the local study are illustrative, and its latency is from one laptop.

## Reproduce

```bash
pip install -r requirements-dev.txt
ollama pull qwen3:0.6b    # only used for the comparison
make study                # about an hour on a 4 GB GPU, resumable
```

`python -m evaluation.analyze` rebuilds all tables and figures in seconds from the collected
answers. The numbers are in [results.json](results.json). These commands always use the local
models, whatever `.env` says ([local_models.py](../evaluation/local_models.py)).

`python -m evaluation.benchmark` measures retrieval, embedding models and overhead in about four
minutes on a CPU, without a language model or an API key. The numbers are in
[benchmark.json](benchmark.json). The rows for `qwen3-embedding` come from the study's files and
are left out without them.

`python scripts/run_experiment.py` repeats the Groq comparison with the models from `.env`. Add
`--squad 200` for the first 200 SQuAD questions. Every answer is saved, so if a daily limit is
reached, the same command continues the next day. It prints 95% intervals.

Datasets: [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) (CC BY-SA 4.0),
[Quora Question Pairs](https://huggingface.co/datasets/nyu-mll/glue) through GLUE,
[PAWS](https://huggingface.co/datasets/google-research-datasets/paws). They are downloaded
on demand and not redistributed here.
