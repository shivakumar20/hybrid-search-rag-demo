# Hybrid Search for RAG: Does It Always Beat Vector Search?

A small, runnable experiment comparing **semantic (vector) search**, **keyword
(BM25) search**, and a **hybrid** of the two merged with **Reciprocal Rank
Fusion (RRF)**.

**Result: hybrid won on this data.** The test has 160 short documents, many with
look-alike codes, and 30 questions.

| | Vector | BM25 | Hybrid |
|---|---|---|---|
| Right document ranked first (out of 30) | 20 | 24 | **26** |

[See why](#what-i-learned).

![Hybrid search](assets/01_hybrid_search.png)

## The idea behind hybrid search

Embedding models are great at *meaning*, but they can struggle with product
codes, error codes, acronyms and exact names. For example, when asked for
`PRJ-1051 status` in this experiment, vector search put `PRJ-1071`, a different
project with a very similar code, first. The right one came 8th.

![When vector search fails](assets/02_when_vector_fails.png)

BM25 has the opposite problem: it matches words, so *"How do I authenticate?"*
misses the right document, which says *"sign in"* and *"password"*.

![Vector vs BM25](assets/03_vector_vs_bm25.png)

## How it works: run both, then fuse the rankings

![Pipeline](assets/04_pipeline_rrf.png)

**Reciprocal Rank Fusion** uses only each document's *rank* in each list:

```
score(doc) = w_vector / (k + rank_vector) + w_bm25 / (k + rank_bm25)      k = 60
```

Ranks are used rather than raw scores because cosine similarity (0 to 1) and
BM25 (0 to 20+) are on different scales. A document that is decent in *both*
lists rises above one that is great in only one.

## The dataset

A made-up company knowledge base of **160 short documents**
(`data/documents.json`). Most of them differ mainly by code, which makes them
easy to mix up:

| Documents | Number | Example |
|---|---|---|
| General company documents | 22 | Leave policy, VPN setup, invoice approvals |
| Blenders | 58 | `SKU-7422W`, `SKU-7422X`, `SKU-7442X` |
| Errors | 40 | `ERR-5010` to `ERR-5049` |
| Projects | 40 | `PRJ-1043` to `PRJ-1082` |

`data/queries.json` has **30 labelled queries**, 10 of each type:

* **keyword**: little more than a code (`PRJ-1050 status`, `ERR-5013`)
* **semantic**: reworded questions with no code ("How do I get paid back for a work trip?" → expense reimbursement)
* **mixed**: a normal question that contains a code ("How much liquid fits in the SKU-7274Y?")

`make_data.py` builds both files. It starts from the 22 general documents in
`data/base_documents.json` and adds the other 138. The codes asked about are
picked at random, and the questions were written before running any search on
them.

## Run it

With [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.13
uv pip install -r requirements.txt

# 1. See the three retrievers side by side for any query
uv run hybrid_search.py "PRJ-1051 status"
uv run hybrid_search.py "How do I authenticate?"

# 2. Test all 30 questions and save the chart
uv run experiment.py
uv run experiment.py --details   # adds Recall@3, MRR and the weight sweep

# 3. Same idea in "3 lines" with LangChain's EnsembleRetriever
uv run langchain_version.py "E_CONN_REFUSED"
```

The first run downloads `all-MiniLM-L6-v2` (about 90 MB).

The data files are already included. To build them again (you get exactly the
same files), run `uv run make_data.py`.

### Metrics

* **Hit@1**: was the correct doc ranked first?
* **Recall@3**: was it in the top 3 (what the LLM would actually see)?
* **MRR**: mean of 1/rank (1.0 = always first)

## Results

![Results](results/hybrid_results.png)

| Method | Right doc ranked 1st | Hit@1 | Recall@3 | MRR |
|---|---|---|---|---|
| **Hybrid (RRF, 0.5 / 0.5)** | **26 of 30** | **0.87** | **0.93** | **0.911** |
| BM25 | 24 of 30 | 0.80 | 0.87 | 0.828 |
| Vector | 20 of 30 | 0.67 | 0.80 | 0.755 |

Right document ranked first, by type of question (10 each):

| Type | Vector | BM25 | Hybrid |
|---|---|---|---|
| Code only (`PRJ-1050 status`) | 4 | **10** | 9 |
| Reworded, no code ("How do I authenticate?") | **10** | 4 | 8 |
| Normal question with a code | 6 | **10** | 9 |

Hybrid is not the best at any single type. It wins overall because it is good at
all three. Full data: [`results/summary.csv`](results/summary.csv) and
[`results/per_query.csv`](results/per_query.csv).

### The problem I found and fixed

My first version of hybrid search ranked the right document for *"How do I
authenticate?"* only **17th**, although vector search had it 1st.

The only word BM25 matched anywhere was "how", in the network setup guide. The
other 159 documents tied on a score of 0, and tie-breaking happened to put the
right one last. RRF only sees ranks, so it treated that arbitrary 160th place as
real evidence.

The fix has two parts:

1. **Ignore filler words** such as "how", "my" and "is", using scikit-learn's
   standard English list.
2. **Drop documents with no matching words**, instead of ranking them randomly.

| Right doc ranked 1st (out of 30) | Before | After |
|---|---|---|
| Vector | 20 | 20 |
| BM25 | 20 | 24 |
| Hybrid | 21 | 26 |

### What I learned

* **Each search has its own blind spot.** Vector search got every reworded question
  right but mixed up similar codes. BM25 got every code right but only 4 of the 10
  reworded questions.
* **Hybrid covers both.** For "How much liquid fits in the SKU-7274Y?", vector
  search ranked the right document 5th and hybrid ranked it 1st.
* **A bad keyword ranking can drag down a good vector ranking.** Cleaning up the
  BM25 step improved hybrid without touching the fusion formula.
* **Hybrid still missed four questions.** In each one, a search that was right was
  outvoted by the other:

  | Query | Vector rank | BM25 rank | Hybrid rank |
  |---|---|---|---|
  | ERR-5025 | 3 | 1 | 2 |
  | Who should I contact about ERR-5048? | 15 | 1 | 4 |
  | My computer is broken, can I get a new one? | 1 | not found | 3 |
  | Do I have to take a course on privacy rules every year? | 1 | not found | 4 |

### Limitations

* The dataset is small and made up. Real company data may behave differently.
* It was designed around similar codes, and 20 of the 30 questions contain one.
  With mostly reworded questions, vector search could still win.
* I had already seen six of the 10 reworded questions while working on the fix,
  so it may help less on new ones.
* Hybrid does not always rescue a code. `SKU-7742X specifications` is not one of
  the 30 questions, but BM25 ranks the right document 1st, vector search 52nd and
  hybrid only 18th.
* The takeaway is to measure on your own data and the questions your users ask.

### Next steps

* Try this with real documents and real user questions.
* Use more keyword weight when a question contains a code, and less when it does not.

## Things to notice

* **Hybrid is a compromise.** It was not the best at any single type of question,
  but it was the best overall. It can rescue a weak retriever, but it can also
  drag down a strong one.
* **Ties in BM25.** Documents that share no words with the query all score 0, so
  their order is arbitrary. Remove them before fusing.
* **Tokenisation matters.** `\w+` keeps `E_CONN_REFUSED` as one token but
  splits `SKU-7742X` into `sku` + `7742x`. Try changing the tokenizer and
  watch the keyword results move.
* **Weights are a dial**, not a constant. Code-heavy domains (support tickets,
  logs, legal statute numbers) may want more BM25 weight. Here,
  0.2 vector / 0.8 BM25 gave the best MRR (0.919), only just ahead of equal
  weights (0.911).

![When to use hybrid](assets/05_when_to_use.png)

## Production version

![Production pipeline](assets/07_production_pipeline.png)

```python
bm25_retriever = BM25Retriever.from_documents(docs, k=3)
hybrid = EnsembleRetriever(retrievers=[vector_retriever, bm25_retriever],
                           weights=[0.5, 0.5])
```

See `langchain_version.py` for the full runnable version, which also applies the
two fixes above.

## Project structure

```
├── data/
│   ├── base_documents.json   # the 22 general documents make_data.py starts from
│   ├── documents.json        # 160-doc knowledge base
│   └── queries.json          # 30 labelled test queries
├── make_data.py              # builds documents.json and queries.json
├── hybrid_search.py          # BM25 + vector + RRF from scratch
├── experiment.py             # evaluation, weight sweep, chart
├── langchain_version.py      # same thing with EnsembleRetriever
├── assets/                   # diagrams
└── results/                  # created when you run experiment.py
```

## References

* [Implementing Hybrid Semantic + Lexical Search in RAG](https://machinelearningmastery.com/implementing-hybrid-semantic-lexical-search-in-rag/), Machine Learning Mastery
* Cormack, Clarke & Buettcher (2009), *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*
