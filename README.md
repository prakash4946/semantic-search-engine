# semantic-search-engine

Hybrid document retrieval: TF-IDF lexical search blended with signed
hashing embeddings, plus a cross-feature reranker, evaluated with
NDCG@k / MRR / recall@k.

## Problem

Keyword search misses vocabulary variation; pure dense retrieval can miss
exact terms (IDs, names, jargon). Production search usually blends both and
reranks a candidate pool with per-pair features. This project implements
that pipeline end to end and measures each stage.

## Approach

- **Corpus (synthetic, seeded):** 120 documents across 6 topics with
  distinctive vocabularies (one term, "latency", is deliberately shared by
  two topics). 24 queries; relevance grades are assigned by a construction
  rule (grade 2 = same topic + >=2 shared query terms, grade 1 = same topic),
  **not** by human judges.
- **TF-IDF:** sublinear TF, smoothed IDF, cosine similarity (`src/retrieval.py`).
- **Hashing embedding:** unigrams + bigrams hashed (MD5, signed) into a
  256-dim unit vector. This is *not* a learned semantic model — it captures
  token overlap in a compressed space. A trained encoder would slot in at
  the same `embed(text) -> unit vector` interface.
- **Hybrid:** `0.6 * tfidf + 0.4 * max(hashing_cosine, 0)`.
- **Reranker:** top-30 pool rescored with query-term coverage, title
  overlap, and exact-phrase features.
- **Metrics:** NDCG@10, MRR, recall@10 (`src/metrics.py`).

## How to run

```bash
pip install -r requirements.txt   # numpy only
python3 demo.py                   # writes results.json
python3 -m unittest discover -s tests -v
```

## Actual results (from `python3 demo.py`, see `results.json`)

| system | NDCG@10 | MRR | recall@10 |
|---|---|---|---|
| tfidf | 0.9171 | 1.0000 | 0.5000 |
| hashing | 0.8708 | 1.0000 | 0.4792 |
| hybrid | 0.9183 | 1.0000 | 0.5000 |
| hybrid+rerank | **0.9218** | 1.0000 | 0.5000 |

Recall@10 is capped at 0.5 by construction (20 relevant docs per query,
k=10), and MRR saturates because topic vocabularies barely overlap — both
are artefacts of the synthetic corpus, reported as-is. The meaningful
signal is the NDCG ordering: hashing alone is weakest (collisions, no IDF),
the blend edges out TF-IDF, and reranking gives a further small gain.

## Limitations

- Synthetic corpus and rule-based judgements: absolute numbers do not
  transfer to real collections; only the relative stage comparison is
  informative.
- Hashing embeddings have no synonym/generalisation ability; a real system
  needs a trained encoder (and ANN indexing at scale — here search is exact
  brute force over 120 docs).
- Reranker weights are hand-set, not learned from click/judgement data.
