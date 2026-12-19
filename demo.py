"""Run: python3 demo.py  -> prints comparison, writes results.json."""
import json
from pathlib import Path

from src.corpus import generate_corpus, generate_queries
from src.metrics import evaluate
from src.retrieval import HybridSearcher

K = 10


def main() -> None:
    docs = generate_corpus(docs_per_topic=20, seed=42)
    queries = generate_queries(docs)
    searcher = HybridSearcher(docs, alpha=0.6, dim=256)

    systems = {}
    for mode in ("tfidf", "hashing", "hybrid"):
        rankings = {q.query_id: [d.doc_id for d, _ in searcher.search(q.text, k=K, mode=mode)]
                    for q in queries}
        systems[mode] = evaluate(rankings, queries, k=K)
    rankings = {q.query_id: [d.doc_id for d, _ in searcher.search_reranked(q.text, k=K)]
                for q in queries}
    systems["hybrid+rerank"] = evaluate(rankings, queries, k=K)

    example_q = queries[0]
    example = [{"doc_id": d.doc_id, "topic": d.topic, "score": round(s, 4),
                "grade": example_q.judgements.get(d.doc_id, 0)}
               for d, s in searcher.search_reranked(example_q.text, k=5)]

    results = {
        "data": "synthetic corpus (seeded); relevance by construction rule, not human labels",
        "n_documents": len(docs), "n_queries": len(queries), "k": K,
        "alpha_tfidf_weight": 0.6, "hashing_dim": 256,
        "systems": systems,
        "example_query": {"text": example_q.text, "topic": example_q.topic, "top5": example},
    }
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"{len(docs)} docs, {len(queries)} queries, k={K}")
    for name, m in systems.items():
        print(f"{name:16s} NDCG@{K}={m[f'ndcg@{K}']:.4f}  MRR={m['mrr']:.4f}  recall@{K}={m[f'recall@{K}']:.4f}")
    print("example:", example_q.text, "->", [e["doc_id"] for e in example])


if __name__ == "__main__":
    main()
