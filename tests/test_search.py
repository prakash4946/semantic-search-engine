import unittest

import numpy as np

from src.corpus import Document, generate_corpus, generate_queries
from src.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from src.retrieval import HashingEmbedder, HybridSearcher, tokenize

DOCS = [
    Document("d1", "Database index", "index query table schema index", "databases"),
    Document("d2", "Cooking sauce", "sauce garlic pan simmer sauce", "cooking"),
    Document("d3", "Planet orbit", "planet orbit telescope star", "astronomy"),
]


class TestRetrieval(unittest.TestCase):
    def setUp(self):
        self.searcher = HybridSearcher(DOCS)

    def test_tokenize_lowercases_and_drops_stopwords(self):
        self.assertEqual(tokenize("The Index, and the QUERY!"), ["index", "query"])

    def test_tfidf_ranks_matching_doc_first(self):
        top = self.searcher.search("database index query", k=1, mode="tfidf")
        self.assertEqual(top[0][0].doc_id, "d1")

    def test_hashing_embedding_is_deterministic_unit_vector(self):
        emb = HashingEmbedder(64)
        a, b = emb.embed("index query"), emb.embed("index query")
        self.assertTrue(np.allclose(a, b))
        self.assertAlmostEqual(float(np.linalg.norm(a)), 1.0, places=6)

    def test_hybrid_alpha_validation(self):
        with self.assertRaises(ValueError):
            HybridSearcher(DOCS, alpha=1.5)

    def test_rerank_promotes_title_overlap(self):
        cands = [(DOCS[1], 0.50), (DOCS[0], 0.49)]
        ranked = self.searcher.rerank("database index", cands, k=2)
        self.assertEqual(ranked[0][0].doc_id, "d1")

    def test_corpus_and_queries_deterministic(self):
        docs1, docs2 = generate_corpus(5, seed=1), generate_corpus(5, seed=1)
        self.assertEqual([d.doc_id for d in docs1], [d.doc_id for d in docs2])
        queries = generate_queries(docs1)
        self.assertEqual(len(queries), 24)
        self.assertTrue(all(q.judgements for q in queries))


class TestMetrics(unittest.TestCase):
    def test_perfect_ranking_ndcg_is_one(self):
        self.assertAlmostEqual(ndcg_at_k(["a", "b"], {"a": 2, "b": 1}), 1.0)

    def test_reversed_ranking_ndcg_below_one(self):
        self.assertLess(ndcg_at_k(["b", "a"], {"a": 2, "b": 1}), 1.0)

    def test_mrr_and_recall(self):
        judgements = {"a": 1, "b": 1, "c": 0}
        self.assertAlmostEqual(reciprocal_rank(["c", "a"], judgements), 0.5)
        self.assertAlmostEqual(recall_at_k(["a", "c"], judgements, k=2), 0.5)
        self.assertEqual(reciprocal_rank(["c"], judgements), 0.0)




class TestSecurityHardening(unittest.TestCase):
    def test_empty_corpus_clean_error(self):
        with self.assertRaises(ValueError):
            HybridSearcher([])

    def test_dim_mode_k_pool_validation(self):
        for bad in [0, -1, 8193, 1.5, True]:
            with self.assertRaises(ValueError, msg=repr(bad)):
                HashingEmbedder(bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                HybridSearcher(DOCS, dim=bad)
        searcher = HybridSearcher(DOCS)
        with self.assertRaises(ValueError):
            searcher.search("index", mode="bogus")
        for bad_k in [0, -1, 1001, 1.5, True]:
            with self.assertRaises(ValueError, msg=repr(bad_k)):
                searcher.search("index", k=bad_k)
            with self.assertRaises(ValueError, msg=repr(bad_k)):
                searcher.search_reranked("index", k=2, pool=bad_k)
        with self.assertRaises(ValueError):
            searcher.search_reranked("index", k=5, pool=2)

    def test_ingestion_and_query_caps(self):
        big = Document("big", "t", "x" * 200_001, "topic")
        with self.assertRaises(ValueError):
            HybridSearcher([big])
        with self.assertRaises(ValueError):
            HybridSearcher(DOCS).search("x" * 10_001)
        with self.assertRaises(ValueError):
            HybridSearcher(DOCS, alpha=float("nan"))


if __name__ == "__main__":
    unittest.main()
