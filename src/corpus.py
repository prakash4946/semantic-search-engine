"""Synthetic corpus + relevance judgements (honestly labelled synthetic).

Six topics, each with distinctive vocabulary plus shared filler words, so
lexical and hashing-embedding retrieval have a real (if easy) signal to find.
Relevance grades: 2 = same topic and shares >=2 query terms with the doc,
1 = same topic, 0 = otherwise. This is a judgement *construction rule*, not
human labelling -- see README limitations.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

TOPICS: dict[str, list[str]] = {
    "databases": "index query transaction schema table join normalization replication sharding latency storage".split(),
    "cooking": "recipe sauce simmer garlic oven flavour ingredient bake seasoning pan".split(),
    "astronomy": "telescope orbit planet star galaxy nebula eclipse comet gravity asteroid".split(),
    "finance": "portfolio dividend equity bond yield inflation asset capital risk market".split(),
    "gardening": "soil seed prune compost sunlight watering harvest mulch perennial flower".split(),
    "networking": "packet router bandwidth protocol latency socket firewall throughput subnet gateway".split(),
}
FILLER = "guide introduction overview basics practical notes examples explained handbook tutorial".split()
TEMPLATES = [
    "A practical guide to {a} and {b}: how {c} affects {d} in everyday work.",
    "Understanding {a}: the role of {b}, {c}, and careful {d}.",
    "Notes on {a} and {b}, with examples of {c} and common {d} mistakes.",
    "How {a} interacts with {b} when {c} and {d} are configured well.",
]


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    topic: str


@dataclass(frozen=True)
class Query:
    query_id: str
    text: str
    topic: str
    judgements: dict[str, int]  # doc_id -> grade 0/1/2 (only grade>0 stored)


def generate_corpus(docs_per_topic: int = 20, seed: int = 42) -> list[Document]:
    rng = random.Random(seed)
    docs: list[Document] = []
    for topic, vocab in TOPICS.items():
        for i in range(docs_per_topic):
            a, b, c, d = rng.sample(vocab, 4)
            body = " ".join(
                rng.choice(TEMPLATES).format(a=rng.choice(vocab), b=rng.choice(vocab),
                                             c=rng.choice(vocab), d=rng.choice(vocab))
                for _ in range(3))
            filler = " ".join(rng.choices(FILLER, k=4))
            docs.append(Document(
                doc_id=f"{topic}-{i:02d}",
                title=f"{a.title()} and {b} in {topic}",
                text=f"{body} {filler}. Keywords: {a} {b} {c} {d}.",
                topic=topic))
    rng.shuffle(docs)
    return docs


def generate_queries(docs: list[Document], seed: int = 7) -> list[Query]:
    """Four queries per topic, built from topic vocabulary."""
    rng = random.Random(seed)
    queries: list[Query] = []
    for topic, vocab in TOPICS.items():
        for qi in range(4):
            terms = rng.sample(vocab, 3)
            text = " ".join(terms)
            judgements: dict[str, int] = {}
            for doc in docs:
                if doc.topic != topic:
                    continue
                overlap = len(set(terms) & set(doc.text.lower().split()))
                # strip punctuation effect: keywords line guarantees some overlap
                overlap = max(overlap, len(set(terms) & set(doc.title.lower().split())))
                judgements[doc.doc_id] = 2 if overlap >= 2 else 1
            queries.append(Query(f"q-{topic}-{qi}", text, topic, judgements))
    return queries
