"""Measure retrieval quality and, optionally, answer quality.

Retrieval: hit rate@k and mean reciprocal rank (MRR), based on the expected page.
Answers:   keyword coverage and cosine similarity to a reference answer.
"""
import json
import re
from pathlib import Path


def load_questions(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def reciprocal_rank(passages: list[dict], source: str, page: int) -> float:
    for rank, passage in enumerate(passages, start=1):
        if passage["source"] == source and passage["page"] == page:
            return 1.0 / rank
    return 0.0


def keyword_coverage(answer: str, keywords: list[str]) -> float:
    """Fraction of keywords present in the answer as whole words or phrases."""
    if not keywords:
        return 0.0
    text = answer.lower()
    found = [k for k in keywords if re.search(rf"(?<!\w){re.escape(k.lower())}(?!\w)", text)]
    return len(found) / len(keywords)


def evaluate(retriever, questions: list[dict], k: int = 3, answer_fn=None) -> tuple[dict, list[dict]]:
    """Return (summary, per-question rows). Pass answer_fn to also score answers."""
    if not questions:
        raise ValueError("No evaluation questions")
    rows = []
    for item in questions:
        passages = retriever.retrieve(item["question"], k)
        rr = reciprocal_rank(passages, item["source"], item["page"])
        row = {"question": item["question"], "hit": int(rr > 0), "reciprocal_rank": rr}
        if answer_fn:
            answer = answer_fn(item["question"], passages)
            vectors = retriever.embedder.encode([answer, item["reference_answer"]])
            row["keyword_coverage"] = keyword_coverage(answer, item["keywords"])
            row["answer_similarity"] = float(vectors[0] @ vectors[1])
            row["answer"] = answer
        rows.append(row)

    def mean(key):
        return sum(r[key] for r in rows) / len(rows)

    summary = {f"hit_rate@{k}": mean("hit"), "mrr": mean("reciprocal_rank")}
    if answer_fn:
        summary["keyword_coverage"] = mean("keyword_coverage")
        summary["answer_similarity"] = mean("answer_similarity")
    return summary, rows
