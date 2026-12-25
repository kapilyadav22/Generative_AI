from typing import Dict, Iterable, List, Set

from pydantic import BaseModel, Field

from genai_app.ingestion import DEFAULT_DOCS_DIR, load_and_split_documents
from genai_app.retriever import HybridRRFRetriever, LocalHashEmbeddings


class RAGEvalScores(BaseModel):
    """Structured LLM-as-a-Judge evaluation rubric for RAG responses."""

    faithfulness: int = Field(ge=1, le=5, description="Is the answer strictly grounded in context?")
    answer_relevance: int = Field(ge=1, le=5, description="Does the answer address the user question?")
    context_precision: int = Field(ge=1, le=5, description="Are retrieved chunks relevant?")
    reasoning: str = Field(description="Concise justification for the rubric scores")


def hit_rate_at_k(retrieved_filenames: Iterable[str], expected_filenames: Set[str], k: int = 3) -> float:
    """Return 1.0 if at least one expected source appears in the top-k retrieved items."""
    top_k = list(retrieved_filenames)[:k]
    return 1.0 if any(name in expected_filenames for name in top_k) else 0.0


def mean_reciprocal_rank(retrieved_lists: List[List[str]], expected_sets: List[Set[str]]) -> float:
    """Compute Mean Reciprocal Rank (MRR) across a list of queries."""
    if not retrieved_lists:
        return 0.0
    rr_sum = 0.0
    for retrieved, expected in zip(retrieved_lists, expected_sets):
        for rank, item in enumerate(retrieved, start=1):
            if item in expected:
                rr_sum += 1.0 / rank
                break
    return rr_sum / len(retrieved_lists)


def run_retrieval_benchmark(docs_dir=DEFAULT_DOCS_DIR, *, k: int = 3) -> Dict[str, object]:
    """Run deterministic retrieval evaluation over the repository's documents."""
    chunks = load_and_split_documents(docs_dir)
    retriever = HybridRRFRetriever(documents=chunks, embeddings=LocalHashEmbeddings(), k=k)

    cases = [
        {
            "query": "The world must be made safe for democracy and political liberty",
            "expected": {"speech.txt"},
        },
        {
            "query": "LangChain modular abstractions document loaders markdown header",
            "expected": {"sample_docs.md"},
        },
        {
            "query": "German people sympathy neutrality and peace",
            "expected": {"speech.txt"},
        },
    ]

    retrieved_lists: List[List[str]] = []
    expected_sets: List[Set[str]] = []
    per_case = []

    for case in cases:
        docs = retriever.invoke(case["query"])
        filenames = [d.metadata.get("filename", "unknown") for d in docs]
        retrieved_lists.append(filenames)
        expected_sets.append(case["expected"])
        hit = hit_rate_at_k(filenames, case["expected"], k=k)
        per_case.append(
            {
                "query": case["query"],
                "expected": sorted(case["expected"]),
                "retrieved": filenames,
                "hit": hit,
            }
        )

    hit_rate = sum(c["hit"] for c in per_case) / len(per_case)
    mrr = mean_reciprocal_rank(retrieved_lists, expected_sets)
    return {
        "num_chunks": len(chunks),
        "k": k,
        "hit_rate": hit_rate,
        "mrr": mrr,
        "cases": per_case,
    }
