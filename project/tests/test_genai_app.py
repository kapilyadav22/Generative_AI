import json

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
    before_model,
    wrap_tool_call,
)
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from genai_app.agent import build_rag_agent
from genai_app.evaluation import hit_rate_at_k, mean_reciprocal_rank, run_retrieval_benchmark
from genai_app.ingestion import load_and_split_documents
from genai_app.retriever import HybridRRFRetriever, LocalHashEmbeddings


class _ToolFakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def test_ingestion_preserves_metadata():
    chunks = load_and_split_documents(chunk_size=400, chunk_overlap=50)
    assert len(chunks) > 0
    for chunk in chunks:
        assert "filename" in chunk.metadata
        assert "source" in chunk.metadata
        assert "chunk_id" in chunk.metadata
        assert chunk.page_content.strip()


def test_hybrid_rrf_retriever_ranks_relevant_documents():
    chunks = load_and_split_documents()
    retriever = HybridRRFRetriever(documents=chunks, embeddings=LocalHashEmbeddings(), k=2)

    docs = retriever.invoke("world must be made safe for democracy")
    assert len(docs) == 2
    assert any(d.metadata.get("filename") == "speech.txt" for d in docs)

    md_docs = retriever.invoke("LangChain modular abstractions document loaders")
    assert any(d.metadata.get("filename") == "sample_docs.md" for d in md_docs)


def test_retrieval_benchmark_and_metrics():
    assert hit_rate_at_k(["a.txt", "b.txt"], {"b.txt"}, k=2) == 1.0
    assert hit_rate_at_k(["a.txt", "b.txt"], {"c.txt"}, k=2) == 0.0
    assert mean_reciprocal_rank([["a", "b"], ["c", "b"]], [{"b"}, {"c"}]) == 0.75

    report = run_retrieval_benchmark(k=3)
    assert report["num_chunks"] > 0
    assert report["hit_rate"] == 1.0
    assert report["mrr"] > 0.8


def test_build_rag_agent_offline_demo_multi_turn_and_middleware():
    agent, _, audit_log = build_rag_agent(offline_demo=True)
    cfg = {"configurable": {"thread_id": "pytest-thread-1"}}

    res1 = agent.invoke(
        {"messages": [{"role": "user", "content": "What does the speech say about democracy?"}]},
        config=cfg,
    )
    assert "democracy" in res1["messages"][-1].text.lower()
    assert len(audit_log) >= 2  # initial model call + post-tool synthesis call

    res2 = agent.invoke(
        {"messages": [{"role": "user", "content": "Summarize our previous turn."}]},
        config=cfg,
    )
    assert "Offline Demo Mode" in res2["messages"][-1].text


def test_langchain_v1_middleware_hooks_and_hitl():
    hook_events = []

    @tool
    def delete_item(item_id: int) -> str:
        """Delete item by ID."""
        return f"deleted:{item_id}"

    @before_model
    def track_before(state, runtime):
        hook_events.append("before_model")
        return None

    @wrap_tool_call
    def track_tool(request, handler):
        hook_events.append(f"tool:{request.tool_call['name']}")
        return handler(request)

    model = _ToolFakeModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "delete_item",
                            "args": {"item_id": 42},
                            "id": "call_42",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Item 42 deleted."),
            ]
        )
    )

    agent = create_agent(
        model=model,
        tools=[delete_item],
        checkpointer=InMemorySaver(),
        middleware=[
            track_before,
            track_tool,
            ModelCallLimitMiddleware(run_limit=5),
            ToolCallLimitMiddleware(tool_name="delete_item", run_limit=2),
            HumanInTheLoopMiddleware(interrupt_on={"delete_item": True}),
        ],
    )

    cfg = {"configurable": {"thread_id": "hitl-test"}}
    paused = agent.invoke(
        {"messages": [{"role": "user", "content": "Delete item 42"}]}, config=cfg
    )
    assert "__interrupt__" in paused

    resumed = agent.invoke(
        Command(resume={"decisions": [{"type": "approve"}]}), config=cfg
    )
    assert resumed["messages"][-1].text == "Item 42 deleted."
    assert "before_model" in hook_events
    assert "tool:delete_item" in hook_events


def test_utils_retry_and_batch_helpers():
    import sys

    sys.path.insert(0, "generativeai")
    from utils import batch_add_documents, call_with_retry, get_text

    assert get_text([{"type": "text", "text": "hello"}]) == "hello"

    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return "ok"

    assert call_with_retry(flaky, max_retries=2, base_delay=0.01) == "ok"

    class FakeVectorStore:
        def __init__(self):
            self.batches = []

        def add_documents(self, docs):
            self.batches.append(len(docs))

    store = FakeVectorStore()
    total = batch_add_documents(store, list(range(5)), batch_size=2, pause_seconds=0.0)
    assert total == 5
    assert store.batches == [2, 2, 1]
    assert json.dumps({"ok": True})
