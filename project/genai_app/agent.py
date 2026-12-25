import os
from typing import Dict, List, Optional

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, before_model
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from genai_app.ingestion import DEFAULT_DOCS_DIR, load_and_split_documents
from genai_app.retriever import HybridRRFRetriever, LocalHashEmbeddings


class OfflineDemoChatModel(GenericFakeChatModel):
    """Deterministic tool-capable chat model for offline demos and automated tests."""

    def bind_tools(self, tools, **kwargs):
        return self


def build_embeddings() -> Embeddings:
    """Use Gemini embeddings when GOOGLE_API_KEY is configured, else local hash embeddings."""
    if os.getenv("GOOGLE_API_KEY"):
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    return LocalHashEmbeddings()


def build_chat_model(offline_demo: bool = False) -> BaseChatModel:
    """Return a live Gemini chat model when configured, or an offline demo model."""
    if not offline_demo and os.getenv("GOOGLE_API_KEY"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model="gemini-3.6-flash", temperature=0, max_retries=3)

    return OfflineDemoChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "retrieve_knowledge",
                            "args": {"query": "democracy and foundations of peace"},
                            "id": "demo_call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(
                    content=(
                        "[Offline Demo Mode] Based on speech.txt, the speech states that the world "
                        "must be made safe for democracy and its peace planted upon the tested "
                        "foundations of political liberty."
                    )
                ),
                AIMessage(
                    content=(
                        "[Offline Demo Mode] In our previous turn, we retrieved excerpts from "
                        "speech.txt about democracy and political liberty."
                    )
                ),
            ]
        )
    )


def build_rag_agent(
    *,
    docs_dir=DEFAULT_DOCS_DIR,
    model: Optional[BaseChatModel] = None,
    embeddings: Optional[Embeddings] = None,
    offline_demo: bool = False,
):
    """Compile a stateful LangChain v1 agent with Hybrid RRF retrieval and guardrails."""
    chunks = load_and_split_documents(docs_dir)
    retriever = HybridRRFRetriever(
        documents=chunks,
        embeddings=embeddings or build_embeddings(),
        k=3,
    )

    @tool
    def retrieve_knowledge(query: str) -> str:
        """Retrieve relevant document excerpts with source citations for a user query."""
        docs = retriever.invoke(query)
        if not docs:
            return "No relevant documents found."
        formatted = []
        for doc in docs:
            fname = doc.metadata.get("filename", "unknown")
            page = doc.metadata.get("page")
            loc = f"{fname} (p.{page})" if page else fname
            formatted.append(f"[{loc}] {doc.page_content}")
        return "\n\n".join(formatted)

    @tool
    def calculate(expression: str) -> str:
        """Safely evaluate basic arithmetic expressions (+, -, *, /, parentheses)."""
        allowed = set("0123456789+-*/(). ")
        if not expression or any(ch not in allowed for ch in expression):
            return "Error: Unsupported characters in arithmetic expression."
        try:
            return str(eval(expression, {"__builtins__": {}}, {}))
        except Exception as exc:
            return f"Calculation error: {exc}"

    audit_log: List[Dict[str, int]] = []

    @before_model
    def record_turn_audit(state, runtime):
        audit_log.append({"message_count": len(state.get("messages", []))})
        return None

    chat_model = model or build_chat_model(offline_demo=offline_demo)

    agent = create_agent(
        model=chat_model,
        tools=[retrieve_knowledge, calculate],
        system_prompt=(
            "You are a grounded GenAI assistant. Use `retrieve_knowledge` before answering "
            "questions about the workspace documents, and cite source filenames."
        ),
        checkpointer=InMemorySaver(),
        middleware=[
            record_turn_audit,
            ModelCallLimitMiddleware(run_limit=6, exit_behavior="end"),
        ],
    )
    return agent, retriever, audit_log
