# Generative AI Workspace (LangChain v1, LangGraph, RAG & Agents)

A hands-on Generative AI engineering curriculum and runnable Hybrid RAG + LangGraph Agent application built with **LangChain 1.x**, **LangGraph 1.x**, and **Google Gemini**.

## Repository Structure

### 1. Learning Modules (`generativeai/`)

| Module | Topic | Highlights |
|---|---|---|
| `0.Foundations` | Pre-LangChain Basics | LLM tokens & temperature (`tiktoken`), raw HTTP REST vs. `google-genai`/`openai`/`groq` SDKs, manual chat state & JSON parsing, why LangChain exists |
| `1.Core_Components` | LLM Primitives | Messages, Prompt Templates, Chat Models, `with_structured_output()`, Output Parsers, LCEL Runnables, Tool Calling, Chains & Sequential Workflows, Multimodal GenAI |
| `2.Data_Ingestion` | Document Loaders | PDF, Text, Markdown, XML, Directory, Web, ArXiv, Wikipedia, Custom `BaseLoader` |
| `3.Data_Transform` | Text Splitting | Character, Recursive, Code, Markdown/HTML Header, JSON, Token, and `SemanticChunker` |
| `4.Embeddings` | Dense Vectors | OpenAI, Google Gemini, HuggingFace (`all-MiniLM-L6-v2`), Ollama, Azure OpenAI |
| `5.VectorStore` | Vector Databases | Chroma, FAISS, Pinecone, Qdrant, AstraDB |
| `6.Retrievers` | Retrieval Strategies | Similarity/Threshold/MMR, Contextual Compression, Parent Document, MultiQuery, BM25+Dense Ensemble |
| `7.RAG` | RAG Pipelines | Modern LCEL Basic RAG, Multi-Document Conversational RAG, and Corrective RAG (CRAG) + Reranking |
| `8.Memory` | Conversational State | `InMemoryChatMessageHistory`, LCEL session stores, `trim_messages`, Memory+RAG, `InMemorySaver` Agents, JSON persistence |
| `9.agents` | Tool-Calling Agents | LangChain v1 `create_agent`, Pydantic `args_schema`, trace inspection, loop guards |
| `10.MiddleWares` | Agent Middleware | `@before_agent`, `@after_agent`, `@before_model`, `@after_model`, `@wrap_tool_call`, `ModelCallLimitMiddleware`, `ToolCallLimitMiddleware`, `ModelFallbackMiddleware`, `HumanInTheLoopMiddleware`, `SummarizationMiddleware` |
| `11.Advanced_Topics` | Production Patterns | Async/Streaming, `InMemoryCache`, `ConfigurableField` runtime model switching, Retrieval + LLM-as-a-Judge Evaluation, Stateful LangGraph `StateGraph`, Callbacks & Observability, Guardrails & PII, MCP, FastAPI SSE Serving, Fine-Tuning/LoRA |

### 2. Runnable End-to-End Application (`project/`)

- **Ingestion (`project/genai_app/ingestion.py`)**: Multi-format document loading and metadata-preserving chunking.
- **Hybrid Retrieval (`project/genai_app/retriever.py`)**: Okapi BM25 + Cosine Vector Search fused with Reciprocal Rank Fusion (`HybridRRFRetriever`).
- **Stateful Agent (`project/genai_app/agent.py`)**: LangChain v1 `create_agent` with `InMemorySaver` checkpointer, `@before_model` audit hook, and `ModelCallLimitMiddleware`.
- **Evaluation (`project/genai_app/evaluation.py`)**: Hit Rate@k, Mean Reciprocal Rank (MRR), and structured Pydantic `RAGEvalScores` rubric.

---

## Setup

```bash
# 1. Install dependencies using uv (Python 3.13+)
uv sync

# 2. Configure API keys
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY=...
```

For optional notebook integrations (e.g., HuggingFace, Chroma, FAISS, Qdrant, Pinecone, AstraDB, PDF/XML loaders), install the extras listed in `generativeai/requirements.txt`:

```bash
uv pip install -r generativeai/requirements.txt
```

---

## Usage

### Run the Offline-Capable End-to-End Demo
```bash
uv run python project/main.py --demo
```

### Run the Retrieval Evaluation Benchmark
```bash
uv run python project/main.py --eval
```

### Run the Interactive CLI Assistant
```bash
uv run python project/main.py
```

### Run the Streamlit Web UI (requires `streamlit` installed)
```bash
uv run streamlit run project/streamlit_app.py
```

### Run Automated Tests
```bash
uv run pytest
```
