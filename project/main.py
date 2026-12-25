import argparse
import os
from dotenv import load_dotenv

from genai_app.agent import build_rag_agent
from genai_app.evaluation import run_retrieval_benchmark


def run_demo() -> None:
    """Run an offline-capable end-to-end RAG + Middleware + Memory demonstration."""
    agent, retriever, audit_log = build_rag_agent(offline_demo=True)
    config = {"configurable": {"thread_id": "cli-demo"}}

    print("=== Hybrid RRF Retriever Check ===")
    docs = retriever.invoke("world made safe for democracy")
    for idx, doc in enumerate(docs, 1):
        print(f"  {idx}. [{doc.metadata.get('filename')}] {doc.page_content[:90]}...")

    print("\n=== Stateful Agent Turn 1 (Tool + Middleware) ===")
    res1 = agent.invoke(
        {"messages": [{"role": "user", "content": "What does the speech say about democracy?"}]},
        config=config,
    )
    print("Assistant:", res1["messages"][-1].text)

    print("\n=== Stateful Agent Turn 2 (Memory Checkpointer) ===")
    res2 = agent.invoke(
        {"messages": [{"role": "user", "content": "What did we discuss in the previous turn?"}]},
        config=config,
    )
    print("Assistant:", res2["messages"][-1].text)
    print(f"\nMiddleware @before_model audit invocations: {len(audit_log)}")


def run_eval() -> None:
    """Run deterministic retrieval benchmark over generativeai/documents/."""
    report = run_retrieval_benchmark(k=3)
    print(f"Indexed Chunks: {report['num_chunks']}")
    print(f"Hit Rate@{report['k']}: {report['hit_rate']:.2%}")
    print(f"MRR:        {report['mrr']:.3f}")
    for idx, case in enumerate(report["cases"], 1):
        print(
            f"  Case {idx}: hit={case['hit']:.0f} | expected={case['expected']} | "
            f"retrieved={case['retrieved']}"
        )


def run_interactive() -> None:
    """Interactive conversational RAG CLI (live Gemini if GOOGLE_API_KEY is set, else retrieval mode)."""
    has_key = bool(os.getenv("GOOGLE_API_KEY"))
    agent, retriever, _ = build_rag_agent(offline_demo=not has_key)
    config = {"configurable": {"thread_id": "interactive-cli"}}

    if has_key:
        print("Live Gemini RAG Agent ready. Type 'exit' to quit.")
    else:
        print(
            "GOOGLE_API_KEY not set — running in Retrieval-Only mode. "
            "Set GOOGLE_API_KEY in .env for full LLM synthesis. Type 'exit' to quit."
        )

    while True:
        try:
            query = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not query or query.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break
        if has_key:
            res = agent.invoke({"messages": [{"role": "user", "content": query}]}, config=config)
            print(f"Assistant: {res['messages'][-1].text}")
        else:
            docs = retriever.invoke(query)
            print("Top Hybrid RRF Matches:")
            for idx, doc in enumerate(docs, 1):
                print(f"  {idx}. [{doc.metadata.get('filename')}] {doc.page_content[:180]}")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Generative AI Hybrid RAG & Agent CLI")
    parser.add_argument("--demo", action="store_true", help="Run deterministic end-to-end demo")
    parser.add_argument("--eval", action="store_true", help="Run retrieval evaluation benchmark")
    args = parser.parse_args()

    if args.demo:
        run_demo()
    elif args.eval:
        run_eval()
    else:
        run_interactive()


if __name__ == "__main__":
    main()
