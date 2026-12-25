import os
import streamlit as st
from dotenv import load_dotenv

from genai_app.agent import build_rag_agent

load_dotenv()

st.set_page_config(page_title="GenAI Hybrid RAG Assistant", layout="wide")
st.title("Generative AI Workspace — Hybrid RAG & LangGraph Assistant")

has_api_key = bool(os.getenv("GOOGLE_API_KEY"))
if not has_api_key:
    st.info(
        "GOOGLE_API_KEY is not set. Running Hybrid RRF Retrieval preview mode. "
        "Add GOOGLE_API_KEY to your .env file to enable live Gemini synthesis."
    )

if "agent_bundle" not in st.session_state:
    st.session_state.agent_bundle = build_rag_agent(offline_demo=not has_api_key)
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

agent, retriever, _ = st.session_state.agent_bundle

for msg in st.session_state.chat_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask a question about the workspace documents..."):
    st.session_state.chat_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        retrieved_docs = retriever.invoke(prompt)
        if has_api_key:
            result = agent.invoke(
                {"messages": [{"role": "user", "content": prompt}]},
                config={"configurable": {"thread_id": "streamlit-session"}},
            )
            reply = result["messages"][-1].text
        else:
            snippets = "\n\n".join(
                f"- **{d.metadata.get('filename', 'unknown')}**: {d.page_content[:240]}..."
                for d in retrieved_docs
            )
            reply = f"**Top Hybrid RRF Matches (Retrieval Preview):**\n\n{snippets}"

        st.markdown(reply)
        with st.expander("Retrieved Source Chunks"):
            for i, d in enumerate(retrieved_docs, 1):
                st.caption(f"Chunk {i} — {d.metadata.get('filename', 'unknown')}")
                st.write(d.page_content)

    st.session_state.chat_messages.append({"role": "assistant", "content": reply})
