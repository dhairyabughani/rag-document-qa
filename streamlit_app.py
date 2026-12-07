"""Streamlit UI: streamlit run streamlit_app.py"""
import tempfile
from pathlib import Path

import streamlit as st

from app.pipeline import RAGPipeline

st.set_page_config(page_title="RAG Document Q&A", page_icon="📄", layout="wide")
st.title("📄 RAG Document Q&A")

if "pipeline" not in st.session_state:
    st.session_state.pipeline = RAGPipeline()
pipeline: RAGPipeline = st.session_state.pipeline

with st.sidebar:
    st.header("Settings")
    mode = st.selectbox("Retrieval mode", ["hybrid_rerank", "hybrid", "dense", "bm25"])
    top_k = st.slider("Top-k passages", 1, 10, 5)
    provider = st.selectbox("LLM provider", ["ollama", "anthropic", "none"])
    st.caption("`none` = show retrieved passages only (no LLM needed).")
    files = st.file_uploader("Upload documents", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if st.button("Index documents") and files:
        for f in files:
            if f.name in pipeline.documents:
                continue
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / f.name
                p.write_bytes(f.getbuffer())
                n = pipeline.ingest(p)
            st.success(f"{f.name}: {n} chunks")
    st.write("Indexed:", pipeline.documents or "nothing yet")

question = st.text_input("Ask a question about your documents")
if question:
    with st.spinner("Thinking..."):
        try:
            result = pipeline.ask(question, top_k=top_k, mode=mode, provider=provider)
        except Exception as e:  # e.g. LLM backend not running
            st.error(f"Error: {e}")
            st.stop()
    st.subheader("Answer")
    st.write(result["answer"])
    st.subheader("Sources")
    for s in result["sources"]:
        loc = s["source"] + (f" · page {s['page']}" if s["page"] else "")
        with st.expander(f"[{s['id']}] {loc} (score {s['score']})"):
            st.write(s["text"])
