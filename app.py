import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.vector_store import ChromaVectorStore
from src.embedder import VoyageEmbedder
from src.agent import AgenticRAG


load_dotenv()

st.set_page_config(page_title="Agentic RAG - Research Assistant", layout="wide")
st.title("📚 Agentic RAG - Research Assistant")
st.write(
    "Ask questions about the interdisciplinary research report. "
    "The agent uses Claude to intelligently search and retrieve relevant sections."
)

@st.cache_resource
def initialize_system():
    """Initialize vector store, embedder, and agent."""
    vector_store = ChromaVectorStore(persist_dir="./chroma_db")
    embedder = VoyageEmbedder()

    if not vector_store.load_collection():
        st.error(
            "⚠️ Vector store not found. Please run `python src/ingest.py` first to populate the database."
        )
        st.stop()

    agent = AgenticRAG(vector_store, embedder)
    return vector_store, embedder, agent


col1, col2 = st.columns([3, 1])

with col1:
    st.subheader("Ask a Question")
    user_query = st.text_input(
        "Enter your question:",
        placeholder="e.g., What are the findings on XDR-471 syndrome?",
        label_visibility="collapsed",
    )

with col2:
    st.subheader("System Status")
    vector_store, embedder, agent = initialize_system()
    collection_size = vector_store.collection_size()
    st.metric("Documents Indexed", collection_size)

if user_query:
    with st.spinner("Agent is searching and thinking..."):
        answer, retrieved_chunks = agent.query(user_query)

    st.subheader("Answer")
    st.markdown(answer)

    if retrieved_chunks:
        with st.expander(f"📖 Retrieved Sections ({len(retrieved_chunks)})"):
            for i, chunk in enumerate(retrieved_chunks, 1):
                st.markdown(f"**{i}. {chunk['section']}** (relevance: {chunk['relevance_score']:.2f})")
                st.markdown(f"_{chunk['content']}_")
                st.divider()

st.divider()
st.subheader("About This Project")
st.markdown(
    """
**Agentic RAG** demonstrates intelligent document retrieval using:
- **Claude Sonnet 4.6**: LLM backbone with tool use capabilities
- **VoyageAI**: Semantic embeddings (`voyage-3-large`)
- **Chroma**: Local vector database
- **Streamlit**: Interactive interface

The agent *decides* when and what to search based on your query, making it more intelligent than traditional RAG.

**How it works:**
1. User asks a question
2. Claude receives the question and search tool definition
3. Claude decides if a search is needed and formulates the query
4. Retrieves relevant sections from the research report
5. Synthesizes final answer based on retrieved content
"""
)
