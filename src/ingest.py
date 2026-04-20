import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from .chunker import chunk_by_section
from .embedder import VoyageEmbedder
from .vector_store import ChromaVectorStore


def ingest_document(document_path: str = "./report.md", persist_dir: str = "./chroma_db") -> None:
    """Ingest the research document into Chroma vector store."""
    load_dotenv()

    if not os.path.exists(document_path):
        print(f"Error: Document not found at {document_path}")
        sys.exit(1)

    print(f"Reading document from {document_path}...")
    with open(document_path, "r") as f:
        document_text = f.read()

    print("Chunking document by sections...")
    chunks = chunk_by_section(document_text)
    print(f"Created {len(chunks)} chunks")

    print("Initializing embedder...")
    embedder = VoyageEmbedder()

    print("Generating embeddings...")
    chunk_texts = [chunk["text"] for chunk in chunks]
    embeddings = embedder.embed_documents(chunk_texts)
    print(f"Generated {len(embeddings)} embeddings")

    print(f"Initializing vector store at {persist_dir}...")
    vector_store = ChromaVectorStore(persist_dir=persist_dir)
    vector_store.create_collection()

    print("Adding chunks to vector store...")
    vector_store.add_chunks(chunks, embeddings)

    collection_size = vector_store.collection_size()
    print(f"✓ Successfully ingested {collection_size} chunks into Chroma")
    print(f"✓ Vector store persisted to {persist_dir}")


if __name__ == "__main__":
    ingest_document()
