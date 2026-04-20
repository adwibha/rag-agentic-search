from typing import List, Dict, Optional
import chromadb
from chromadb.config import Settings


class ChromaVectorStore:
    """Wrapper for Chroma vector database."""

    def __init__(self, persist_dir: str = "./chroma_db", collection_name: str = "documents"):
        self.persist_dir = persist_dir
        self.collection_name = collection_name

        settings = Settings(
            is_persistent=True,
            persist_directory=persist_dir,
            anonymized_telemetry=False,
        )
        self.client = chromadb.Client(settings)
        self.collection = None

    def create_collection(self) -> None:
        """Create or get a collection."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except:
            pass
        self.collection = self.client.create_collection(name=self.collection_name)

    def add_chunks(self, chunks: List[Dict], embeddings: List[List[float]]) -> None:
        """Add chunks with embeddings to the collection."""
        if self.collection is None:
            self.create_collection()

        ids = [f"chunk_{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "section_title": chunk.get("section_title", ""),
                "chunk_index": str(chunk.get("chunk_index", 0)),
            }
            for chunk in chunks
        ]
        documents = [chunk["text"] for chunk in chunks]

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def query(self, query_embedding: List[float], n_results: int = 5) -> Dict:
        """Query the collection by embedding."""
        if self.collection is None:
            return {"ids": [], "documents": [], "metadatas": []}

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
        )

        return {
            "ids": results["ids"][0] if results["ids"] else [],
            "documents": results["documents"][0] if results["documents"] else [],
            "metadatas": results["metadatas"][0] if results["metadatas"] else [],
            "distances": results["distances"][0] if results["distances"] else [],
        }

    def load_collection(self) -> bool:
        """Load existing collection if it exists."""
        try:
            self.collection = self.client.get_collection(name=self.collection_name)
            return True
        except:
            return False

    def collection_size(self) -> int:
        """Get the number of documents in the collection."""
        if self.collection is None:
            return 0
        return self.collection.count()
