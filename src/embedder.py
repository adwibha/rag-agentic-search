import os
from typing import List
import voyageai


class VoyageEmbedder:
    """Wrapper for VoyageAI embeddings."""

    def __init__(self, model: str = "voyage-3-large"):
        self.model = model
        api_key = os.getenv("VOYAGE_API_KEY")
        if not api_key:
            raise ValueError("VOYAGE_API_KEY not found in environment variables")
        self.client = voyageai.Client(api_key=api_key)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents."""
        result = self.client.embed(texts, model=self.model, input_type="document")
        return result.embeddings

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query."""
        result = self.client.embed([text], model=self.model, input_type="query")
        return result.embeddings[0]
