import os
from typing import Any
from anthropic import Anthropic
from .vector_store import ChromaVectorStore
from .embedder import VoyageEmbedder


SEARCH_TOOL = {
    "name": "search_documents",
    "description": "Search the research report document for relevant sections and information. Use this tool to find information related to the user's query.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query to find relevant document sections",
            }
        },
        "required": ["query"],
    },
}


class AgenticRAG:
    """Agentic RAG system using Claude with tool use."""

    def __init__(self, vector_store: ChromaVectorStore, embedder: VoyageEmbedder):
        self.vector_store = vector_store
        self.embedder = embedder
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not found in environment variables")
        self.client = Anthropic(api_key=api_key)
        self.model = "claude-sonnet-4-6"
        self.messages = []

    def _search_documents(self, query: str) -> dict:
        """Search vector store for relevant chunks."""
        query_embedding = self.embedder.embed_query(query)
        results = self.vector_store.query(query_embedding, n_results=5)

        formatted_results = []
        for doc, metadata, distance in zip(
            results["documents"], results["metadatas"], results["distances"]
        ):
            formatted_results.append({
                "section": metadata.get("section_title", "Unknown"),
                "content": doc[:300] + ("..." if len(doc) > 300 else ""),
                "relevance_score": 1 - distance,
            })

        return {"results": formatted_results}

    def _process_tool_call(self, tool_name: str, tool_input: dict) -> str:
        """Execute tool calls and return results."""
        if tool_name == "search_documents":
            result = self._search_documents(tool_input["query"])
            return str(result)
        return "Tool not found"

    def query(self, user_query: str, max_iterations: int = 10) -> tuple[str, list]:
        """Run the agentic loop and return final answer with retrieved chunks."""
        self.messages = []
        retrieved_chunks = []

        system_prompt = """You are an expert research assistant helping users understand a comprehensive interdisciplinary research report.
You have access to a search tool to find relevant sections in the document.

When answering questions:
1. Use the search_documents tool to find relevant information
2. Provide clear, accurate answers based on the retrieved content
3. Cite which section(s) your answer comes from
4. If information is not found, say so clearly

Be thorough but concise in your responses."""

        self.messages.append({"role": "user", "content": user_query})

        for iteration in range(max_iterations):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2048,
                system=system_prompt,
                tools=[SEARCH_TOOL],
                messages=self.messages,
            )

            if response.stop_reason == "tool_use":
                tool_use_block = None
                for block in response.content:
                    if block.type == "tool_use":
                        tool_use_block = block
                        break

                if tool_use_block:
                    tool_name = tool_use_block.name
                    tool_input = tool_use_block.input

                    tool_result = self._process_tool_call(tool_name, tool_input)

                    search_result = eval(tool_result)
                    retrieved_chunks.extend(search_result.get("results", []))

                    self.messages.append({"role": "assistant", "content": response.content})
                    self.messages.append({
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_use_block.id,
                                "content": tool_result,
                            }
                        ],
                    })
            else:
                final_answer = ""
                for block in response.content:
                    if hasattr(block, "text"):
                        final_answer = block.text
                        break
                return final_answer, retrieved_chunks

        return "Max iterations reached without final answer", retrieved_chunks
