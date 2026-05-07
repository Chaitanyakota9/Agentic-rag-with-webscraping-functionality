import os
from crewai.tools import BaseTool
from typing import Type
from pydantic import BaseModel, Field, ConfigDict, field_validator
from markitdown import MarkItDown
from chonkie import SemanticChunker
from qdrant_client import QdrantClient
import requests


class FireCrawlWebSearchToolInput(BaseModel):
    """Input schema for FireCrawlWebSearchTool."""

    query: str = Field(..., description="Query to search the web for.")

    @field_validator("query", mode="before")
    @classmethod
    def _coerce_query(cls, v):
        # CrewAI sometimes sends structured args like:
        # {"query": {"value": "...", "description": "...", "type": "str"}}
        if isinstance(v, dict):
            if "value" in v and v["value"] is not None:
                return v["value"]
            # Some runs omit `value` and only provide a description; treat it as the query.
            if "description" in v and isinstance(v["description"], str):
                return v["description"]
        return v


class FireCrawlWebSearchTool(BaseTool):
    """
    Web search tool backed by Firecrawl.

    Requires `FIRECRAWL_API_KEY` in the environment (or Streamlit secrets/env).
    """

    name: str = "FireCrawlWebSearchTool"
    description: str = "Search the web via Firecrawl for the given query."
    args_schema: Type[BaseModel] = FireCrawlWebSearchToolInput

    model_config = ConfigDict(extra="allow")

    def __init__(self, api_key: str | None = None, api_base: str = "https://api.firecrawl.dev"):
        super().__init__()
        self.api_key = api_key or os.getenv("FIRECRAWL_API_KEY")
        self.api_base = api_base.rstrip("/")

    def _run(self, query: str) -> str:
        if not self.api_key:
            return (
                "Firecrawl API key missing. Set `FIRECRAWL_API_KEY` in your environment "
                "(e.g. copy `.env.example` to `.env` and fill it in)."
            )

        # Firecrawl provides multiple endpoints; `search` is the most direct for query->results.
        # If the API changes, this remains an isolated integration point.
        url = f"{self.api_base}/v1/search"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {"query": query, "limit": 5}

        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            return f"Firecrawl request failed: {e}"

        results = data.get("data") or data.get("results") or []
        if not results:
            return "No web results found."

        lines: list[str] = []
        for item in results:
            title = item.get("title") or item.get("metadata", {}).get("title") or "Untitled"
            link = item.get("url") or item.get("link") or item.get("metadata", {}).get("sourceURL") or ""
            snippet = item.get("snippet") or item.get("description") or item.get("content") or ""
            lines.append(f"- {title}\n  {link}\n  {snippet}".strip())

        return "\n\n".join(lines)

class DocumentSearchToolInput(BaseModel):
    """Input schema for DocumentSearchTool."""
    query: str = Field(..., description="Query to search the document.")

    @field_validator("query", mode="before")
    @classmethod
    def _coerce_query(cls, v):
        if isinstance(v, dict):
            if "value" in v and v["value"] is not None:
                return v["value"]
            if "description" in v and isinstance(v["description"], str):
                return v["description"]
        return v

class DocumentSearchTool(BaseTool):
    name: str = "DocumentSearchTool"
    description: str = "Search the document for the given query."
    args_schema: Type[BaseModel] = DocumentSearchToolInput
    
    model_config = ConfigDict(extra="allow")
    def __init__(self, file_path: str):
        """Initialize the searcher with a PDF file path and set up the Qdrant collection."""
        super().__init__()
        self.file_path = file_path
        self.client = QdrantClient(":memory:")  # For small experiments
        self._process_document()

    def _extract_text(self) -> str:
        """Extract raw text from PDF using MarkItDown."""
        md = MarkItDown()
        result = md.convert(self.file_path)
        return result.text_content

    def _create_chunks(self, raw_text: str) -> list:
        """Create semantic chunks from raw text."""
        chunker = SemanticChunker(
            embedding_model="minishlab/potion-base-8M",
            threshold=0.5,
            chunk_size=512,
            min_sentences=1
        )
        return chunker.chunk(raw_text)

    def _process_document(self):
        """Process the document and add chunks to Qdrant collection."""
        raw_text = self._extract_text()
        chunks = self._create_chunks(raw_text)
        
        docs = [chunk.text for chunk in chunks]
        metadata = [{"source": os.path.basename(self.file_path)} for _ in range(len(chunks))]
        ids = list(range(len(chunks)))

        self.client.add(
            collection_name="demo_collection",
            documents=docs,
            metadata=metadata,
            ids=ids
        )

    def _run(self, query: str) -> list:
        """Search the document with a query string."""
        relevant_chunks = self.client.query(
            collection_name="demo_collection",
            query_text=query
        )
        docs = [chunk.document for chunk in relevant_chunks]
        separator = "\n___\n"
        return separator.join(docs)

# Test the implementation
def test_document_searcher():
    # Test file path
    pdf_path = "/Users/akshaypachaar/Eigen/ai-engineering/agentic_rag/knowledge/dspy.pdf"
    
    # Create instance
    searcher = DocumentSearchTool(file_path=pdf_path)
    
    # Test search
    result = searcher._run("What is the purpose of DSpy?")
    print("Search Results:", result)

if __name__ == "__main__":
    test_document_searcher()
