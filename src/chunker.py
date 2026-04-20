import re
from typing import List, Dict


def chunk_by_char(text: str, chunk_size: int = 150, chunk_overlap: int = 20) -> List[str]:
    """Split text into fixed-size character chunks with overlap."""
    chunks = []
    start_idx = 0

    while start_idx < len(text):
        end_idx = min(start_idx + chunk_size, len(text))
        chunk_text = text[start_idx:end_idx]
        chunks.append(chunk_text)
        start_idx = end_idx - chunk_overlap if end_idx < len(text) else len(text)

    return chunks


def chunk_by_sentence(
    text: str, max_sentences_per_chunk: int = 5, overlap_sentences: int = 1
) -> List[str]:
    """Split text into sentence-based chunks with overlap."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    start_idx = 0

    while start_idx < len(sentences):
        end_idx = min(start_idx + max_sentences_per_chunk, len(sentences))
        current_chunk = sentences[start_idx:end_idx]
        chunks.append(" ".join(current_chunk))
        start_idx += max_sentences_per_chunk - overlap_sentences

    return chunks


def chunk_by_section(document_text: str) -> List[Dict[str, str]]:
    """Split document by markdown section headers (##)."""
    parts = re.split(r"\n## ", document_text)

    chunks = []
    for i, part in enumerate(parts):
        if i == 0:
            section_title = "Introduction"
            chunk_text = part
        else:
            lines = part.split("\n", 1)
            section_title = lines[0]
            chunk_text = lines[1] if len(lines) > 1 else ""

        chunks.append({
            "text": chunk_text.strip(),
            "section_title": section_title,
            "chunk_index": i,
        })

    return chunks
