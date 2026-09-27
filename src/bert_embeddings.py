"""
Sentence Transformer Embeddings and Chunking Module.
Splits long water policy documents into semantically coherent passage chunks
and computes dense vector representations using all-MiniLM-L6-v2.
"""

from typing import List, Dict, Any, Optional
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL_NAME, CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS


def split_text_into_chunks(
    text: str,
    doc_id: str,
    state: str = "unknown",
    year: str = "unknown",
    target_words: int = CHUNK_SIZE_WORDS,
    overlap_words: int = CHUNK_OVERLAP_WORDS
) -> List[Dict[str, Any]]:
    """
    Splits long policy documents into semantically meaningful chunks preserving metadata.
    Avoids truncating long documents by feeding coherent 120-180 word passages.
    Each chunk retains: document_id, chunk_id, state, year, and chunk text.
    """
    if not text or not text.strip():
        return []

    # First split by double newlines (paragraphs)
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    
    # If no paragraph breaks, split into sentences
    if len(paragraphs) <= 1:
        # Approximate sentence split
        paragraphs = [p.strip() for p in text.replace(". ", ".\n").split("\n") if p.strip()]

    chunks = []
    current_words = []
    chunk_index = 0

    for para in paragraphs:
        para_words = para.split()
        if not para_words:
            continue

        # If adding this paragraph exceeds target words, record chunk and slide window
        if len(current_words) + len(para_words) > target_words and len(current_words) > 0:
            chunk_text = " ".join(current_words)
            chunks.append({
                "document_id": doc_id,
                "chunk_id": f"{doc_id}_c{chunk_index:04d}",
                "state": state,
                "year": year,
                "word_count": len(current_words),
                "text": chunk_text
            })
            chunk_index += 1
            # Retain overlap from end of current chunk
            current_words = current_words[-overlap_words:] if overlap_words < len(current_words) else []

        current_words.extend(para_words)

    # Add final remaining words as last chunk
    if current_words:
        chunk_text = " ".join(current_words)
        chunks.append({
            "document_id": doc_id,
            "chunk_id": f"{doc_id}_c{chunk_index:04d}",
            "state": state,
            "year": year,
            "word_count": len(current_words),
            "text": chunk_text
        })

    return chunks


class PolicyEmbedder:
    """
    Loads SentenceTransformer model and computes chunk embeddings.
    """
    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode_chunks(self, chunks: List[Dict[str, Any]], batch_size: int = 32) -> np.ndarray:
        """
        Generates normalized dense embeddings for each passage chunk.
        Normalized vectors enable rapid cosine similarity via inner product.
        """
        texts = [c["text"] for c in chunks]
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True
        )
        return np.array(embeddings, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encodes a single query string into a normalized embedding vector."""
        emb = self.model.encode([query], normalize_embeddings=True)
        return np.array(emb[0], dtype=np.float32)
