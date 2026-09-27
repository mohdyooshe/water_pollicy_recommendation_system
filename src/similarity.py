"""
Semantic Search and Similarity Module for Water Policy NLP Pipeline.
Provides cosine similarity vector search over document passage chunks,
multi-query batch testing, and analytical comparison between LDA and BERT representations.
"""

from typing import List, Dict, Any, Optional
import numpy as np
import pandas as pd

from config import TOP_K_SEARCH_RESULTS
from src.bert_embeddings import PolicyEmbedder


def compute_cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> np.ndarray:
    """
    Computes cosine similarity between a single vector vec_a (1D)
    and a matrix of vectors vec_b (2D).
    Assumes vectors are L2-normalized; if not, normalizes them safely.
    """
    norm_a = np.linalg.norm(vec_a)
    if norm_a > 0:
        vec_a = vec_a / norm_a

    norms_b = np.linalg.norm(vec_b, axis=1, keepdims=True)
    norms_b[norms_b == 0] = 1.0
    vec_b_norm = vec_b / norms_b

    similarities = np.dot(vec_b_norm, vec_a)
    return similarities


def semantic_search(
    query: str,
    chunks: List[Dict[str, Any]],
    chunk_embeddings: np.ndarray,
    embedder: PolicyEmbedder,
    top_k: int = TOP_K_SEARCH_RESULTS,
    min_score_threshold: float = 0.25
) -> pd.DataFrame:
    """
    Executes semantic search against document chunks using cosine similarity.
    Returns DataFrame containing:
      Rank | Document ID | State | Year | Similarity Score | Matching Text
    Flags queries unsupported by the actual corpus if top score is below threshold.
    """
    if not chunks or len(chunk_embeddings) == 0:
        return pd.DataFrame(columns=["Rank", "Document ID", "State", "Year", "Similarity Score", "Matching Text"])

    query_emb = embedder.encode_query(query)
    scores = compute_cosine_similarity(query_emb, chunk_embeddings)

    # Sort descending
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for rank, idx in enumerate(top_indices, 1):
        score = float(scores[idx])
        chunk = chunks[idx]
        results.append({
            "Rank": rank,
            "Document ID": chunk.get("document_id", "unknown"),
            "State": chunk.get("state", "unknown"),
            "Year": chunk.get("year", "unknown"),
            "Similarity Score": round(score, 4),
            "Matching Text": chunk.get("text", "")
        })

    df = pd.DataFrame(results)
    
    # Assess corpus support
    top_score = df["Similarity Score"].iloc[0] if len(df) > 0 else 0.0
    if top_score < min_score_threshold:
        df.attrs["corpus_support"] = "LOW / UNSUPPORTED"
        df.attrs["note"] = f"Top similarity score ({top_score}) is below {min_score_threshold}. This topic appears absent or minimally covered in current documents."
    else:
        df.attrs["corpus_support"] = "SUPPORTED"
        df.attrs["note"] = f"Top match achieved similarity score of {top_score}."

    return df


def test_multiple_queries(
    queries: List[str],
    chunks: List[Dict[str, Any]],
    chunk_embeddings: np.ndarray,
    embedder: PolicyEmbedder,
    top_k: int = 3
) -> Dict[str, pd.DataFrame]:
    """
    Evaluates multiple policy queries against the chunk index and returns results per query.
    """
    query_results = {}
    for q in queries:
        df_res = semantic_search(q, chunks, chunk_embeddings, embedder, top_k=top_k)
        query_results[q] = df_res
    return query_results
