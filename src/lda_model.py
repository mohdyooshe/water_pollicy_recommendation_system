"""
LDA Topic Modeling Module for Water Policy NLP Pipeline.
Trains Latent Dirichlet Allocation models across multiple topic counts,
computes intrinsic topic coherence (UMass/NPMI) to evaluate topic quality,
extracts top topic keywords, and produces document-topic distributions.
"""

import math
from typing import List, Dict, Tuple, Any, Optional
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

from config import LDA_TOPIC_RANGE, LDA_RANDOM_STATE, LDA_PASSES


def compute_umass_coherence(
    top_words: List[List[str]],
    tokenized_docs: List[List[str]],
    top_n: int = 10,
    epsilon: float = 1e-12
) -> float:
    """
    Computes UMass Topic Coherence (Mimno et al., 2011).
    UMass evaluates whether top words in a topic actually co-occur in the corpus documents.
    Higher (less negative) score indicates more coherent, interpretable topics.
    C_UMass(V) = sum_{m=2}^M sum_{l=1}^{m-1} log( (D(w_m, w_l) + eps) / D(w_l) )
    """
    total_docs = len(tokenized_docs)
    if total_docs == 0:
        return 0.0

    # Build document sets for fast co-occurrence checking
    doc_word_sets = [set(doc) for doc in tokenized_docs]
    
    topic_scores = []
    for words in top_words:
        words_subset = words[:top_n]
        score = 0.0
        comparisons = 0
        for m in range(1, len(words_subset)):
            w_m = words_subset[m]
            # Document frequency of w_m
            d_wm = sum(1 for d in doc_word_sets if w_m in d)
            for l in range(0, m):
                w_l = words_subset[l]
                # Document frequency of w_l
                d_wl = sum(1 for d in doc_word_sets if w_l in d)
                # Co-document frequency
                d_wml = sum(1 for d in doc_word_sets if w_m in d and w_l in d)

                if d_wl > 0:
                    score += math.log((d_wml + epsilon) / d_wl)
                    comparisons += 1

        topic_scores.append(score / max(1, comparisons))

    return float(np.mean(topic_scores))


class WaterPolicyLDATrainer:
    """
    Trains and compares multiple LDA models over a range of topic numbers.
    """
    def __init__(
        self,
        tokenized_docs: List[List[str]],
        doc_ids: List[str],
        random_state: int = LDA_RANDOM_STATE,
        max_iter: int = LDA_PASSES
    ):
        self.doc_ids = doc_ids
        self.tokenized_docs = tokenized_docs
        self.random_state = random_state
        self.max_iter = max_iter

        # Prepare corpus text strings for CountVectorizer
        self.doc_texts = [" ".join(tokens) for tokens in tokenized_docs]
        
        # Fit CountVectorizer with conservative min_df to retain policy terms
        self.vectorizer = CountVectorizer(min_df=1, max_df=0.98)
        self.dtm = self.vectorizer.fit_transform(self.doc_texts)
        self.vocab = np.array(self.vectorizer.get_feature_names_out())
        self.models: Dict[int, LatentDirichletAllocation] = {}
        self.coherence_scores: Dict[int, float] = {}
        self.top_words_by_k: Dict[int, List[List[str]]] = {}

    def evaluate_topic_range(self, topic_range: List[int] = LDA_TOPIC_RANGE) -> pd.DataFrame:
        """
        Trains LDA models for each topic count in topic_range,
        evaluating coherence score for each.
        """
        results = []
        for k in topic_range:
            lda = LatentDirichletAllocation(
                n_components=k,
                random_state=self.random_state,
                max_iter=self.max_iter,
                learning_method="batch"
            )
            lda.fit(self.dtm)
            self.models[k] = lda

            # Extract top 15 words per topic
            top_words_k = []
            for topic_idx, comp in enumerate(lda.components_):
                top_indices = comp.argsort()[:-16:-1]
                words = [self.vocab[i] for i in top_indices]
                top_words_k.append(words)
            self.top_words_by_k[k] = top_words_k

            # Compute topic coherence
            coherence = compute_umass_coherence(top_words_k, self.tokenized_docs, top_n=10)
            self.coherence_scores[k] = coherence

            results.append({
                "Number of Topics": k,
                "Coherence Score (UMass)": round(coherence, 4),
                "Log Likelihood": round(lda.score(self.dtm), 2),
                "Perplexity": round(lda.perplexity(self.dtm), 2)
            })

        df_results = pd.DataFrame(results)
        return df_results

    def get_best_model_k(self) -> int:
        """Returns the topic number with the highest (least negative) coherence score."""
        if not self.coherence_scores:
            self.evaluate_topic_range()
        return max(self.coherence_scores, key=self.coherence_scores.get)

    def get_topic_keywords(self, k: int, top_n: int = 12) -> List[Dict[str, Any]]:
        """
        Returns structured keyword lists and weights for model with k topics.
        """
        if k not in self.models:
            raise ValueError(f"Model with k={k} has not been trained yet.")

        lda = self.models[k]
        topics_info = []
        for topic_idx, comp in enumerate(lda.components_):
            top_indices = comp.argsort()[:-top_n-1:-1]
            words_weights = [(self.vocab[i], round(comp[i] / comp.sum(), 4)) for i in top_indices]
            keywords = [ww[0] for ww in words_weights]
            topics_info.append({
                "topic_id": topic_idx,
                "keywords": keywords,
                "keywords_with_weights": words_weights
            })
        return topics_info

    def get_document_topics(self, k: int) -> pd.DataFrame:
        """
        Calculates document-topic distributions and identifies the dominant topic for each document.
        """
        if k not in self.models:
            raise ValueError(f"Model with k={k} has not been trained yet.")

        lda = self.models[k]
        doc_topic_dist = lda.transform(self.dtm)
        dominant_topics = np.argmax(doc_topic_dist, axis=1)
        dominant_probs = np.max(doc_topic_dist, axis=1)

        records = []
        for idx, doc_id in enumerate(self.doc_ids):
            rec = {
                "document_id": doc_id,
                "dominant_topic": int(dominant_topics[idx]),
                "topic_probability": round(float(dominant_probs[idx]), 4)
            }
            # Add probabilities for all topics
            for t_idx in range(k):
                rec[f"topic_{t_idx}_prob"] = round(float(doc_topic_dist[idx, t_idx]), 4)
            records.append(rec)

        return pd.DataFrame(records)
