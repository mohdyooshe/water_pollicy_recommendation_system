"""
Visualization Module for College Mini-Project.
Generates clean, presentation-ready charts for:
  1. Topic count vs. UMass topic coherence score
  2. Top keywords and their relative weights for optimal topics
  3. Document-topic distribution heatmap
  4. Query semantic similarity score comparison
"""

from pathlib import Path
from typing import List, Dict, Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import NOTEBOOKS_DIR

VIZ_DIR = NOTEBOOKS_DIR / "visualizations"
VIZ_DIR.mkdir(parents=True, exist_ok=True)


def plot_topics_vs_coherence(eval_df: pd.DataFrame, save_path: Path = VIZ_DIR / "topic_coherence.png"):
    """Plots Number of Topics vs. UMass Topic Coherence score."""
    plt.figure(figsize=(8, 4.5), dpi=200)
    plt.plot(
        eval_df["Number of Topics"],
        eval_df["Coherence Score (UMass)"],
        marker="o",
        color="#1f77b4",
        linewidth=2.5,
        markersize=7,
        label="UMass Coherence"
    )
    # Highlight optimal peak
    best_idx = eval_df["Coherence Score (UMass)"].idxmax()
    best_k = eval_df.loc[best_idx, "Number of Topics"]
    best_score = eval_df.loc[best_idx, "Coherence Score (UMass)"]
    plt.scatter([best_k], [best_score], color="#d62728", s=120, zorder=5, label=f"Optimal k={best_k} ({best_score:.3f})")

    plt.title("Topic Count vs. UMass Coherence Score (Model Selection)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Number of Latent Topics (k)", fontsize=11)
    plt.ylabel("UMass Coherence (Higher / Less Negative is Better)", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(frameon=True, facecolor="white", framealpha=0.9)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Saved: {save_path}")


def plot_topic_top_words(topics_info: List[Dict[str, Any]], save_path: Path = VIZ_DIR / "topic_keywords.png"):
    """Plots top keywords with relative weights for each discovered topic."""
    num_topics = len(topics_info)
    fig, axes = plt.subplots(1, num_topics, figsize=(4 * num_topics, 5.5), dpi=200, sharey=False)
    if num_topics == 1:
        axes = [axes]

    colors = ["#2b5c8f", "#d95f02", "#7570b3", "#1b9e77", "#e7298a", "#e6ab02"]

    for idx, (ax, t_info) in enumerate(zip(axes, topics_info)):
        words_weights = t_info["keywords_with_weights"][:10][::-1]
        words = [ww[0] for ww in words_weights]
        weights = [ww[1] for ww in words_weights]

        color = colors[idx % len(colors)]
        ax.barh(words, weights, color=color, alpha=0.85)
        ax.set_title(f"Topic {t_info['topic_id']}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Relative Weight", fontsize=9)
        ax.grid(axis="x", linestyle="--", alpha=0.5)

    plt.suptitle("Top 10 Keywords per Discovered Policy Topic (k=4)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_document_topic_heatmap(doc_topics_df: pd.DataFrame, save_path: Path = VIZ_DIR / "doc_topic_distribution.png"):
    """Plots document-topic probability distribution heatmap across corpus."""
    prob_cols = [c for c in doc_topics_df.columns if c.startswith("topic_") and c.endswith("_prob")]
    if not prob_cols:
        return

    data_matrix = doc_topics_df[prob_cols].values
    doc_labels = [d[:28] + ".." if len(d) > 28 else d for d in doc_topics_df["document_id"]]
    topic_labels = [f"Topic {i}" for i in range(len(prob_cols))]

    fig, ax = plt.subplots(figsize=(8, max(5, len(doc_labels) * 0.35)), dpi=200)
    cax = ax.imshow(data_matrix, cmap="YlGnBu", aspect="auto", vmin=0, vmax=1)
    fig.colorbar(cax, ax=ax, label="Topic Probability")

    ax.set_xticks(range(len(topic_labels)))
    ax.set_xticklabels(topic_labels, fontsize=10, fontweight="bold")
    ax.set_yticks(range(len(doc_labels)))
    ax.set_yticklabels(doc_labels, fontsize=8)

    plt.title("Document-Topic Probability Distribution Matrix ($\\theta$)", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Saved: {save_path}")


def plot_similarity_comparison(
    query_results: Dict[str, pd.DataFrame], 
    save_path: Path = VIZ_DIR / "semantic_search_scores.png"
):
    """Plots top similarity scores across different policy test queries."""
    queries = list(query_results.keys())
    top_scores = [df["Similarity Score"].iloc[0] if len(df) > 0 else 0.0 for df in query_results.values()]
    short_q = [q[:35] + "..." if len(q) > 35 else q for q in queries]

    plt.figure(figsize=(9, 4), dpi=200)
    bars = plt.barh(short_q[::-1], top_scores[::-1], color="#3b528b", alpha=0.85)
    plt.axvline(x=0.25, color="#d95f02", linestyle="--", linewidth=1.5, label="Relevance Threshold (0.25)")

    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.01, bar.get_y() + bar.get_height()/2, f"{width:.3f}", va="center", fontsize=9)

    plt.xlim(0, 1.0)
    plt.title("Top Semantic Similarity Scores across Test Queries", fontsize=12, fontweight="bold", pad=10)
    plt.xlabel("Cosine Similarity Score", fontsize=10)
    plt.grid(axis="x", linestyle="--", alpha=0.5)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Saved: {save_path}")
