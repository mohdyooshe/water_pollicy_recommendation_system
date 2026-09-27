"""
Pipeline Execution Runner for Water Policy NLP Pipeline.
Runs and inspects:
  1. Document extraction (PyMuPDF / OCR) -> data/extracted/
  2. Text cleaning -> data/cleaned/
  3. Preprocessing & LDA Topic Modeling
  4. Sentence-Transformers Chunking & Semantic Search
"""

import sys
from pathlib import Path
import pandas as pd

# Add workspace to path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.document_loader import extract_all_documents
from src.text_cleaner import clean_all_extracted_documents
from src.preprocessing import tokenize_for_lda
from src.lda_model import WaterPolicyLDATrainer
from src.bert_embeddings import split_text_into_chunks, PolicyEmbedder
from src.similarity import semantic_search, test_multiple_queries
from config import EXTRACTED_DIR, CLEANED_DIR, PRESERVED_WATER_TERMS


def run_stage_1_extraction():
    print("\n" + "="*80)
    print("STAGE 1: DOCUMENT EXTRACTION (PDF / TXT -> data/extracted/)")
    print("="*80)
    
    extracted_docs = extract_all_documents()
    print(f"Total documents processed: {len(extracted_docs)}\n")
    
    records = []
    for d in extracted_docs:
        records.append({
            "Filename": d["filename"],
            "Method": d["extraction_method"],
            "Status": d["status"],
            "Characters": d["character_count"],
            "Words": d["word_count"],
            "State": d["state"],
            "Year": d["year"],
            "Language": d["language"],
            "Category": d["category"],
            "Error/Note": d.get("error") or ""
        })
    df = pd.DataFrame(records)
    print(df.to_string(index=False))
    return extracted_docs


def run_stage_2_cleaning():
    print("\n" + "="*80)
    print("STAGE 2: CONSERVATIVE TEXT CLEANING (data/extracted/ -> data/cleaned/)")
    print("="*80)
    
    cleaned_docs = clean_all_extracted_documents()
    print(f"Total documents cleaned: {len(cleaned_docs)}\n")
    
    records = []
    for c in cleaned_docs:
        reduction = 100 * (1 - c["cleaned_chars"] / max(1, c["raw_chars"]))
        records.append({
            "Document ID": c["document_id"],
            "Raw Chars": c["raw_chars"],
            "Cleaned Chars": c["cleaned_chars"],
            "Cleaned Words": c["cleaned_words"],
            "Noise Reduction (%)": f"{reduction:.2f}%"
        })
    df = pd.DataFrame(records)
    print(df.to_string(index=False))
    return cleaned_docs


def run_stage_3_lda(cleaned_docs):
    print("\n" + "="*80)
    print("STAGE 3: LDA TOPIC MODELING (MULTI-TOPIC EVALUATION & COHERENCE)")
    print("="*80)
    
    tokenized_docs = []
    doc_ids = []
    
    for c in cleaned_docs:
        file_path = Path(c["saved_path"])
        if file_path.exists():
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
            tokens = tokenize_for_lda(text)
            if len(tokens) >= 50:  # Valid document for topic modeling
                tokenized_docs.append(tokens)
                doc_ids.append(c["document_id"])
            else:
                print(f"[Warning] Skipping {c['document_id']} for LDA: insufficient tokens ({len(tokens)})")

    print(f"Total documents prepared for LDA: {len(tokenized_docs)}")
    trainer = WaterPolicyLDATrainer(tokenized_docs, doc_ids)
    
    # Evaluate topic range [3, 4, 5, 6, 7, 8]
    eval_df = trainer.evaluate_topic_range([3, 4, 5, 6, 7, 8])
    print("\nTopic Range Evaluation (UMass Coherence Score):")
    print(eval_df.to_string(index=False))
    
    best_k = trainer.get_best_model_k()
    print(f"\nOptimal Topic Count (by coherence): k = {best_k}")
    
    print(f"\nTop Keywords for k={best_k} Topics:")
    topics_info = trainer.get_topic_keywords(best_k, top_n=12)
    for t in topics_info:
        print(f"\nTopic {t['topic_id']}:")
        print("  Keywords: " + ", ".join(t["keywords"]))
    
    doc_topics_df = trainer.get_document_topics(best_k)
    print(f"\nDocument Dominant Topics (first 10):")
    print(doc_topics_df[["document_id", "dominant_topic", "topic_probability"]].head(10).to_string(index=False))
    
    # Generate visualizations
    from src.visualizer import plot_topics_vs_coherence, plot_topic_top_words, plot_document_topic_heatmap, plot_similarity_comparison
    plot_topics_vs_coherence(eval_df)
    plot_topic_top_words(topics_info)
    plot_document_topic_heatmap(doc_topics_df)
    
    return trainer, best_k, doc_topics_df


def run_stage_4_embeddings_and_search(cleaned_docs):
    print("\n" + "="*80)
    print("STAGE 4: SENTENCE TRANSFORMER EMBEDDINGS & SEMANTIC SEARCH")
    print("="*80)
    
    all_chunks = []
    for c in cleaned_docs:
        file_path = Path(c["saved_path"])
        if file_path.exists():
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
            chunks = split_text_into_chunks(text, doc_id=c["document_id"])
            all_chunks.extend(chunks)
            
    print(f"Total passage chunks created: {len(all_chunks)}")
    
    print("Loading Sentence Transformer model (all-MiniLM-L6-v2)...")
    embedder = PolicyEmbedder()
    print("Generating chunk embeddings...")
    chunk_embeddings = embedder.encode_chunks(all_chunks)
    print(f"Generated embeddings shape: {chunk_embeddings.shape}")
    
    # Test multiple policy queries
    queries = [
        "criteria for distribution of surface water for domestic and industrial use",
        "water allocation for domestic use",
        "distribution of water entitlements",
        "industrial water requirements",
        "water supply regulations during drought"
    ]
    
    from src.similarity import test_multiple_queries
    query_results = test_multiple_queries(queries, all_chunks, chunk_embeddings, embedder, top_k=3)
    
    for q, res_df in query_results.items():
        print(f"\nQUERY: '{q}' [Corpus Support: {res_df.attrs.get('corpus_support', 'N/A')}]")
        top_row = res_df.iloc[0]
        print(f"  Top Match (Score {top_row['Similarity Score']:.4f}) in [{top_row['Document ID']}]:")
        print(f"  \"{top_row['Matching Text'][:200]}...\"")
        
    from src.visualizer import plot_similarity_comparison
    plot_similarity_comparison(query_results)
        
    return all_chunks, chunk_embeddings, embedder


if __name__ == "__main__":
    extracted = run_stage_1_extraction()
    cleaned = run_stage_2_cleaning()
    trainer, best_k, doc_topics = run_stage_3_lda(cleaned)
    chunks, embeddings, embedder = run_stage_4_embeddings_and_search(cleaned)
