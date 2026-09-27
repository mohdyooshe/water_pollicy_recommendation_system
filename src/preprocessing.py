"""
NLP Preprocessing Pipeline for LDA Topic Modeling.
Performs tokenization, lowercasing, punctuation stripping, stopword filtering with
explicit water-policy term safeguards, short-token filtering, lemmatization,
and builds Bag-of-Words corpus and term dictionary.
"""

import re
from typing import List, Dict, Tuple, Set, Any
from collections import Counter
from config import PRESERVED_WATER_TERMS

# Standard English stopwords fallback
DEFAULT_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't",
    "doing", "don't", "down", "during", "each", "few", "for", "from", "further", "had", "hadn't",
    "has", "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i", "i'd", "i'll",
    "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's", "its", "itself", "let's",
    "me", "more", "most", "mustn't", "my", "myself", "no", "nor", "not", "of", "off", "on",
    "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own",
    "same", "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some",
    "such", "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then",
    "there", "there's", "these", "they", "they'd", "they'll", "they're", "they've", "this",
    "those", "through", "to", "too", "under", "until", "up", "very", "was", "wasn't", "we",
    "we'd", "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when", "when's",
    "where", "where's", "which", "while", "who", "who's", "whom", "why", "why's", "with",
    "won't", "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your",
    "yours", "yourself", "yourselves", "also", "per", "shall", "may", "upon", "said", "one",
    "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "mr", "mrs", "etc"
}

# Try loading NLTK stopwords and lemmatizer if available
try:
    from nltk.corpus import stopwords
    import nltk
    NLTK_STOPWORDS = set(stopwords.words("english"))
except Exception:
    NLTK_STOPWORDS = set()

# Combine stopwords, ensuring water-policy terms are NEVER treated as stopwords
ALL_STOPWORDS = (DEFAULT_STOPWORDS | NLTK_STOPWORDS) - {term.lower() for term in PRESERVED_WATER_TERMS}

# Initialize lemmatizer
try:
    from nltk.stem import WordNetLemmatizer
    LEMMATIZER = WordNetLemmatizer()
    # Test if WordNet resource is accessible
    LEMMATIZER.lemmatize("waters")
    HAS_LEMMATIZER = True
except Exception:
    HAS_LEMMATIZER = False


def simple_lemmatize(word: str) -> str:
    """Heuristic lemmatization fallback if WordNet is unavailable."""
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("es") and len(word) > 4 and not word.endswith("ses"):
        return word[:-2]
    if word.endswith("s") and len(word) > 3 and not word.endswith("ss"):
        return word[:-1]
    if word.endswith("ing") and len(word) > 5:
        return word[:-3]
    if word.endswith("ed") and len(word) > 4:
        return word[:-2]
    return word


def lemmatize_token(token: str) -> str:
    """Lemmatize token using NLTK WordNet or fallback heuristic."""
    if HAS_LEMMATIZER:
        try:
            return LEMMATIZER.lemmatize(token)
        except Exception:
            return simple_lemmatize(token)
    return simple_lemmatize(token)


def tokenize_for_lda(
    text: str,
    min_token_len: int = 3,
    use_lemmatization: bool = True
) -> List[str]:
    """
    NLP Preprocessing pipeline for LDA topic modeling:
      1. Tokenization via regex
      2. Lowercasing
      3. Punctuation stripping
      4. Stopword filtering (with water terminology strictly preserved)
      5. Short token removal (length < min_token_len)
      6. Lemmatization
    """
    if not text or not isinstance(text, str):
        return []

    # Lowercase
    text = text.lower()

    # Extract alphanumeric words (excluding pure numbers)
    raw_tokens = re.findall(r"\b[a-zA-Z]{" + str(min_token_len) + r",}\b", text)

    processed_tokens = []
    for token in raw_tokens:
        # Check against stopwords (guaranteed not to include preserved water policy words)
        if token in ALL_STOPWORDS:
            continue

        # Optional lemmatization
        token = lemmatize_token(token) if use_lemmatization else token

        # Recheck length after lemmatization
        if len(token) >= min_token_len and token not in ALL_STOPWORDS:
            processed_tokens.append(token)

    return processed_tokens


class LDADictionaryCorpus:
    """
    Manages vocabulary dictionary and Bag-of-Words (BoW) representations
    for a document collection.
    """
    def __init__(self, tokenized_docs: List[List[str]], no_below: int = 1, no_above_ratio: float = 0.95):
        self.doc_count = len(tokenized_docs)
        self.doc_freqs: Dict[str, int] = Counter()
        self.term_freqs: Dict[str, int] = Counter()

        for doc in tokenized_docs:
            unique_tokens = set(doc)
            for token in unique_tokens:
                self.doc_freqs[token] += 1
            for token in doc:
                self.term_freqs[token] += 1

        # Filter extreme terms
        max_doc_freq = max(1, int(self.doc_count * no_above_ratio)) if self.doc_count > 1 else self.doc_count + 1
        filtered_vocab = [
            token for token, df in self.doc_freqs.items()
            if df >= no_below and df <= max_doc_freq
        ]

        # Always retain preserved water policy terms if present in corpus
        for term in PRESERVED_WATER_TERMS:
            t_low = term.lower()
            if t_low in self.term_freqs and t_low not in filtered_vocab:
                filtered_vocab.append(t_low)

        filtered_vocab.sort()
        self.token2id: Dict[str, int] = {token: idx for idx, token in enumerate(filtered_vocab)}
        self.id2token: Dict[int, str] = {idx: token for token, idx in self.token2id.items()}
        self.vocab_size = len(self.token2id)

    def doc2bow(self, doc_tokens: List[str]) -> List[Tuple[int, int]]:
        """Converts a tokenized document into a Bag-of-Words (term_id, count) list."""
        counts = Counter(doc_tokens)
        bow = []
        for token, count in counts.items():
            if token in self.token2id:
                bow.append((self.token2id[token], count))
        bow.sort(key=lambda x: x[0])
        return bow

    def create_corpus(self, tokenized_docs: List[List[str]]) -> List[List[Tuple[int, int]]]:
        """Converts a list of tokenized documents into a BoW corpus."""
        return [self.doc2bow(doc) for doc in tokenized_docs]
