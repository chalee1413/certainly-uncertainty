"""
RAG-Aware Uncertainty Features

Lightweight functions to compute retrieval-related uncertainty signals.
These features help quantify uncertainty when using Retrieval-Augmented Generation (RAG).

References:
- RAG: [Lewis et al., 2020] Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks
- Answer-Evidence Alignment: [Oehri et al., 2025] Trusted Uncertainty in Language Models
"""

import numpy as np
from typing import List, Tuple, Dict, Callable, Optional
from collections import Counter


def compute_retrieval_scores(
    retrieved_passages: List[Tuple[str, float]],
    query: str,
) -> Dict[str, float]:
    """
    Compute summary statistics of retrieval relevance scores.
    
    Args:
        retrieved_passages: List of (passage_text, relevance_score) tuples
        query: Query string (used for validation, not computation)
    
    Returns:
        Dictionary with:
        - mean_score: Average relevance score
        - max_score: Maximum relevance score
        - std_score: Standard deviation of scores
        - num_passages: Number of retrieved passages
    """
    if not retrieved_passages:
        return {
            'mean_score': 0.0,
            'max_score': 0.0,
            'std_score': 0.0,
            'num_passages': 0,
        }
    
    scores = [score for _, score in retrieved_passages]
    
    return {
        'mean_score': float(np.mean(scores)),
        'max_score': float(np.max(scores)),
        'std_score': float(np.std(scores)) if len(scores) > 1 else 0.0,
        'num_passages': len(retrieved_passages),
    }


def compute_answer_evidence_similarity(
    answer: str,
    top_passage: str,
    model=None,
) -> float:
    """
    Compute cosine similarity between generated answer and retrieved evidence.
    
    Uses sentence-transformers to embed both answer and passage, then computes
    cosine similarity. Higher similarity indicates better grounding.
    
    Args:
        answer: Generated answer string
        top_passage: Top retrieved passage (evidence)
        model: Optional pre-loaded sentence-transformers model (for efficiency)
    
    Returns:
        Similarity score between 0 and 1 (1 = identical, 0 = unrelated)
    
    Reference:
        [Oehri et al., 2025] Trusted Uncertainty in Language Models
    """
    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError:
        raise ImportError(
            "sentence-transformers not installed. "
            "Install with: pip install sentence-transformers"
        )
    
    # Use lightweight model (no GPU needed)
    if model is None:
        model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Embed answer and passage
    embeddings = model.encode([answer, top_passage])
    answer_emb = embeddings[0].reshape(1, -1)
    passage_emb = embeddings[1].reshape(1, -1)
    
    # Compute cosine similarity
    similarity = cosine_similarity(answer_emb, passage_emb)[0][0]
    
    # Ensure value is in [0, 1] (cosine similarity can be slightly negative)
    return float(max(0.0, min(1.0, similarity)))


def detect_evidence_conflict(
    retrieved_passages: List[Tuple[str, float]],
    answer_extractor_fn: Callable[[str], str],
    min_passages: int = 2,
) -> int:
    """
    Detect if retrieved passages contain conflicting answers.
    
    Extracts candidate answers from each passage and checks if they differ
    significantly. Returns 1 if conflict detected, 0 otherwise.
    
    Args:
        retrieved_passages: List of (passage_text, relevance_score) tuples
        answer_extractor_fn: Function to extract answer from passage text
        min_passages: Minimum number of passages needed to detect conflict
    
    Returns:
        1 if conflict detected, 0 otherwise
    """
    if len(retrieved_passages) < min_passages:
        return 0
    
    # Extract answers from each passage
    extracted_answers = []
    for passage_text, _ in retrieved_passages:
        answer = answer_extractor_fn(passage_text)
        if answer and answer.strip():
            extracted_answers.append(answer.strip().lower())
    
    if len(extracted_answers) < min_passages:
        return 0
    
    # Check if answers differ significantly
    unique_answers = set(extracted_answers)
    
    # If all answers are the same, no conflict
    if len(unique_answers) == 1:
        return 0
    
    # If answers differ, check if it's a significant conflict
    # (not just minor variations like "Paris" vs "Paris, France")
    answer_counts = Counter(extracted_answers)
    most_common_count = answer_counts.most_common(1)[0][1]
    
    # Conflict if no single answer dominates (majority < 60%)
    if most_common_count / len(extracted_answers) < 0.6:
        return 1
    
    return 0

