"""
Uncertainty Quantification Methods

This module implements various uncertainty estimation methods:
- Token-level predictive entropy
- Sequence-level uncertainty (mean entropy, NLL)
- Sampling-based disagreement (self-consistency)

References:
- Entropy: [Shannon, 1948] A Mathematical Theory of Communication
- NLL: [Kendall & Gal, 2017] What Uncertainties Do We Need in Bayesian Deep Learning
- Sampling: [Wang et al., 2020] Self-Consistency Improves Chain of Thought Reasoning
"""

import numpy as np
from typing import List, Dict, Optional, Callable
from collections import Counter


def compute_token_entropy(logits: np.ndarray) -> float:
    """
    Compute predictive entropy for a single token.
    
    Formula: H_t = -sum_i p_{t,i} * log(p_{t,i})
    where p_{t,i} is the probability of token i at position t.
    
    Args:
        logits: Token logits (vocabulary-sized vector)
    
    Returns:
        Entropy value (float)
    
    Reference:
        [Shannon, 1948] A Mathematical Theory of Communication
    
    Example:
        >>> logits = np.array([2.0, 1.0, 0.5])
        >>> entropy = compute_token_entropy(logits)
    """
    # Softmax to get probabilities
    exp_logits = np.exp(logits - np.max(logits))  # Numerical stability
    probs = exp_logits / np.sum(exp_logits)
    
    # Compute entropy, handling log(0)
    # Use natural logarithm (base e)
    entropy = -np.sum(probs * np.log(probs + 1e-10))
    
    return float(entropy)


def compute_sequence_entropies(
    log_probs_list: List[float],
) -> List[float]:
    """
    Compute entropy for each token in a sequence from log-probabilities.
    
    Note: This is an approximation. For exact entropy, we need full
    logits distribution. If only log-probs of chosen tokens are available,
    we can't compute true entropy. This function is a placeholder for
    when full logits are available.
    
    Args:
        log_probs_list: List of log-probabilities for each token
    
    Returns:
        List of entropy values (approximate if only log-probs available)
    
    Note:
        If only log-probs of chosen tokens are available (not full logits),
        we cannot compute true entropy. In that case, we use the negative
        log-prob as an uncertainty proxy (higher NLL = higher uncertainty).
    """
    # If we only have log-probs of chosen tokens, we can't compute true entropy
    # Return negative log-probs as uncertainty proxy
    # This is a limitation when using APIs that don't provide full logits
    entropies = [-log_prob for log_prob in log_probs_list]
    return entropies


def compute_mean_entropy(token_entropies: List[float]) -> float:
    """
    Compute mean entropy over token entropies.
    
    Aggregates token-level entropies into sequence-level score.
    
    Args:
        token_entropies: List of entropy values per token
    
    Returns:
        Mean entropy (0.0 if empty list)
    
    Example:
        >>> entropies = [2.5, 3.0, 2.8]
        >>> mean_ent = compute_mean_entropy(entropies)
        >>> print(mean_ent)
        2.766...
    """
    if not token_entropies:
        return 0.0
    return float(np.mean(token_entropies))


def compute_max_entropy(token_entropies: List[float]) -> float:
    """
    Compute maximum entropy over token entropies.
    
    Returns the highest uncertainty token in the sequence.
    
    Args:
        token_entropies: List of entropy values per token
    
    Returns:
        Maximum entropy (0.0 if empty list)
    """
    if not token_entropies:
        return 0.0
    return float(np.max(token_entropies))


def compute_entropy_std(token_entropies: List[float]) -> float:
    """
    Compute standard deviation of token entropies.
    
    Measures variability in uncertainty across tokens.
    
    Args:
        token_entropies: List of entropy values per token
    
    Returns:
        Standard deviation of entropies (0.0 if empty or single token)
    """
    if len(token_entropies) <= 1:
        return 0.0
    return float(np.std(token_entropies))


def compute_nll(log_probs: List[float], normalize: bool = True) -> float:
    """
    Compute length-normalized negative log-likelihood.
    
    Formula: U_NLL = -(1/T) * sum_t log p(y_t | y_{<t}, x)
    where T is sequence length.
    
    Lower NLL indicates higher confidence (model assigns high probability).
    
    Args:
        log_probs: List of log-probabilities for each token in sequence
        normalize: If True, normalize by sequence length
    
    Returns:
        Negative log-likelihood (normalized if normalize=True)
    
    Reference:
        [Kendall & Gal, 2017] What Uncertainties Do We Need in Bayesian 
        Deep Learning for Computer Vision?
    
    Example:
        >>> log_probs = [-0.5, -0.3, -0.4]
        >>> nll = compute_nll(log_probs, normalize=True)
    """
    if not log_probs:
        return float('inf')
    
    # Sum of negative log-probabilities
    sum_neg_log_probs = -np.sum(log_probs)
    
    if normalize:
        # Normalize by sequence length
        nll = sum_neg_log_probs / len(log_probs)
    else:
        nll = sum_neg_log_probs
    
    return float(nll)


def compute_sampling_disagreement(
    samples: List[str],
    extract_answer_fn: Callable[[str], str],
) -> Dict[str, float]:
    """
    Compute sampling-based disagreement metrics from multiple samples.
    
    Generates K samples and measures variability:
    - Disagreement rate: fraction of distinct answers
    - Answer entropy: entropy over answer distribution
    - Majority probability: frequency of most common answer
    
    Args:
        samples: List of K generated text samples
        extract_answer_fn: Function to extract answer from text
                          (task-specific: takes text, returns answer string)
    
    Returns:
        Dictionary with metrics:
        - disagreement_rate: 1 - (max_count / K)
        - answer_entropy: Entropy over answer distribution
        - majority_prob: max_count / K
        - num_unique: Number of unique answers
        - num_samples: K (number of samples)
    
    Reference:
        [Wang et al., 2020] Self-Consistency Improves Chain of Thought 
        Reasoning in Language Models
    
    Example:
        >>> samples = ["42", "42", "43", "42", "44"]
        >>> def extract(x): return x
        >>> metrics = compute_sampling_disagreement(samples, extract)
        >>> print(metrics['disagreement_rate'])
        0.6  # 3 unique answers out of 5
    """
    if not samples:
        return {
            "disagreement_rate": 1.0,
            "answer_entropy": 0.0,
            "majority_prob": 0.0,
            "num_unique": 0,
            "num_samples": 0,
        }
    
    # Extract answers from samples
    answers = [extract_answer_fn(sample) for sample in samples]
    
    # Count answer frequencies
    answer_counts = Counter(answers)
    num_samples = len(answers)
    num_unique = len(answer_counts)
    
    # Compute majority probability
    max_count = max(answer_counts.values())
    majority_prob = max_count / num_samples
    
    # Compute disagreement rate
    disagreement_rate = 1.0 - majority_prob
    
    # Compute answer entropy
    answer_probs = [count / num_samples for count in answer_counts.values()]
    answer_entropy = -np.sum(
        [p * np.log(p + 1e-10) for p in answer_probs if p > 0]
    )
    
    return {
        "disagreement_rate": float(disagreement_rate),
        "answer_entropy": float(answer_entropy),
        "majority_prob": float(majority_prob),
        "num_unique": num_unique,
        "num_samples": num_samples,
    }

