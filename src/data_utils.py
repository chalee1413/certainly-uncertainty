"""
Dataset Loading and Preprocessing Utilities

This module provides functions for loading datasets (TriviaQA, GSM8K),
preprocessing, and normalizing answers for evaluation.

References:
- TriviaQA: [Joshi et al., 2017] TriviaQA: A Large Scale Distantly Supervised Challenge Dataset
- GSM8K: [Cobbe et al., 2021] Training Verifiers to Solve Math Word Problems
"""

import re
import random
import numpy as np
from typing import List, Tuple, Optional
from datasets import load_dataset
import pandas as pd


def load_triviaqa(
    split: str = "train",
    num_samples: int = 200,
    seed: int = 42,
) -> List[Tuple[str, str]]:
    """
    Load TriviaQA dataset and sample instances.
    
    Loads TriviaQA dataset from HuggingFace datasets library,
    filters for short-answer questions, and samples specified number.
    
    Args:
        split: Dataset split to load ("train", "validation", "test")
        num_samples: Number of instances to sample
        seed: Random seed for reproducibility
    
    Returns:
        List of (question, answer) tuples
    
    Reference:
        [Joshi et al., 2017] TriviaQA: A Large Scale Distantly Supervised 
        Challenge Dataset for Reading Comprehension
    """
    try:
        dataset = load_dataset("trivia_qa", "rc.nocontext", split=split)
    except Exception as e:
        raise ValueError(
            f"Failed to load TriviaQA dataset: {e}. "
            "Make sure 'datasets' library is installed."
        )
    
    # Filter for short answers (single word or short phrase)
    # TriviaQA has answer aliases - we'll use the first one
    questions_answers = []
    
    for item in dataset:
        question = item.get("question", "").strip()
        answer_aliases = item.get("answer", {}).get("aliases", [])
        
        if question and answer_aliases:
            # Use first answer alias
            answer = answer_aliases[0].strip()
            
            # Filter for short answers (less than 5 words)
            if len(answer.split()) <= 5:
                questions_answers.append((question, answer))
    
    # Sample specified number
    random.seed(seed)
    if len(questions_answers) > num_samples:
        sampled = random.sample(questions_answers, num_samples)
    else:
        sampled = questions_answers
        print(
            f"Warning: Only {len(questions_answers)} instances available, "
            f"returning all (requested {num_samples})"
        )
    
    return sampled


def load_gsm8k(
    split: str = "train",
    num_samples: int = 100,
    seed: int = 42,
) -> List[Tuple[str, float]]:
    """
    Load GSM8K dataset and sample problems.
    
    Loads GSM8K dataset from HuggingFace datasets library
    and samples specified number of math problems.
    
    Args:
        split: Dataset split to load ("train", "test")
        num_samples: Number of problems to sample
        seed: Random seed for reproducibility
    
    Returns:
        List of (problem, answer_number) tuples where answer_number is float
    
    Reference:
        [Cobbe et al., 2021] Training Verifiers to Solve Math Word Problems
    """
    try:
        dataset = load_dataset("gsm8k", "main", split=split)
    except Exception as e:
        raise ValueError(
            f"Failed to load GSM8K dataset: {e}. "
            "Make sure 'datasets' library is installed."
        )
    
    problems_answers = []
    
    for item in dataset:
        problem = item.get("question", "").strip()
        answer_text = item.get("answer", "").strip()
        
        if problem and answer_text:
            # Extract numerical answer from answer text
            # GSM8K format: "answer\n\n<number>"
            # Extract last number in the answer
            numbers = re.findall(r"\d+\.?\d*", answer_text)
            if numbers:
                try:
                    answer_num = float(numbers[-1])
                    problems_answers.append((problem, answer_num))
                except ValueError:
                    continue
    
    # Sample specified number
    random.seed(seed)
    if len(problems_answers) > num_samples:
        sampled = random.sample(problems_answers, num_samples)
    else:
        sampled = problems_answers
        print(
            f"Warning: Only {len(problems_answers)} instances available, "
            f"returning all (requested {num_samples})"
        )
    
    return sampled


def normalize_answer(answer: str, task_type: str) -> str:
    """
    Normalize answer for evaluation comparison.
    
    Normalizes answers to enable consistent evaluation:
    - QA: lowercase, strip whitespace, remove punctuation
    - Math: extract number and convert to string
    
    Args:
        answer: Answer string to normalize
        task_type: Type of task ("qa" or "math")
    
    Returns:
        Normalized answer string
    
    Examples:
        >>> normalize_answer("Paris, France", "qa")
        'paris france'
        >>> normalize_answer("42.0", "math")
        '42.0'
    """
    if task_type.lower() == "qa":
        # Lowercase, strip, remove punctuation
        normalized = answer.lower().strip()
        # Remove punctuation except spaces
        normalized = re.sub(r"[^\w\s]", "", normalized)
        # Normalize whitespace
        normalized = " ".join(normalized.split())
        return normalized
    
    elif task_type.lower() == "math":
        # Extract number and return as string
        numbers = re.findall(r"[+-]?\d+\.?\d*", str(answer))
        if numbers:
            try:
                # Convert to float and back to string to normalize format
                num = float(numbers[-1])
                return str(num)
            except ValueError:
                return ""
        return ""
    
    else:
        raise ValueError(f"Unknown task_type: {task_type}. Use 'qa' or 'math'.")


def format_prompt(question: str, task_type: str) -> str:
    """
    Format question consistently for model input.
    
    Creates consistent prompt formatting across experiments.
    This function is kept here for backward compatibility.
    The actual implementation is in models.py.
    
    Args:
        question: Question or problem statement
        task_type: Type of task ("qa" or "math")
    
    Returns:
        Formatted prompt string
    """
    # Import here to avoid circular dependency
    from .models import format_prompt as model_format_prompt
    return model_format_prompt(question, task_type)


def save_processed_dataset(
    data: List[Tuple[str, str]],
    filepath: str,
    task_type: str,
) -> None:
    """
    Save processed dataset to CSV file.
    
    Args:
        data: List of (question, answer) or (problem, answer_num) tuples
        filepath: Path to save CSV file
        task_type: Type of task ("qa" or "math")
    """
    if task_type.lower() == "qa":
        df = pd.DataFrame(data, columns=["question", "answer"])
    elif task_type.lower() == "math":
        df = pd.DataFrame(data, columns=["problem", "answer"])
    else:
        raise ValueError(f"Unknown task_type: {task_type}")
    
    df.to_csv(filepath, index=False)
    print(f"Saved {len(df)} instances to {filepath}")


def load_processed_dataset(filepath: str, task_type: str) -> List[Tuple]:
    """
    Load processed dataset from CSV file.
    
    Args:
        filepath: Path to CSV file
        task_type: Type of task ("qa" or "math")
    
    Returns:
        List of (question, answer) or (problem, answer_num) tuples
    """
    df = pd.read_csv(filepath)
    
    if task_type.lower() == "qa":
        return list(zip(df["question"], df["answer"]))
    elif task_type.lower() == "math":
        return list(zip(df["problem"], df["answer"]))
    else:
        raise ValueError(f"Unknown task_type: {task_type}")


def load_triviaqa_with_context(
    split: str = "train",
    num_samples: int = 500,
    seed: int = 42,
) -> List[Tuple[str, str, List[str]]]:
    """
    Load TriviaQA dataset with context passages for RAG.
    
    Loads TriviaQA dataset with reading comprehension context (rc split),
    which includes evidence passages for each question.
    
    Args:
        split: Dataset split to load ("train", "validation", "test")
        num_samples: Number of instances to sample
        seed: Random seed for reproducibility
    
    Returns:
        List of (question, answer, context_passages) tuples
        where context_passages is a list of evidence passage strings
    
    Reference:
        [Joshi et al., 2017] TriviaQA: A Large Scale Distantly Supervised 
        Challenge Dataset for Reading Comprehension
    """
    try:
        # Load TriviaQA with context (rc split, not rc.nocontext)
        dataset = load_dataset("trivia_qa", "rc", split=split)
    except Exception as e:
        raise ValueError(
            f"Failed to load TriviaQA with context: {e}. "
            "Make sure 'datasets' library is installed."
        )
    
    questions_answers_contexts = []
    
    for item in dataset:
        question = item.get("question", "").strip()
        answer_aliases = item.get("answer", {}).get("aliases", [])
        # TriviaQA rc split has context in different possible fields
        # Try multiple possible field names for context passages
        context_passages = []
        
        # Option 1: entity_pages (Wikipedia pages)
        entity_pages = item.get("entity_pages", {})
        if entity_pages:
            pages = entity_pages.get("wiki_context", [])
            if pages:
                for page in pages:
                    if isinstance(page, dict):
                        text = page.get("text", page.get("title", ""))
                        if text and text.strip():
                            context_passages.append(text.strip())
                    elif isinstance(page, str):
                        if page.strip():
                            context_passages.append(page.strip())
        
        # Option 2: search_results
        search_results = item.get("search_results", {})
        if search_results:
            contexts = search_results.get("search_context", [])
            if contexts:
                for ctx in contexts:
                    if isinstance(ctx, dict):
                        text = ctx.get("text", ctx.get("title", ""))
                        if text and text.strip():
                            context_passages.append(text.strip())
                    elif isinstance(ctx, str):
                        if ctx.strip():
                            context_passages.append(ctx.strip())
        
        # Option 3: evidence (direct evidence field)
        evidence = item.get("evidence", [])
        if evidence:
            for ev in evidence:
                if isinstance(ev, dict):
                    text = ev.get("text", ev.get("title", ""))
                    if text and text.strip():
                        context_passages.append(text.strip())
                elif isinstance(ev, str):
                    if ev.strip():
                        context_passages.append(ev.strip())
        
        if question and answer_aliases:
            answer = answer_aliases[0].strip()
            
            # Filter for short answers (less than 5 words)
            if len(answer.split()) <= 5:
                # Include if we have at least some context, or if no context available
                # (for cases where context might be optional)
                if context_passages or len(context_passages) == 0:
                    # Use empty list if no context found (will fall back to Q-A format)
                    questions_answers_contexts.append((question, answer, context_passages))
    
    # Sample specified number
    random.seed(seed)
    if len(questions_answers_contexts) > num_samples:
        sampled = random.sample(questions_answers_contexts, num_samples)
    else:
        sampled = questions_answers_contexts
        print(
            f"Warning: Only {len(questions_answers_contexts)} instances available, "
            f"returning all (requested {num_samples})"
        )
    
    return sampled


def retrieve_passages_for_qa(
    question: str,
    corpus_passages: List[str],
    top_k: int = 3,
    model=None,
) -> List[Tuple[str, float]]:
    """
    Retrieve top-k passages for a question using dense retrieval.
    
    Uses sentence-transformers to embed question and passages, then computes
    cosine similarity to find most relevant passages.
    
    Args:
        question: Question string
        corpus_passages: List of candidate passage strings
        top_k: Number of top passages to retrieve
        model: Optional pre-loaded sentence-transformers model
    
    Returns:
        List of (passage_text, relevance_score) tuples, sorted by relevance
    """
    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError:
        raise ImportError(
            "sentence-transformers not installed. "
            "Install with: pip install sentence-transformers"
        )
    
    if not corpus_passages:
        return []
    
    # Use lightweight model (no GPU needed)
    if model is None:
        model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Embed question and all passages
    texts = [question] + corpus_passages
    embeddings = model.encode(texts)
    
    question_emb = embeddings[0].reshape(1, -1)
    passage_embs = embeddings[1:]
    
    # Compute similarities
    similarities = cosine_similarity(question_emb, passage_embs)[0]
    
    # Get top-k
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    # Return (passage, score) tuples
    results = [
        (corpus_passages[idx], float(similarities[idx]))
        for idx in top_indices
    ]
    
    return results

