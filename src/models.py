"""
Model Integration: Supports HuggingFace (local/inference) and Novita API

This module provides a unified interface for model inference.

API-based backends (Novita, HuggingFace Inference) use OpenAI-compatible API format.
The openai Python library can be used with any
OpenAI-compatible endpoint by setting a custom base_url.

For scientific research: No fallbacks, no silent failures. Errors are explicit.

Usage:
    # Novita API (default, OpenAI-compatible format, requires API key)
    config = load_model_client(backend='novita')
    
    # HuggingFace Inference Endpoints (OpenAI-compatible format, requires endpoint URL)
    config = load_model_client(backend='huggingface_inference')
    
    # HuggingFace Local (requires GPU, uses transformers library)
    config = load_model_client(backend='huggingface', model_name='mistralai/Mistral-7B-Instruct-v0.2')
"""

import os
import re
import time
import logging
from typing import List, Dict, Optional, Tuple, Any
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# HuggingFace imports (optional, only if using HF backend)
HF_AVAILABLE = False
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    HF_AVAILABLE = True
except ImportError:
    logger.debug("HuggingFace not available. Install with: pip install transformers torch")

# OpenAI-compatible API client (works with Novita, HuggingFace Inference, etc.)
OPENAI_AVAILABLE = False
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    logger.warning("openai library not available. Install with: pip install openai")


# Global model cache for HuggingFace (to avoid reloading)
_hf_model_cache = {}
_hf_tokenizer_cache = {}


def load_model_client(
    backend: str = None,
    model_name: Optional[str] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """
    Initialize model client.
    
    Args:
        backend: "huggingface" (local), "huggingface_inference" (API), or "novita" (default: from env)
        model_name: Model identifier (optional)
        device: Device for HF local models ("auto", "cuda", "cpu")
    
    Returns:
        Configuration dictionary
    """
    # Determine backend from env or default to novita
    if backend is None:
        backend = os.getenv("MODEL_BACKEND", "novita").lower()
    
    if backend == "huggingface":
        return _load_huggingface_client(model_name, device)
    elif backend == "huggingface_inference":
        return _load_huggingface_inference_client(model_name)
    elif backend == "novita":
        return _load_novita_client(model_name)
    else:
        raise ValueError(
            f"Unknown backend: {backend}. Use 'huggingface' (local), "
            f"'huggingface_inference' (API), or 'novita'"
        )


def _load_huggingface_client(
    model_name: Optional[str] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """
    Initialize HuggingFace model client.
    
    Args:
        model_name: HuggingFace model identifier (e.g., "mistralai/Mistral-7B-Instruct-v0.2")
        device: Device to use ("auto", "cuda", "cpu")
    
    Returns:
        Configuration dictionary
    """
    if not HF_AVAILABLE:
        raise ImportError(
            "HuggingFace not available. Install with: pip install transformers torch"
        )
    
    # Get model name from env or use default
    if model_name is None:
        model_name = os.getenv("HF_MODEL_NAME", "mistralai/Mistral-7B-Instruct-v0.2")
    
    # Auto-detect device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            logger.warning(
                "Running on CPU. This will be very slow. "
                "Consider using GPU or Novita API for better performance."
            )
    
    # Load model and tokenizer (with caching)
    if model_name not in _hf_model_cache:
        logger.info(f"Loading HuggingFace model: {model_name} on {device}")
        # No try-except: let errors propagate for debugging
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
            low_cpu_mem_usage=True,
        )
        if device == "cpu":
            model = model.to(device)
        
        _hf_model_cache[model_name] = model
        _hf_tokenizer_cache[model_name] = tokenizer
        logger.info(f"Model loaded successfully on {device}")
    else:
        logger.info(f"Using cached model: {model_name}")
    
    return {
        "backend": "huggingface",
        "model_name": model_name,
        "device": device,
        "model": _hf_model_cache[model_name],
        "tokenizer": _hf_tokenizer_cache[model_name],
    }


def _load_huggingface_inference_client(model_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Initialize HuggingFace Inference Endpoints client.
    
    Args:
        model_name: HuggingFace model name (optional)
    
    Returns:
        Configuration dictionary with OpenAI client
    """
    if not OPENAI_AVAILABLE:
        raise ImportError("openai library not available. Install with: pip install openai")
    
    endpoint_url = os.getenv("HF_INFERENCE_ENDPOINT_URL")
    if not endpoint_url:
        raise ValueError("HF_INFERENCE_ENDPOINT_URL not found in environment variables")
    
    if not endpoint_url.endswith("/v1"):
        endpoint_url = endpoint_url.rstrip("/") + "/v1"
    
    api_key = os.getenv("HF_API_KEY") or os.getenv("HUGGINGFACE_API_KEY")
    client = OpenAI(api_key=api_key, base_url=endpoint_url)
    
    default_model = model_name or os.getenv("HF_MODEL_NAME", "")
    
    return {
        "backend": "huggingface_inference",
        "client": client,
        "model_name": default_model,
    }


def _load_novita_client(model_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Initialize Novita API client.
    
    Args:
        model_name: Novita model name (optional)
    
    Returns:
        Configuration dictionary with OpenAI client
    """
    if not OPENAI_AVAILABLE:
        raise ImportError("openai library not available. Install with: pip install openai")
    
    api_key = os.getenv("NOVITA_API_KEY")
    if not api_key:
        raise ValueError("NOVITA_API_KEY not found in environment variables")
    
    base_url = os.getenv("NOVITA_API_BASE_URL", "https://api.novita.ai/openai")
    default_model = model_name or os.getenv("DEFAULT_MODEL", "meta-llama/llama-3.1-8b-instruct")
    
    client = OpenAI(api_key=api_key, base_url=base_url)
    
    return {
        "backend": "novita",
        "client": client,
        "model_name": default_model,
    }


def load_novita_client() -> Dict[str, Any]:
    """Backward compatibility wrapper."""
    return _load_novita_client()


def generate_with_uncertainty(
    prompt: str,
    model: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 512,
    return_logprobs: bool = False,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Generate text with optional log-probabilities.
    
    Args:
        prompt: Input prompt
        model: Model name (optional)
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        return_logprobs: Whether to request log-probabilities
        config: Optional configuration dict
    
    Returns:
        Dictionary with text, tokens, log_probs
    """
    if config is None:
        # Auto-detect backend from environment
        backend = os.getenv("MODEL_BACKEND", "novita").lower()
        config = load_model_client(backend=backend, model_name=model)
    
    if config["backend"] == "huggingface":
        return _generate_huggingface(
            prompt=prompt,
            config=config,
            temperature=temperature,
            max_tokens=max_tokens,
            return_logprobs=return_logprobs,
        )
    elif config["backend"] in ["novita", "huggingface_inference"]:
        # Both use OpenAI-compatible format
        return _generate_openai_compatible(
            prompt=prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            return_logprobs=return_logprobs,
            config=config,
        )
    else:
        raise ValueError(f"Unknown backend: {config['backend']}")


def _generate_huggingface(
    prompt: str,
    config: Dict[str, Any],
    temperature: float = 0.7,
    max_tokens: int = 512,
    return_logprobs: bool = False,
) -> Dict[str, Any]:
    """Generate text using HuggingFace model."""
    model = config["model"]
    tokenizer = config["tokenizer"]
    device = config["device"]
    
    # Tokenize input
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    # Generate
    with torch.no_grad():
        generate_kwargs = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0,
            "return_dict_in_generate": True,
        }
        
        if temperature > 0:
            generate_kwargs["temperature"] = temperature
        
        if return_logprobs:
            generate_kwargs["output_scores"] = True
        
        outputs = model.generate(**inputs, **generate_kwargs)
    
    # Decode generated text
    generated_ids = outputs.sequences[0]
    input_length = inputs.input_ids.shape[1]
    generated_ids_only = generated_ids[input_length:]
    generated_text = tokenizer.decode(generated_ids_only, skip_special_tokens=True)
    
    result = {
        "text": generated_text,
        "tokens": None,
        "log_probs": None,
    }
    
    # Extract log-probabilities if requested
    if return_logprobs and hasattr(outputs, 'scores') and outputs.scores:
        log_probs = []
        tokens = []
        for i, score_tensor in enumerate(outputs.scores):
            # Get log-probs for the selected token
            probs = torch.nn.functional.log_softmax(score_tensor[0], dim=-1)
            token_id = generated_ids_only[i].item()
            log_prob = probs[token_id].item()
            log_probs.append(log_prob)
            tokens.append(tokenizer.decode([token_id], skip_special_tokens=True))
        
        result["log_probs"] = log_probs
        result["tokens"] = tokens
    
    return result


def _generate_openai_compatible(
    prompt: str,
    model: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 512,
    return_logprobs: bool = False,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Generate text using OpenAI-compatible API format.
    
    Works with Novita, HuggingFace Inference, or any endpoint that follows
    OpenAI's API structure. We are NOT calling OpenAI's API - we are calling
    other endpoints (Novita, HuggingFace) that use the same format.
    
    Args:
        prompt: Input prompt
        model: Model name (uses default from config if None)
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        return_logprobs: Whether to request log-probabilities
        config: Configuration dict with client
    
    Returns:
        Dictionary with text, tokens, log_probs
    
    Raises:
        ValueError: If API response is invalid
        Exception: Any API errors (no fallbacks - fail explicitly)
    """
    if config is None:
        config = _load_novita_client(model)
    
    client = config["client"]
    model_name = model or config.get("model_name")
    
    request_params = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    
    if return_logprobs:
        request_params["logprobs"] = True
        request_params["top_logprobs"] = 5
    
    response = client.chat.completions.create(**request_params)
    
    if not response.choices or len(response.choices) == 0:
        raise ValueError(f"API response has no choices. Full response: {response}")
    
    choice = response.choices[0]
    generated_text = choice.message.content if choice.message else ""
    
    if not generated_text:
        raise ValueError(f"API response has empty content. Full response: {response}")
    
    log_probs = None
    tokens = None
    if return_logprobs and hasattr(choice, 'logprobs') and choice.logprobs:
        logprobs_data = choice.logprobs
        if hasattr(logprobs_data, 'content'):
            tokens = [token.token for token in logprobs_data.content]
            log_probs = [token.logprob for token in logprobs_data.content]
    
    # Don't store full_response to avoid Pydantic serialization warnings
    # If needed for debugging, access the response object directly
    return {
        "text": generated_text,
        "tokens": tokens,
        "log_probs": log_probs,
    }


def generate_multiple_samples(
    prompt: str,
    model: Optional[str] = None,
    num_samples: int = 5,
    temperature: float = 0.7,
    max_tokens: int = 512,
    config: Optional[Dict[str, Any]] = None,
    delay: float = 0.1,
) -> List[str]:
    """
    Generate multiple samples for self-consistency uncertainty estimation.
    
    For scientific research: Failures are explicit - no silent fallbacks.
    If a sample fails, the exception propagates so we can debug.
    
    Args:
        prompt: Input prompt for generation
        model: Model name (uses default from config if None)
        num_samples: Number of samples to generate (K)
        temperature: Sampling temperature (higher = more diverse)
        max_tokens: Maximum tokens per sample
        config: Optional configuration dict
        delay: Delay between API calls (seconds, only used for API backend)
    
    Returns:
        List of generated text samples (exactly num_samples, or raises exception)
    
    Raises:
        Exception: Any error during generation (no fallbacks)
    """
    samples = []
    
    for i in range(num_samples):
        # No try-except: let errors propagate for debugging
        result = generate_with_uncertainty(
            prompt=prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            return_logprobs=False,
            config=config,
        )
        samples.append(result["text"])
        
        # Add delay for API calls only (not needed for local HuggingFace)
        if config:
            backend = config.get("backend", "novita")
            if backend in ["novita", "huggingface_inference"] and i < num_samples - 1:
                time.sleep(delay)
        elif config is None:
            # Auto-detect: if backend is API-based, add delay
            backend = os.getenv("MODEL_BACKEND", "novita").lower()
            if backend in ["novita", "huggingface_inference"] and i < num_samples - 1:
                time.sleep(delay)
    
    if len(samples) != num_samples:
        raise ValueError(
            f"Expected {num_samples} samples but got {len(samples)}. "
            "This should not happen - check for silent failures."
        )
    
    return samples


def extract_answer(text: str, task_type: str) -> str:
    """
    Extract answer from generated text based on task type.
    
    Task-specific answer extraction:
    - QA: Returns the text as-is (normalization happens separately)
    - Math: Extracts numerical answer using regex patterns
    
    Args:
        text: Generated text from model
        task_type: Type of task ("qa" or "math")
    
    Returns:
        Extracted answer string
    
    Examples:
        >>> extract_answer("The answer is 42.", "math")
        '42'
        >>> extract_answer("Paris is the capital.", "qa")
        'Paris is the capital.'
    """
    if task_type.lower() == "math":
        # Extract number from text
        # Look for patterns like "The answer is: 42" or "42" or "= 42"
        patterns = [
            r"(?:The answer is|Answer:|answer is|answer:)\s*:?\s*([+-]?\d+\.?\d*)",
            r"=?\s*([+-]?\d+\.?\d*)",
            r"\b([+-]?\d+\.?\d*)\b",
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1)
        
        # If no pattern matches, try to find any number
        numbers = re.findall(r"[+-]?\d+\.?\d*", text)
        if numbers:
            return numbers[-1]  # Return last number found
        
        # Return empty string if no number found
        return ""
    
    elif task_type.lower() == "qa":
        # For QA, return text as-is (normalization happens in data_utils)
        return text.strip()
    
    else:
        raise ValueError(f"Unknown task_type: {task_type}. Use 'qa' or 'math'.")


def format_prompt(question: str, task_type: str) -> str:
    """
    Format question consistently for model input.
    
    Creates consistent prompt formatting across experiments.
    Math tasks include instruction format for answer extraction.
    
    Args:
        question: Question or problem statement
        task_type: Type of task ("qa" or "math")
    
    Returns:
        Formatted prompt string
    
    Examples:
        >>> format_prompt("What is 2+2?", "math")
        'Solve the following math problem. Provide your answer in the format: The answer is: <number>\\n\\nWhat is 2+2?'
    """
    if task_type.lower() == "math":
        return (
            "Solve the following math problem. "
            "Provide your answer in the format: The answer is: <number>\n\n"
            f"{question}"
        )
    
    elif task_type.lower() == "qa":
        return f"Question: {question}\n\nAnswer:"
    
    else:
        raise ValueError(f"Unknown task_type: {task_type}. Use 'qa' or 'math'.")