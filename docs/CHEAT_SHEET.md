# Track 2: Uncertainty Quantification Cheat Sheet

**Quick reference guide for Track 2 - Everything you need to know**

---

## Table of Contents

1. [Quick Setup](#quick-setup)
2. [Model Backends](#model-backends)
3. [Uncertainty Methods](#uncertainty-methods)
4. [Evaluation Metrics](#evaluation-metrics)
5. [Key Functions & APIs](#key-functions--apis)
6. [Notebook Workflow](#notebook-workflow)
7. [Datasets](#datasets)
8. [Common Tasks](#common-tasks)
9. [File Structure](#file-structure)
10. [Troubleshooting](#troubleshooting)

---

## Quick Setup

### Environment Variables (.env file)

```bash
# Option 1: Novita API (Default, Recommended)
MODEL_BACKEND=novita
NOVITA_API_KEY=your_key_here
NOVITA_API_BASE_URL=https://api.novita.ai
DEFAULT_MODEL=meta-llama/llama-3.1-8b-instruct

# Option 2: HuggingFace Inference Endpoints
MODEL_BACKEND=huggingface_inference
HF_INFERENCE_ENDPOINT_URL=https://your-endpoint.hf.space
HF_API_KEY=your_hf_key

# Option 3: HuggingFace Local (requires GPU)
MODEL_BACKEND=huggingface
HF_MODEL_NAME=mistralai/Mistral-7B-Instruct-v0.2
```

### Installation

```bash
# Basic (Novita API)
pip install -r requirements.txt

# With HuggingFace support
pip install -r requirements.txt
pip install -r requirements-huggingface.txt
```

### Run Tests

```bash
pytest tests/ -v
pytest tests/test_uncertainty.py -v
pytest tests/test_evaluation.py -v
```

---

## Model Backends

### Backend Comparison

| Backend | Format | GPU Required | API Key | Cost | Best For |
|---------|--------|--------------|---------|------|----------|
| **Novita** | OpenAI-compatible | No | Yes | API costs | Most users |
| **HF Inference** | OpenAI-compatible | No | Yes | API costs | HF endpoint users |
| **HF Local** | Direct inference | Yes (16GB+) | No | Free | No API access |

### Backend Selection

```python
from src.models import load_model_client

# Auto-detect from .env
config = load_model_client()

# Explicit selection
config = load_model_client(backend='novita')
config = load_model_client(backend='huggingface')
config = load_model_client(backend='huggingface_inference')
```

### Generating Text

```python
from src.models import generate_with_uncertainty, generate_multiple_samples

# Single generation with log-probs
result = generate_with_uncertainty(
    prompt="What is the capital of France?",
    temperature=0.7,
    max_tokens=512,
    return_logprobs=True,  # For entropy/NLL
    config=config
)
# Returns: {'text': '...', 'tokens': [...], 'log_probs': [...]}

# Multiple samples (for self-consistency)
samples = generate_multiple_samples(
    prompt="What is 2+2?",
    num_samples=5,  # K=5
    temperature=0.7,
    config=config
)
# Returns: List[str] of 5 samples
```

---

## Uncertainty Methods

### 1. Token-Level Entropy

**Formula**: $H_t = -\sum_{i=1}^{|V|} p_{t,i} \log p_{t,i}$

**Implementation**:
```python
from src.uncertainty import compute_token_entropy
import numpy as np

logits = np.array([5.2, 1.1, 0.8, 0.5])  # Full logits distribution
entropy = compute_token_entropy(logits)
```

**Note**: Requires full logits (not available from all APIs). We use approximation: `-log(p_chosen)` when only log-probs available.

### 2. Sequence-Level Metrics

**Mean Entropy**: $U_{\text{mean}} = \frac{1}{T} \sum_{t=1}^{T} H_t$

**NLL (Negative Log-Likelihood)**: $U_{NLL} = -\frac{1}{T} \sum_{t=1}^{T} \log p(y_t | y_{<t}, x)$

**Implementation**:
```python
from src.uncertainty import compute_mean_entropy, compute_nll

# From token entropies
token_entropies = [2.5, 3.0, 2.8]
mean_ent = compute_mean_entropy(token_entropies)

# From log-probabilities (exact)
log_probs = [-0.5, -0.3, -0.4]  # From API
nll = compute_nll(log_probs, normalize=True)
```

**Key Point**: NLL is computed exactly from log-probs. Mean entropy uses approximation when full logits unavailable.

### 3. Sampling-Based Disagreement

**Metrics**:
- **Disagreement Rate**: $D = 1 - \frac{\max(\text{freq})}{K}$
- **Answer Entropy**: $H_{\text{answer}} = -\sum_i p_i \log p_i$
- **Majority Probability**: $P_{\text{majority}} = \frac{\max(\text{freq})}{K}$

**Implementation**:
```python
from src.uncertainty import compute_sampling_disagreement

samples = ["42", "42", "43", "42", "44"]
def extract_answer(text):
    import re
    return re.findall(r'\d+', text)[-1] if re.findall(r'\d+', text) else ""

metrics = compute_sampling_disagreement(samples, extract_answer)
# Returns: {
#   'disagreement_rate': 0.6,
#   'answer_entropy': 1.332,
#   'majority_prob': 0.6,
#   'num_unique': 3,
#   'num_samples': 5
# }
```

**Typical K values**:
- K=3: Fast testing
- K=5: Default for evaluation
- K=10: Robust final evaluation

---

## Evaluation Metrics

### Accuracy

```python
from src.evaluation import compute_accuracy

predictions = ["Paris", "London", "Berlin"]
ground_truth = ["Paris", "London", "Beijing"]
accuracy, correctness = compute_accuracy(predictions, ground_truth, task_type="qa")
# Returns: (0.667, [1, 1, 0])
```

**Task-specific**:
- **QA**: Normalized string match (lowercase, strip, remove punctuation)
- **Math**: Exact numerical match

### Expected Calibration Error (ECE)

**Formula**: $\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} |\text{acc}(B_m) - \text{conf}(B_m)|$

**Implementation**:
```python
from src.evaluation import compute_ece, uncertainty_to_confidence

uncertainty_scores = np.array([2.5, 1.0, 3.0, 0.8])
correctness = np.array([0, 1, 0, 1])

confidence = uncertainty_to_confidence(uncertainty_scores)
ece_result = compute_ece(confidence, correctness, num_bins=10)
# Returns: {'ece': 0.15, 'ece_ci_lower': 0.12, 'ece_ci_upper': 0.18}
```

### Correlation

```python
from src.evaluation import compute_correlation

uncertainty = np.array([2.5, 1.0, 3.0, 0.8])
correctness = np.array([0, 1, 0, 1])

corr = compute_correlation(uncertainty, correctness)
# Returns: {
#   'pearson_r': -0.85,
#   'pearson_p': 0.001,
#   'spearman_r': -0.90,
#   'spearman_p': 0.0005,
#   'pearson_ci_lower': -0.92,
#   'pearson_ci_upper': -0.78
# }
```

**Expected**: Negative correlation (higher uncertainty → lower correctness)

### Statistical Tests

```python
from src.evaluation import statistical_test

uncertainty_correct = np.array([0.8, 1.0, 1.2])
uncertainty_incorrect = np.array([2.5, 3.0, 2.8])

result = statistical_test(uncertainty_correct, uncertainty_incorrect, test_type='mannwhitney')
# Returns: {
#   'statistic': 0.0,
#   'pvalue': 0.05,
#   'effect_size': 2.5,  # Cohen's d
#   'effect_interpretation': 'large',
#   'mean_difference': 1.7,
#   'bootstrap_ci_lower': 1.2,
#   'bootstrap_ci_upper': 2.2
# }
```

### Calibration Methods

```python
from src.evaluation import platt_scaling, isotonic_calibration

# Training data
train_scores = np.array([0.3, 0.4, 0.5, 0.6, 0.7])
train_labels = np.array([1, 1, 1, 0, 0])  # 1=correct, 0=incorrect

# Test data
test_scores = np.array([0.5, 0.6, 0.7])

# Platt scaling (parametric)
calibrated_platt = platt_scaling(train_scores, train_labels, test_scores)

# Isotonic regression (non-parametric)
calibrated_isotonic = isotonic_calibration(train_scores, train_labels, test_scores)
```

---

## Key Functions & APIs

### Model Functions (`src/models.py`)

| Function | Purpose | Returns |
|----------|---------|---------|
| `load_model_client(backend)` | Initialize model client | Config dict |
| `generate_with_uncertainty(prompt, return_logprobs)` | Single generation | `{'text', 'tokens', 'log_probs'}` |
| `generate_multiple_samples(prompt, num_samples)` | K samples for self-consistency | `List[str]` |
| `extract_answer(text, task_type)` | Extract answer from text | `str` |
| `format_prompt(question, task_type)` | Format prompt consistently | `str` |

### Uncertainty Functions (`src/uncertainty.py`)

| Function | Input | Output |
|----------|-------|--------|
| `compute_token_entropy(logits)` | Full logits array | `float` (entropy) |
| `compute_mean_entropy(token_entropies)` | List of entropies | `float` (mean) |
| `compute_nll(log_probs, normalize)` | List of log-probs | `float` (NLL) |
| `compute_sampling_disagreement(samples, extract_fn)` | Samples + extractor | `Dict` with metrics |

### Evaluation Functions (`src/evaluation.py`)

| Function | Purpose | Returns |
|----------|---------|---------|
| `compute_accuracy(preds, gold, task_type)` | Task-specific accuracy | `(accuracy, correctness_list)` |
| `uncertainty_to_confidence(uncertainty)` | Convert to [0,1] confidence | `np.ndarray` |
| `compute_ece(confidence, correctness)` | Calibration error | `Dict` with ECE + CI |
| `compute_correlation(uncertainty, correctness)` | Pearson/Spearman | `Dict` with r, p, CI |
| `statistical_test(uncorrect, ucorrect)` | Mann-Whitney U test | `Dict` with stats |
| `platt_scaling(train_scores, train_labels, test_scores)` | Logistic calibration | `np.ndarray` |
| `isotonic_calibration(train_scores, train_labels, test_scores)` | Non-parametric calibration | `np.ndarray` |

### Visualization Functions (`src/visualization.py`)

| Function | Purpose | Saves to |
|----------|---------|----------|
| `plot_reliability_diagram(confidence, accuracy, ece)` | Calibration plot | `results/plots/reliability_*.png` |
| `plot_uncertainty_distribution(u_correct, u_incorrect)` | Violin/box/hist | `results/plots/distribution_*.png` |
| `plot_uncertainty_scatter(uncertainty, correctness)` | Correlation plot | `results/plots/scatter_*.png` |
| `plot_token_entropy_heatmap(text, token_entropies)` | Token-level heatmap | `results/plots/heatmap_*.png` |
| `visualize_sample_agreement(samples, answers, frequencies)` | Agreement patterns | `results/plots/agreement_*.png` |

### Data Functions (`src/data_utils.py`)

| Function | Purpose | Returns |
|----------|---------|---------|
| `load_triviaqa(split, num_samples, seed)` | Load TriviaQA | `List[Tuple[str, str]]` |
| `load_gsm8k(split, num_samples, seed)` | Load GSM8K | `List[Tuple[str, float]]` |
| `normalize_answer(answer, task_type)` | Normalize for evaluation | `str` |
| `save_processed_dataset(data, filepath, task_type)` | Save to CSV | None |
| `load_processed_dataset(filepath, task_type)` | Load from CSV | `List[Tuple]` |

### RAG Functions (`src/rag_features.py`)

| Function | Purpose | Returns |
|----------|---------|---------|
| `compute_retrieval_scores(retrieved_passages, query)` | Summary stats | `Dict` with mean/max/std |
| `compute_answer_evidence_similarity(answer, top_passage)` | Cosine similarity | `float` [0,1] |
| `detect_evidence_conflict(retrieved_passages, extract_fn)` | Conflict detection | `int` (0 or 1) |

---

## Notebook Workflow

### Execution Order

```
01_data_preparation.ipynb
  ↓ (5-10 min)
02_uncertainty_methods.ipynb
  ↓ (2-3 min)
03_evaluation_and_plots.ipynb
  ↓ (2-4 hours, many API calls)
04_findings_analysis.ipynb
  ↓ (5-10 min)
findings_report.md (populate with results)
```

### Notebook 01: Data Preparation

**Purpose**: Load and preprocess datasets

**Key Steps**:
1. Load TriviaQA (600 samples: 3 groups × 200)
2. Load GSM8K (450 samples: 3 groups × 150)
3. Normalize answers
4. Save to `data/processed/`

**Outputs**:
- `data/processed/triviaqa_processed.csv`
- `data/processed/gsm8k_processed.csv`

### Notebook 02: Uncertainty Methods Testing

**Purpose**: Verify uncertainty computation functions

**Key Steps**:
1. Test token entropy with sample logits
2. Test mean entropy and NLL
3. Test sampling disagreement
4. Verify mathematical correctness

**Outputs**: Console output showing test results

### Notebook 03: Evaluation and Plots

**Purpose**: Full evaluation pipeline

**Sections**:
1. Setup and Configuration
2. Helper Functions
3. QA Task Evaluation
4. Math Task Evaluation
5. Calibration Analysis
6. Correlation and Statistical Analysis
7. Qualitative Examples
8. Temperature Sensitivity Analysis
9. Practical Solution Exploration (What, When, Why, Fixes, Test & Evaluate)
10. Final Results Summary

**Hyperparameters**:
```python
HYPERPARAMS = {
    'temperature': 0.7,
    'max_tokens': 512,
    'num_samples': 5,  # K=5 for self-consistency
    'api_delay': 0.1,  # Seconds between API calls
}
```

**Checkpoints**: Saves progress every 25 examples

**Outputs**:
- `results/experiments/full_results.csv`
- `results/experiments/calibration_results.csv`
- `results/experiments/correlation_results.csv`
- `results/experiments/threshold_analysis.csv`
- `results/experiments/fix_implementation_results.csv`
- `results/plots/*.png`

### Notebook 04: Findings Analysis

**Purpose**: Aggregate and summarize results

**Key Steps**:
1. Load all results from notebook 03
2. Generate summary statistics
3. Create final visualizations
4. Export findings for report

**Outputs**:
- `results/experiments/findings_export.json`
- `results/experiments/findings_summary.md`
- Final publication-quality plots

---

## Datasets

### TriviaQA

- **Type**: Factual question answering
- **Format**: Short answers (≤5 words)
- **Samples**: 600 total (3 groups × 200 for robustness)
- **Evaluation**: Normalized string match
- **File**: `data/processed/triviaqa_processed.csv`
- **Columns**: `question`, `answer`

### GSM8K

- **Type**: Mathematical reasoning
- **Format**: Numerical answers
- **Samples**: 450 total (3 groups × 150 for robustness)
- **Evaluation**: Exact numerical match
- **File**: `data/processed/gsm8k_processed.csv`
- **Columns**: `problem`, `answer`

### Loading Datasets

```python
from src.data_utils import load_processed_dataset

qa_data = load_processed_dataset('data/processed/triviaqa_processed.csv', 'qa')
math_data = load_processed_dataset('data/processed/gsm8k_processed.csv', 'math')
```

---

## Common Tasks

### Task 1: Compute Uncertainty for a Single Example

```python
from src.models import load_model_client, generate_with_uncertainty, generate_multiple_samples
from src.uncertainty import compute_nll, compute_sampling_disagreement
from src.models import extract_answer

config = load_model_client()

# Single-pass (for NLL)
result = generate_with_uncertainty(
    prompt="What is 2+2?",
    return_logprobs=True,
    config=config
)
nll = compute_nll(result['log_probs'], normalize=True)

# Multi-sample (for disagreement)
samples = generate_multiple_samples(
    prompt="What is 2+2?",
    num_samples=5,
    config=config
)
def extract_fn(text):
    return extract_answer(text, 'math')
metrics = compute_sampling_disagreement(samples, extract_fn)
```

### Task 2: Evaluate Uncertainty Quality

```python
from src.evaluation import compute_correlation, statistical_test
import numpy as np

# Assume we have uncertainty scores and correctness
uncertainty = np.array([2.5, 1.0, 3.0, 0.8, 2.2])
correctness = np.array([0, 1, 0, 1, 0])  # 1=correct, 0=incorrect

# Correlation
corr = compute_correlation(uncertainty, correctness)
print(f"Pearson r = {corr['pearson_r']:.3f}, p = {corr['pearson_p']:.3f}")

# Statistical test
uncertainty_correct = uncertainty[correctness == 1]
uncertainty_incorrect = uncertainty[correctness == 0]
test_result = statistical_test(uncertainty_correct, uncertainty_incorrect)
print(f"p-value = {test_result['pvalue']:.3f}, effect size = {test_result['effect_size']:.3f}")
```

### Task 3: Calibrate Uncertainty Scores

```python
from src.evaluation import platt_scaling, compute_ece, uncertainty_to_confidence
import numpy as np
from sklearn.model_selection import train_test_split

# Split data
train_unc, test_unc, train_corr, test_corr = train_test_split(
    uncertainty, correctness, test_size=0.3, random_state=42
)

# Convert to confidence
train_conf = uncertainty_to_confidence(train_unc)
test_conf = uncertainty_to_confidence(test_unc)

# Calibrate
calibrated = platt_scaling(train_conf, train_corr, test_conf)

# Evaluate calibration
ece_result = compute_ece(calibrated, test_corr, num_bins=10)
print(f"ECE after calibration: {ece_result['ece']:.4f}")
```

### Task 4: Visualize Uncertainty

```python
from src.visualization import (
    plot_reliability_diagram,
    plot_uncertainty_distribution,
    plot_uncertainty_scatter
)

# Reliability diagram
plot_reliability_diagram(
    confidence=calibrated,
    accuracy=test_corr,
    ece=ece_result['ece'],
    method_name="Platt Scaling",
    save_path="results/plots/reliability_platt.png"
)

# Distribution comparison
uncertainty_correct = uncertainty[correctness == 1]
uncertainty_incorrect = uncertainty[correctness == 0]
plot_uncertainty_distribution(
    uncertainty_correct,
    uncertainty_incorrect,
    method_name="Token Entropy",
    save_path="results/plots/distribution_entropy.png"
)

# Scatter plot
plot_uncertainty_scatter(
    uncertainty,
    correctness,
    method_name="Token Entropy",
    correlation=corr,
    save_path="results/plots/scatter_entropy.png"
)
```

### Task 5: Run Full Evaluation Pipeline

```python
# See notebook 03_evaluation_and_plots.ipynb for complete implementation
# Key function: evaluate_single_example()

from src.models import load_model_client, format_prompt, extract_answer
from src.uncertainty import compute_nll, compute_sampling_disagreement
from src.evaluation import compute_accuracy

def evaluate_single_example(question, gold_answer, task_type, config, hyperparams):
    prompt = format_prompt(question, task_type)
    
    # Single-pass for NLL
    result = generate_with_uncertainty(
        prompt=prompt,
        return_logprobs=True,
        config=config,
        **hyperparams
    )
    nll = compute_nll(result['log_probs']) if result['log_probs'] else None
    
    # Multi-sample for disagreement
    samples = generate_multiple_samples(
        prompt=prompt,
        num_samples=hyperparams['num_samples'],
        config=config
    )
    def extract_fn(text):
        return extract_answer(text, task_type)
    disagreement = compute_sampling_disagreement(samples, extract_fn)
    
    # Majority answer
    answers = [extract_fn(s) for s in samples]
    pred_answer = max(set(answers), key=answers.count)
    
    # Correctness
    _, correct_list = compute_accuracy([pred_answer], [gold_answer], task_type)
    correct = correct_list[0]
    
    return {
        'pred_answer': pred_answer,
        'correct': correct,
        'nll': nll,
        'disagreement_rate': disagreement['disagreement_rate'],
        'answer_entropy': disagreement['answer_entropy'],
        'majority_prob': disagreement['majority_prob']
    }
```

---

## File Structure

```
track_2/
├── README.md                    # Full documentation
├── QUICKSTART.md                # Quick start guide
├── findings_report.md           # Scientific report template
├── requirements.txt              # Python dependencies
├── requirements-huggingface.txt  # HF-specific dependencies
├── .env.example                 # Environment variable template
│
├── src/                         # Source code
│   ├── models.py                # Model integration (Novita, HF)
│   ├── uncertainty.py           # Uncertainty computation methods
│   ├── evaluation.py            # Evaluation metrics & calibration
│   ├── visualization.py         # Plotting functions
│   ├── data_utils.py            # Dataset loading & preprocessing
│   └── rag_features.py          # RAG-aware uncertainty features
│
├── notebooks/                   # Jupyter notebooks
│   ├── 01_data_preparation.ipynb
│   ├── 02_uncertainty_methods.ipynb
│   ├── 03_evaluation_and_plots.ipynb
│   └── 04_findings_analysis.ipynb
│
├── data/
│   └── processed/               # Processed datasets
│       ├── triviaqa_processed.csv
│       └── gsm8k_processed.csv
│
├── results/                     # Experimental results
│   ├── experiments/            # CSV/JSON results
│   │   ├── full_results.csv
│   │   ├── calibration_results.csv
│   │   ├── correlation_results.csv
│   │   └── findings_export.json
│   └── plots/                   # Visualizations
│       ├── reliability_*.png
│       ├── distribution_*.png
│       └── scatter_*.png
│
├── tests/                       # Unit tests
│   ├── test_uncertainty.py
│   ├── test_evaluation.py
│   ├── test_models.py
│   └── test_data_utils.py
│
└── docs/                        # Documentation
    ├── CHEAT_SHEET.md           # This file
    ├── ARCHITECTURE.pdf
    ├── NOVEL_METHODS_GUIDE.pdf
    ├── METHODOLOGY_DISAGREEMENT.pdf
    └── EXPERIMENTAL_FINDINGS.pdf
```

---

## Troubleshooting

### API Issues

**Problem**: `NOVITA_API_KEY not found`
- **Solution**: Create `.env` file in `track_2/` with `NOVITA_API_KEY=your_key`

**Problem**: `429 Too Many Requests`
- **Solution**: Increase `api_delay` in HYPERPARAMS (notebook 03)

**Problem**: API returns no log-probs
- **Solution**: Some APIs don't support log-probs. Use sampling-based methods instead.

### Import Errors

**Problem**: `ModuleNotFoundError: No module named 'src'`
- **Solution**: Run from `track_2/` directory or add to `sys.path`:
  ```python
  import sys
  sys.path.append('../')
  ```

**Problem**: `ImportError: transformers not available`
- **Solution**: Install HuggingFace requirements:
  ```bash
  pip install -r requirements-huggingface.txt
  ```

### Data Issues

**Problem**: Dataset loading fails
- **Solution**: Install `datasets` library:
  ```bash
  pip install datasets
  ```

**Problem**: Answer normalization inconsistent
- **Solution**: Always use `normalize_answer()` from `src.data_utils` for evaluation

### Performance Issues

**Problem**: Notebook 03 runs too slowly
- **Solutions**:
  - Reduce dataset size in notebook 01
  - Reduce `num_samples` (K) in HYPERPARAMS
  - Process tasks separately (comment out one task)
  - Use faster backend (Novita API vs local HF)

**Problem**: Out of memory (HuggingFace local)
- **Solution**: Use smaller model or switch to API backend

### Results Issues

**Problem**: No results files found
- **Solution**: 
  - Ensure notebook 03 completed successfully
  - Check `results/experiments/` directory exists
  - Verify checkpoints were saved

**Problem**: Results look wrong
- **Solution**:
  - Check that notebooks ran in order (01 → 02 → 03 → 04)
  - Verify `.env` configuration
  - Check random seed consistency (seed=42)

---

## Key Concepts Quick Reference

### Uncertainty Types

- **Aleatoric**: Inherent ambiguity (cannot be reduced)
- **Epistemic**: Limited knowledge (can be reduced with more data)

### Method Categories

- **Single-Pass**: Token entropy, NLL (cheap, requires log-probs)
- **Multi-Sample**: Sampling disagreement (expensive, captures epistemic)

### Calibration

- **ECE**: Expected Calibration Error (lower = better)
- **Platt Scaling**: Parametric (logistic regression)
- **Isotonic Regression**: Non-parametric (more flexible)

### Statistical Tests

- **Mann-Whitney U**: Non-parametric (recommended)
- **t-test**: Parametric (assumes normality)
- **Effect Size**: Cohen's d (small < 0.5, medium < 0.8, large ≥ 0.8)

---

## Probability Measurement Details

### How We Get Probabilities

1. **From API**: Request `logprobs=True` → get log-probabilities of chosen tokens
2. **From HF Local**: Get logits → compute `log_softmax` → extract chosen token's log-prob

### What We Can Compute

| Metric | What We Use | Accuracy |
|--------|-------------|----------|
| **NLL** | Direct log-probs of chosen tokens | **Exact** |
| **Token Entropy** | Approximation: `-log(p_chosen)` | **Approximate** (not true entropy) |

### Limitation

- **We only get log-probs of chosen tokens**, not full logits distribution
- **True entropy requires full vocabulary logits** (50k+ tokens)
- **Our approximation works as uncertainty proxy** but is not true entropy

### Why This Works

- Higher `-log(p)` generally indicates higher uncertainty
- Directionally correct for relative uncertainty comparison
- Sufficient for many practical applications

---

## Hyperparameters Reference

### Default Values (Notebook 03)

```python
HYPERPARAMS = {
    'temperature': 0.7,        # Sampling temperature
    'max_tokens': 512,         # Maximum generation length
    'num_samples': 5,          # K for self-consistency
    'api_delay': 0.1,          # Seconds between API calls
}
```

### Temperature Guidelines

- **Low (0.1-0.3)**: More deterministic, less diverse
- **Medium (0.5-0.7)**: Balanced (default)
- **High (1.0-1.5)**: More diverse, higher disagreement

### Sample Size (K) Guidelines

- **K=3**: Fast testing, basic signal
- **K=5**: Default, good balance
- **K=10**: Robust, better statistical power

---

## Quick Command Reference

```bash
# Setup
cd track_2
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run notebooks
jupyter notebook notebooks/01_data_preparation.ipynb

# Run tests
pytest tests/ -v
pytest tests/test_uncertainty.py::TestTokenEntropy -v

# Check data
python -c "import pandas as pd; df=pd.read_csv('data/processed/triviaqa_processed.csv'); print(len(df))"

# Docker (if available)
docker-compose up --build
```

---

## References

- **Entropy**: Shannon (1948) - A Mathematical Theory of Communication
- **NLL**: Kendall & Gal (2017) - What Uncertainties Do We Need in Bayesian Deep Learning
- **Sampling**: Wang et al. (2023) - Self-Consistency Improves Chain of Thought Reasoning
- **ECE**: Guo et al. (2017) - On Calibration of Modern Neural Networks
- **Calibration**: Niculescu-Mizil & Caruana (2005) - Predicting Good Probabilities

See `findings_report.md` for complete citations.
