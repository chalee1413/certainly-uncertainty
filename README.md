# Track 2: Uncertainty Quantification in Language Models

## Overview

This project implements and evaluates multiple uncertainty quantification methods for language models, focusing on practical applications where knowing confidence is crucial. The system estimates uncertainty at both token-level and sentence-level across different task types (factual QA, mathematical reasoning).

## Objectives

1. Implement uncertainty estimation techniques for open-source LLMs via Novita API or HuggingFace
2. Evaluate uncertainty quality across different task types
3. Demonstrate practical applications of uncertainty-aware generation
4. Provide rigorous analysis with calibration metrics and visualizations

## Model Backend Options

This project supports three backends. API-based backends use OpenAI-compatible API format
(same structure as OpenAI's API, but calling different endpoints - NOT OpenAI's API):

### Option 1: Novita API (Default, Recommended)

- **Format**: OpenAI-compatible API
- **Pros**: No GPU needed, fast inference, no local model storage
- **Cons**: Requires API key, internet connection, potential API costs
- **Best for**: Users with API access, no GPU available
- **Setup**: Set `MODEL_BACKEND=novita` and `NOVITA_API_KEY=your_key` in `.env`
- **Uses**: Standard `openai` Python library
- **Note**: Default endpoint is `https://api.novita.ai/openai`, default model is `meta-llama/llama-3.1-8b-instruct`

### Option 2: HuggingFace Inference Endpoints (API-based)

- **Format**: OpenAI-compatible API (same as Novita)
- **Pros**: No GPU needed, uses HuggingFace models via API
- **Cons**: Requires HuggingFace endpoint URL and API key
- **Best for**: Users with HuggingFace Inference Endpoints
- **Setup**: Set `MODEL_BACKEND=huggingface_inference`, `HF_INFERENCE_ENDPOINT_URL`, and `HF_API_KEY` in `.env`
- **Uses**: Standard `openai` Python library (same code as Novita!)

### Option 3: HuggingFace Local (For users without API access)

- **Format**: Direct model inference via `transformers` library
- **Pros**: No API key needed, full control, no API costs
- **Cons**: Requires GPU (16GB+ VRAM for 7B models), large model downloads
- **Best for**: Users without API access, with GPU available
- **Setup**: Set `MODEL_BACKEND=huggingface` in `.env`, install HuggingFace requirements
- **Models tested**: `mistralai/Mistral-7B-Instruct-v0.2` (default), `meta-llama/Llama-2-7b-chat-hf`

## Project Structure

```
track_2/
├── README.md                    # This file
├── requirements.txt              # Python dependencies
├── .env.example                 # Environment variable template
├── src/                         # Source code modules
│   ├── models.py                # Novita API integration
│   ├── uncertainty.py           # Uncertainty computation methods
│   ├── evaluation.py            # Evaluation metrics and calibration
│   ├── visualization.py         # Plotting functions
│   └── data_utils.py            # Dataset utilities
├── notebooks/                    # Jupyter notebooks
│   ├── 01_data_preparation.ipynb
│   ├── 02_uncertainty_methods.ipynb
│   ├── 03_evaluation_and_plots.ipynb
│   └── 04_findings_analysis.ipynb
├── data/                        # Datasets
│   ├── raw/                     # Raw datasets
│   └── processed/               # Processed datasets
├── results/                     # Experimental results
│   ├── experiments/             # Results (CSV, JSON)
│   ├── plots/                   # Visualizations
│   └── models/                  # Saved models
└── findings_report.md           # Scientific findings report
```

## Setup Instructions

### Option A: Docker Setup (Recommended)

The easiest way to run this project is using Docker:

1. **Build and run:**
   ```bash
   cd track_2
   docker-compose up --build
   ```

2. **Access Jupyter:**
   - Open browser to `http://localhost:8888`
   - No token required (configured for easy access)

3. **Configure backend:**
   - Copy `.env.example` to `.env`
   - For Novita API: Set `MODEL_BACKEND=novita` and `NOVITA_API_KEY=your_key`
   - For HuggingFace: Set `MODEL_BACKEND=huggingface` (requires GPU, see below)

4. **Run notebooks:**
   - Execute notebooks 01-04 in order
   - Results saved to `results/` directory

**Note**: For HuggingFace backend with GPU, uncomment GPU section in `docker-compose.yml` and ensure NVIDIA Docker runtime is installed.

### Option B: Local Setup

#### 1. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

#### 2. Install Dependencies

**For Novita API (default, no GPU needed):**
```bash
pip install -r requirements.txt
```

**For HuggingFace backend (requires GPU):**
```bash
pip install -r requirements.txt
pip install -r requirements-huggingface.txt
# For GPU support, install PyTorch with CUDA from https://pytorch.org/
```

#### 3. Configure Environment Variables

Create a `.env` file in the `track_2/` directory (copy from `.env.example`):

**For Novita API (default):**
```bash
MODEL_BACKEND=novita
NOVITA_API_KEY=your_actual_api_key_here
NOVITA_API_BASE_URL=https://api.novita.ai
DEFAULT_MODEL=mistral-7b-instruct
```

**For HuggingFace (no API key needed, but requires GPU):**
```bash
MODEL_BACKEND=huggingface
HF_MODEL_NAME=mistralai/Mistral-7B-Instruct-v0.2
```

**Important**: 
- Default backend is `novita` (requires API key)
- HuggingFace backend requires GPU (16GB+ VRAM for 7B models)
- CPU mode for HuggingFace is possible but very slow (not recommended)

### 4. Run Notebooks in Order

Execute notebooks sequentially. Each notebook builds on the previous one:

1. **01_data_preparation.ipynb**: 
   - Load TriviaQA and GSM8K datasets
   - Sample 600 QA examples (3 groups × 200) and 450 Math examples (3 groups × 150) for robustness
   - Preprocess and normalize answers
   - Save processed datasets to `data/processed/`
   - **Expected time**: 5-10 minutes

2. **02_uncertainty_methods.ipynb**: 
   - Test all uncertainty computation methods
   - Verify token-level entropy, NLL, and sampling disagreement
   - **Expected time**: 2-3 minutes

3. **03_evaluation_and_plots.ipynb**: 
   - Run full evaluation pipeline on both tasks
   - Generate predictions with uncertainty metrics
   - Perform calibration analysis (ECE, reliability diagrams)
   - Compute correlations and statistical tests
   - Temperature sensitivity analysis
   - Practical solution exploration (What, When, Why, Fixes, Test & Evaluate)
   - Generate all visualizations
   - **Expected time**: 2-4 hours (depends on API rate limits)
   - **Note**: This notebook makes many API calls. Checkpoints are saved every 25 examples.

4. **04_findings_analysis.ipynb**: 
   - Aggregate all experimental results
   - Generate summary statistics and comparison tables
   - Create final publication-quality visualizations
   - Export findings for report
   - **Expected time**: 5-10 minutes

## Usage

### Running Experiments

Execute notebooks sequentially in Jupyter:

```bash
cd track_2
jupyter notebook notebooks/01_data_preparation.ipynb
```

**Important Notes:**
- Ensure `.env` file is configured with appropriate backend settings before running notebook 03
- For Novita API: Set `NOVITA_API_KEY` in `.env`
- For HuggingFace: Ensure GPU is available and models are downloaded
- Notebook 03 will make many API calls (Novita) or GPU inference (HuggingFace). Monitor usage.
- Checkpoints are automatically saved during evaluation to prevent data loss
- Results are saved to `results/experiments/` and plots to `results/plots/`

### Expected Outputs

After running all notebooks, you should have:

- `data/processed/triviaqa_processed.csv` - Processed QA dataset
- `data/processed/gsm8k_processed.csv` - Processed Math dataset
- `results/experiments/full_results.csv` - Complete evaluation results
- `results/experiments/calibration_results.csv` - Calibration metrics
- `results/experiments/correlation_results.csv` - Correlation analysis
- `results/experiments/threshold_analysis.csv` - Threshold optimization
- `results/experiments/fix_implementation_results.csv` - Solution exploration results
- `results/experiments/fix_evaluation_metrics.json` - Fix effectiveness metrics
- `results/plots/*.png` - All visualizations
- `results/experiments/findings_export.json` - Findings for report
- `results/experiments/findings_summary.md` - Markdown summary

### Key Functions

- **Model Generation**: `src/models.py` - Unified interface for Novita API and HuggingFace
- **Uncertainty Methods**: `src/uncertainty.py` - Token entropy, NLL, sampling disagreement
- **Evaluation**: `src/evaluation.py` - Accuracy, calibration (ECE), statistical tests
- **Visualization**: `src/visualization.py` - Reliability diagrams, uncertainty distributions

## Datasets

- **TriviaQA**: Factual question answering (600 samples: 3 groups × 200 samples for robustness)
- **GSM8K**: Mathematical reasoning (450 samples: 3 groups × 150 samples for robustness)

## Uncertainty Methods

1. **Token-level entropy**: Predictive entropy over next-token distribution
2. **Sequence-level metrics**: Mean entropy, negative log-likelihood (NLL)
3. **Sampling-based disagreement**: Self-consistency with answer entropy and majority proportion
4. **Post-hoc calibration**: Platt scaling and isotonic regression

## Evaluation Metrics

- **Accuracy**: Task-specific correctness (normalized string match for QA, exact number for math)
- **Expected Calibration Error (ECE)**: Measures how well-calibrated uncertainty estimates are
- **Reliability Diagrams**: Visual representation of calibration quality
- **Correlation**: Pearson and Spearman correlation between uncertainty and correctness
- **Statistical Tests**: Mann-Whitney U test for difference in uncertainty between correct/incorrect cases
- **Temperature Sensitivity**: Analysis of how temperature affects uncertainty and accuracy
- **Cost Analysis**: API call counts and computational cost evaluation

## Reproducibility

- Random seeds set in all notebooks (seed=42)
- All hyperparameters documented in notebook 03
- Dependencies versioned in requirements.txt
- Intermediate results saved for debugging
- Checkpoints saved during long-running evaluations
- All results saved to CSV/JSON for analysis

## Practical Solution Framework

Notebook 03 includes a comprehensive solution exploration addressing:

1. **What**: Problem identification (high uncertainty, overconfidence, underconfidence)
2. **When**: Decision threshold optimization (accuracy vs coverage trade-offs)
3. **Why**: Benefits analysis (error prevention, resource optimization, quality improvement)
4. **Fixes**: Implementation strategies (abstention, retry, human review)
5. **Test & Evaluate**: Effectiveness measurement with quantitative metrics

Results from this exploration are integrated into the discussion section of `findings_report.md` with detailed trade-off analysis.

## Citations

All methods and datasets are properly cited following IEEE format. See `findings_report.md` for complete references.

## Testing

Unit tests are available for critical functions. Run tests to verify correctness:

```bash
# Install test dependencies (if not already installed)
pip install pytest pytest-cov

# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_uncertainty.py

# Run with coverage report
pytest tests/ --cov=src --cov-report=html
```

See `tests/README.md` for more details.

## Quick Start

For a step-by-step guide to get started quickly, see `QUICKSTART.md`.

## License

This project is a research project on uncertainty quantification in language models.

