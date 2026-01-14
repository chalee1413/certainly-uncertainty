# Quick Start Guide

## Prerequisites

1. Python 3.8+ installed
2. Novita API key (get from https://novita.ai)
3. Jupyter notebook installed

## Setup (5 minutes)

```bash
# 1. Navigate to project directory
cd track_2

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure API key
# Create .env file with:
echo "NOVITA_API_KEY=your_api_key_here" > .env
# Or manually create .env file and add: NOVITA_API_KEY=your_key

# 5. Start Jupyter
jupyter notebook
```

## Running Experiments

### Step 1: Data Preparation (5-10 min)
Open and run `notebooks/01_data_preparation.ipynb`
- Downloads and processes TriviaQA and GSM8K datasets
- Samples 150 QA examples and 100 Math examples
- Saves processed data to `data/processed/`

### Step 2: Test Uncertainty Methods (2-3 min)
Open and run `notebooks/02_uncertainty_methods.ipynb`
- Tests all uncertainty computation functions
- Verifies token-level entropy, NLL, and sampling disagreement
- Quick sanity check before full evaluation

### Step 3: Full Evaluation (2-4 hours)
Open and run `notebooks/03_evaluation_and_plots.ipynb`
- **IMPORTANT**: This makes many API calls. Monitor your usage.
- Processes all examples through the model
- Computes uncertainty metrics, calibration, correlations
- Performs temperature sensitivity analysis
- Implements practical solution exploration
- Generates all visualizations
- **Checkpoints**: Saves progress every 25 examples

**Sections in this notebook:**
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

### Step 4: Findings Analysis (5-10 min)
Open and run `notebooks/04_findings_analysis.ipynb`
- Aggregates all results from notebook 03
- Generates summary statistics and comparison tables
- Creates final publication-quality visualizations
- Exports findings for report

## Expected Outputs

After completing all notebooks, check:

```
results/
├── experiments/
│   ├── full_results.csv              # Complete evaluation results
│   ├── qa_results.csv                # QA task results
│   ├── math_results.csv              # Math task results
│   ├── calibration_results.csv       # Calibration metrics
│   ├── correlation_results.csv       # Correlation analysis
│   ├── threshold_analysis.csv        # Threshold optimization
│   ├── fix_implementation_results.csv # Solution exploration
│   ├── fix_evaluation_metrics.json   # Fix effectiveness
│   ├── findings_export.json          # Findings for report
│   └── findings_summary.md           # Markdown summary
└── plots/
    ├── reliability_*.png             # Calibration diagrams
    ├── distribution_*.png             # Uncertainty distributions
    ├── scatter_*.png                  # Correlation plots
    ├── temperature_sensitivity.png    # Temperature analysis
    └── example_*.png                  # Qualitative examples
```

## Troubleshooting

### API Key Issues
- Ensure `.env` file is in `track_2/` directory
- Variable name must be exactly `NOVITA_API_KEY`
- Check API key is valid and has sufficient credits

### Import Errors
- Activate virtual environment: `source venv/bin/activate`
- Reinstall dependencies: `pip install -r requirements.txt`

### Out of Memory
- Reduce dataset sizes in notebook 01
- Process tasks separately (comment out one task in notebook 03)

### API Rate Limits
- Increase `api_delay` in HYPERPARAMS (notebook 03)
- Checkpoints allow resuming from last saved point

### Missing Results
- Ensure notebooks run in order (01 → 02 → 03 → 04)
- Check that notebook 03 completed successfully
- Verify `results/experiments/` directory exists

## Next Steps

After experiments complete:
1. Review `results/experiments/findings_summary.md` for key findings
2. Check `findings_report.md` for scientific report structure
3. Review plots in `results/plots/` for visualizations
4. Update `findings_report.md` with actual results from experiments

## Questions?

Refer to:
- `README.md` - Full documentation
- `findings_report.md` - Scientific report structure
- `planning_document.md` - Original research plan

