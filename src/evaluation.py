"""
Evaluation Metrics and Calibration Methods

This module provides functions for:
- Accuracy computation (task-specific)
- Calibration analysis (ECE, reliability diagrams)
- Post-hoc calibration (Platt scaling, isotonic regression)
- Statistical analysis (correlation, significance tests)

References:
- ECE: [Guo et al., 2017] On Calibration of Modern Neural Networks
- Platt Scaling: [Niculescu-Mizil & Caruana, 2005] Predicting Good Probabilities
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Optional, Dict
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

from .data_utils import normalize_answer


def compute_accuracy(
    predictions: List[str],
    ground_truth: List[str],
    task_type: str,
) -> Tuple[float, List[int]]:
    """
    Compute accuracy with task-specific correctness.
    
    Task-specific evaluation:
    - QA: Normalized string match (lowercase, strip, remove punctuation)
    - Math: Exact numerical match
    
    Args:
        predictions: List of predicted answers
        ground_truth: List of ground truth answers
        task_type: Type of task ("qa" or "math")
    
    Returns:
        Tuple of (accuracy, correctness_list) where:
        - accuracy: Fraction of correct predictions (0.0 to 1.0)
        - correctness_list: Binary list (1=correct, 0=incorrect)
    
    Example:
        >>> preds = ["Paris", "London"]
        >>> gold = ["paris", "Berlin"]
        >>> acc, correct = compute_accuracy(preds, gold, "qa")
        >>> print(acc)
        0.5
    """
    if len(predictions) != len(ground_truth):
        raise ValueError(
            f"Predictions and ground truth must have same length. "
            f"Got {len(predictions)} and {len(ground_truth)}"
        )
    
    correctness = []
    
    for pred, gold in zip(predictions, ground_truth):
        # Normalize both answers
        pred_norm = normalize_answer(pred, task_type)
        gold_norm = normalize_answer(gold, task_type)
        
        # Check if they match
        is_correct = 1 if pred_norm == gold_norm else 0
        correctness.append(is_correct)
    
    accuracy = np.mean(correctness)
    return float(accuracy), correctness


def uncertainty_to_confidence(
    uncertainty_scores: np.ndarray,
) -> np.ndarray:
    """
    Convert uncertainty scores to confidence [0, 1].
    
    Normalizes uncertainty to [0, 1] range, then inverts.
    High uncertainty -> low confidence.
    
    Args:
        uncertainty_scores: Array of uncertainty values (higher = more uncertain)
    
    Returns:
        Array of confidence scores [0, 1] (higher = more confident)
    
    Note:
        Handles edge cases:
        - All same values -> returns 0.5 for all
        - Single value -> returns 1.0
    """
    uncertainty_scores = np.array(uncertainty_scores)
    
    # Handle edge cases
    if len(uncertainty_scores) == 0:
        return np.array([])
    
    if len(uncertainty_scores) == 1:
        return np.array([1.0])
    
    # Check if all values are the same
    if np.allclose(uncertainty_scores, uncertainty_scores[0]):
        return np.ones_like(uncertainty_scores) * 0.5
    
    # Normalize to [0, 1]
    min_val = np.min(uncertainty_scores)
    max_val = np.max(uncertainty_scores)
    
    if max_val == min_val:
        normalized = np.ones_like(uncertainty_scores) * 0.5
    else:
        normalized = (uncertainty_scores - min_val) / (max_val - min_val)
    
    # Invert: high uncertainty -> low confidence
    confidence = 1.0 - normalized
    
    return confidence


def compute_ece(
    confidence_scores: np.ndarray,
    correctness: np.ndarray,
    num_bins: int = 10,
    compute_bootstrap_ci: bool = True,
) -> Dict:
    """
    Compute Expected Calibration Error (ECE).
    
    Formula: ECE = sum_m (|B_m|/n) * |acc(B_m) - conf(B_m)|
    where B_m are bins, acc is accuracy, conf is average confidence.
    
    Args:
        confidence_scores: Array of confidence scores [0, 1]
        correctness: Array of binary correctness (1=correct, 0=incorrect)
        num_bins: Number of bins for calibration (default: 10)
    
    Returns:
        Expected Calibration Error (lower is better, 0 = perfect calibration)
    
    Reference:
        [Guo et al., 2017] On Calibration of Modern Neural Networks
    
    Example:
        >>> conf = np.array([0.9, 0.8, 0.7, 0.6])
        >>> correct = np.array([1, 1, 0, 0])
        >>> ece = compute_ece(conf, correct, num_bins=4)
    """
    confidence_scores = np.array(confidence_scores)
    correctness = np.array(correctness)
    
    if len(confidence_scores) != len(correctness):
        raise ValueError(
            "Confidence and correctness must have same length"
        )
    
    # Bin predictions by confidence
    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    bin_indices = np.digitize(confidence_scores, bin_boundaries) - 1
    # Handle edge case: confidence exactly 1.0 goes to last bin
    bin_indices = np.clip(bin_indices, 0, num_bins - 1)
    
    ece = 0.0
    n = len(confidence_scores)
    
    for bin_idx in range(num_bins):
        # Get predictions in this bin
        bin_mask = bin_indices == bin_idx
        bin_size = np.sum(bin_mask)
        
        if bin_size > 0:
            # Average confidence in bin
            bin_conf = np.mean(confidence_scores[bin_mask])
            
            # Empirical accuracy in bin
            bin_acc = np.mean(correctness[bin_mask])
            
            # Weight by bin size
            bin_weight = bin_size / n
            
            # Add to ECE
            ece += bin_weight * np.abs(bin_acc - bin_conf)
    
    result = {"ece": float(ece)}
    
    # Bootstrap confidence interval for ECE
    if compute_bootstrap_ci and len(confidence_scores) > 20:
        n_bootstrap = 1000
        bootstrap_eces = []
        n = len(confidence_scores)
        
        for _ in range(n_bootstrap):
            # Resample with replacement
            indices = np.random.choice(n, size=n, replace=True)
            boot_conf = confidence_scores[indices]
            boot_corr = correctness[indices]
            
            # Compute ECE on bootstrap sample
            boot_ece = compute_ece(
                boot_conf, boot_corr, num_bins=num_bins, compute_bootstrap_ci=False
            )
            if isinstance(boot_ece, dict):
                bootstrap_eces.append(boot_ece['ece'])
            else:
                bootstrap_eces.append(boot_ece)
        
        if len(bootstrap_eces) > 0:
            bootstrap_eces = np.array(bootstrap_eces)
            result["ece_ci_lower"] = float(np.percentile(bootstrap_eces, 2.5))
            result["ece_ci_upper"] = float(np.percentile(bootstrap_eces, 97.5))
    
    return result


def platt_scaling(
    raw_scores: np.ndarray,
    labels: np.ndarray,
    test_scores: np.ndarray,
) -> np.ndarray:
    """
    Apply Platt scaling (logistic regression) for calibration.
    
    Learns a logistic regression mapping: P(y=1|x) = 1 / (1 + exp(-(w*s + b)))
    where s is the raw score.
    
    Args:
        raw_scores: Training set raw uncertainty/confidence scores
        labels: Training set binary labels (1=correct, 0=incorrect)
        test_scores: Test set raw scores to calibrate
    
    Returns:
        Calibrated probabilities [0, 1]
    
    Reference:
        [Niculescu-Mizil & Caruana, 2005] Predicting Good Probabilities 
        with Supervised Learning
    """
    raw_scores = np.array(raw_scores).reshape(-1, 1)
    labels = np.array(labels)
    test_scores = np.array(test_scores).reshape(-1, 1)
    
    # Fit logistic regression
    calibrator = LogisticRegression()
    calibrator.fit(raw_scores, labels)
    
    # Apply to test set
    calibrated_probs = calibrator.predict_proba(test_scores)[:, 1]
    
    return calibrated_probs


def isotonic_calibration(
    raw_scores: np.ndarray,
    labels: np.ndarray,
    test_scores: np.ndarray,
) -> np.ndarray:
    """
    Apply isotonic regression for non-parametric calibration.
    
    Learns a monotonic step function to map raw scores to calibrated probabilities.
    More flexible than Platt scaling but requires more data.
    
    Args:
        raw_scores: Training set raw uncertainty/confidence scores
        labels: Training set binary labels (1=correct, 0=incorrect)
        test_scores: Test set raw scores to calibrate
    
    Returns:
        Calibrated probabilities [0, 1]
    
    Reference:
        [Guo et al., 2017] On Calibration of Modern Neural Networks
    """
    raw_scores = np.array(raw_scores)
    labels = np.array(labels)
    test_scores = np.array(test_scores)
    
    # Fit isotonic regression
    calibrator = IsotonicRegression(out_of_bounds='clip')
    calibrator.fit(raw_scores, labels)
    
    # Apply to test set
    calibrated_probs = calibrator.transform(test_scores)
    
    return calibrated_probs


def compute_correlation(
    uncertainty: np.ndarray,
    correctness: np.ndarray,
    compute_bootstrap_ci: bool = True,
) -> Dict[str, float]:
    """
    Compute correlation between uncertainty and correctness.
    
    Computes both Pearson (linear) and Spearman (rank) correlations.
    Negative correlation is expected (higher uncertainty -> lower correctness).
    
    Args:
        uncertainty: Array of uncertainty scores
        correctness: Array of binary correctness (1=correct, 0=incorrect)
    
    Returns:
        Dictionary with:
        - pearson_r: Pearson correlation coefficient
        - pearson_p: Pearson p-value
        - spearman_r: Spearman rank correlation coefficient
        - spearman_p: Spearman p-value
    """
    uncertainty = np.array(uncertainty)
    correctness = np.array(correctness)
    
    # Pearson correlation
    pearson_r, pearson_p = stats.pearsonr(uncertainty, correctness)
    
    # Spearman correlation
    spearman_r, spearman_p = stats.spearmanr(uncertainty, correctness)
    
    result = {
        "pearson_r": float(pearson_r),
        "pearson_p": float(pearson_p),
        "spearman_r": float(spearman_r),
        "spearman_p": float(spearman_p),
    }
    
    # Bootstrap confidence intervals for correlations
    if compute_bootstrap_ci and len(uncertainty) > 10:
        n_bootstrap = 1000
        pearson_boot = []
        spearman_boot = []
        n = len(uncertainty)
        
        for _ in range(n_bootstrap):
            # Resample with replacement
            indices = np.random.choice(n, size=n, replace=True)
            boot_unc = uncertainty[indices]
            boot_corr = correctness[indices]
            
            # Compute correlations on bootstrap sample
            try:
                p_r, _ = stats.pearsonr(boot_unc, boot_corr)
                s_r, _ = stats.spearmanr(boot_unc, boot_corr)
                pearson_boot.append(p_r)
                spearman_boot.append(s_r)
            except:
                pass
        
        if len(pearson_boot) > 0:
            pearson_boot = np.array(pearson_boot)
            result["pearson_ci_lower"] = float(np.percentile(pearson_boot, 2.5))
            result["pearson_ci_upper"] = float(np.percentile(pearson_boot, 97.5))
        
        if len(spearman_boot) > 0:
            spearman_boot = np.array(spearman_boot)
            result["spearman_ci_lower"] = float(np.percentile(spearman_boot, 2.5))
            result["spearman_ci_upper"] = float(np.percentile(spearman_boot, 97.5))
    
    return result


def statistical_test(
    uncertainty_correct: np.ndarray,
    uncertainty_incorrect: np.ndarray,
    test_type: str = "mannwhitney",
) -> Dict[str, float]:
    """
    Perform statistical test for difference in uncertainty between correct/incorrect.
    
    Tests whether incorrect predictions have significantly higher uncertainty.
    
    Args:
        uncertainty_correct: Uncertainty scores for correct predictions
        uncertainty_incorrect: Uncertainty scores for incorrect predictions
        test_type: Type of test ("mannwhitney" or "ttest")
    
    Returns:
        Dictionary with:
        - statistic: Test statistic
        - pvalue: p-value
        - effect_size: Effect size (difference in means)
    """
    uncertainty_correct = np.array(uncertainty_correct)
    uncertainty_incorrect = np.array(uncertainty_incorrect)
    
    if test_type.lower() == "mannwhitney":
        # Mann-Whitney U test (non-parametric)
        statistic, pvalue = stats.mannwhitneyu(
            uncertainty_incorrect,
            uncertainty_correct,
            alternative='greater'  # Test if incorrect > correct
        )
    elif test_type.lower() == "ttest":
        # Independent t-test (parametric, assumes normality)
        statistic, pvalue = stats.ttest_ind(
            uncertainty_incorrect,
            uncertainty_correct,
            alternative='greater'
        )
    else:
        raise ValueError(f"Unknown test_type: {test_type}. Use 'mannwhitney' or 'ttest'")
    
    # Effect size: Cohen's d
    pooled_std = np.sqrt(
        (np.var(uncertainty_incorrect, ddof=1) + np.var(uncertainty_correct, ddof=1)) / 2
    )
    if pooled_std == 0:
        cohens_d = 0.0
    else:
        cohens_d = (np.mean(uncertainty_incorrect) - np.mean(uncertainty_correct)) / pooled_std
    
    # Effect size interpretation
    if abs(cohens_d) < 0.2:
        effect_interpretation = 'negligible'
    elif abs(cohens_d) < 0.5:
        effect_interpretation = 'small'
    elif abs(cohens_d) < 0.8:
        effect_interpretation = 'medium'
    else:
        effect_interpretation = 'large'
    
    # Bootstrap confidence interval for mean difference
    mean_diff = np.mean(uncertainty_incorrect) - np.mean(uncertainty_correct)
    n_bootstrap = 1000
    bootstrap_diffs = []
    n_incorrect, n_correct = len(uncertainty_incorrect), len(uncertainty_correct)
    
    for _ in range(n_bootstrap):
        # Resample with replacement
        boot_incorrect = np.random.choice(uncertainty_incorrect, size=n_incorrect, replace=True)
        boot_correct = np.random.choice(uncertainty_correct, size=n_correct, replace=True)
        boot_diff = np.mean(boot_incorrect) - np.mean(boot_correct)
        bootstrap_diffs.append(boot_diff)
    
    bootstrap_diffs = np.array(bootstrap_diffs)
    ci_lower = np.percentile(bootstrap_diffs, 2.5)
    ci_upper = np.percentile(bootstrap_diffs, 97.5)
    
    return {
        "statistic": float(statistic),
        "pvalue": float(pvalue),
        "effect_size": float(cohens_d),
        "effect_interpretation": effect_interpretation,
        "mean_difference": float(mean_diff),
        "bootstrap_ci_lower": float(ci_lower),
        "bootstrap_ci_upper": float(ci_upper),
    }

