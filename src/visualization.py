"""
Visualization Functions for Uncertainty Analysis

This module provides plotting functions for:
- Token-level entropy heatmaps
- Reliability diagrams (calibration)
- Uncertainty distributions
- Scatter plots and correlation visualizations
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Optional, Dict
import os

# Set style for consistent plots
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10


def plot_token_entropy_heatmap(
    text: str,
    token_entropies: List[float],
    save_path: Optional[str] = None,
    title: Optional[str] = None,
) -> None:
    """
    Create heatmap visualization of token-level entropy.
    
    Color-codes each token by its entropy value to visualize
    uncertainty distribution across the generated text.
    
    Args:
        text: Generated text (will be tokenized for visualization)
        token_entropies: List of entropy values per token
        save_path: Path to save figure (if None, displays)
        title: Plot title (optional)
    
    Note:
        If text and token_entropies lengths don't match, uses
        simple word splitting for text.
    """
    # Simple tokenization (split by whitespace)
    # In practice, should use same tokenizer as model
    tokens = text.split()
    
    # Match lengths (truncate if needed)
    min_len = min(len(tokens), len(token_entropies))
    tokens = tokens[:min_len]
    entropies = token_entropies[:min_len]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(max(10, len(tokens) * 0.3), 2))
    
    # Create color map
    cmap = plt.cm.RdYlGn_r  # Red (high entropy) to Green (low entropy)
    colors = [cmap(ent / max(entropies) if max(entropies) > 0 else 0) 
              for ent in entropies]
    
    # Plot tokens with colors
    y_pos = np.arange(len(tokens))
    bars = ax.barh(y_pos, entropies, color=colors)
    
    # Set labels
    ax.set_yticks(y_pos)
    ax.set_yticklabels(tokens, fontsize=8)
    ax.set_xlabel('Entropy', fontsize=10)
    ax.set_title(title or 'Token-Level Entropy Heatmap', fontsize=12)
    
    # Add colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, 
                               norm=plt.Normalize(vmin=0, vmax=max(entropies)))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label('Entropy', rotation=270, labelpad=15)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_reliability_diagram(
    confidence: np.ndarray,
    accuracy: np.ndarray,
    ece: float,
    method_name: str,
    save_path: Optional[str] = None,
    num_bins: int = 10,
) -> None:
    """
    Plot reliability diagram for calibration analysis.
    
    Shows relationship between predicted confidence and empirical accuracy.
    Well-calibrated models should have points close to the diagonal.
    
    Args:
        confidence: Array of confidence scores [0, 1]
        accuracy: Array of empirical accuracies per bin
        ece: Expected Calibration Error value
        method_name: Name of uncertainty method (for title)
        save_path: Path to save figure (if None, displays)
        num_bins: Number of bins used for calibration
    
    Reference:
        [Guo et al., 2017] On Calibration of Modern Neural Networks
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Plot bins
    bin_centers = np.linspace(0, 1, num_bins)
    ax.plot(bin_centers, accuracy, 'o-', linewidth=2, markersize=8, 
            label='Empirical Accuracy', color='blue')
    
    # Plot diagonal (perfect calibration)
    ax.plot([0, 1], [0, 1], '--', linewidth=2, color='gray', 
            label='Perfect Calibration', alpha=0.7)
    
    # Fill area between curves
    ax.fill_between(bin_centers, bin_centers, accuracy, 
                    where=(accuracy <= bin_centers), 
                    alpha=0.3, color='red', label='Overconfidence')
    ax.fill_between(bin_centers, bin_centers, accuracy, 
                    where=(accuracy > bin_centers), 
                    alpha=0.3, color='green', label='Underconfidence')
    
    # Labels and title
    ax.set_xlabel('Confidence', fontsize=12)
    ax.set_ylabel('Empirical Accuracy', fontsize=12)
    ax.set_title(f'Reliability Diagram: {method_name}\nECE = {ece:.4f}', 
                 fontsize=14)
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_uncertainty_distribution(
    uncertainty_correct: np.ndarray,
    uncertainty_incorrect: np.ndarray,
    method_name: str,
    save_path: Optional[str] = None,
    plot_type: str = "violin",
) -> None:
    """
    Plot distribution of uncertainty for correct vs incorrect predictions.
    
    Visualizes whether incorrect predictions have higher uncertainty.
    
    Args:
        uncertainty_correct: Uncertainty scores for correct predictions
        uncertainty_incorrect: Uncertainty scores for incorrect predictions
        method_name: Name of uncertainty method (for title)
        save_path: Path to save figure (if None, displays)
        plot_type: Type of plot ("violin", "box", or "hist")
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    if plot_type == "violin":
        # Violin plot
        data = [uncertainty_correct, uncertainty_incorrect]
        parts = ax.violinplot(data, positions=[0, 1], showmeans=True, showmedians=True)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Correct', 'Incorrect'])
        ax.set_ylabel('Uncertainty', fontsize=12)
        ax.set_title(f'Uncertainty Distribution: {method_name}', fontsize=14)
        
    elif plot_type == "box":
        # Box plot
        data = [uncertainty_correct, uncertainty_incorrect]
        bp = ax.boxplot(data, labels=['Correct', 'Incorrect'], patch_artist=True)
        for patch in bp['boxes']:
            patch.set_facecolor('lightblue')
        ax.set_ylabel('Uncertainty', fontsize=12)
        ax.set_title(f'Uncertainty Distribution: {method_name}', fontsize=14)
        
    elif plot_type == "hist":
        # Histogram
        ax.hist(uncertainty_correct, bins=20, alpha=0.6, label='Correct', 
                color='green', density=True)
        ax.hist(uncertainty_incorrect, bins=20, alpha=0.6, label='Incorrect', 
                color='red', density=True)
        ax.set_xlabel('Uncertainty', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title(f'Uncertainty Distribution: {method_name}', fontsize=14)
        ax.legend()
        
    else:
        raise ValueError(f"Unknown plot_type: {plot_type}. Use 'violin', 'box', or 'hist'")
    
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_uncertainty_scatter(
    uncertainty: np.ndarray,
    correctness: np.ndarray,
    method_name: str,
    save_path: Optional[str] = None,
    correlation: Optional[Dict[str, float]] = None,
) -> None:
    """
    Plot scatter plot of uncertainty vs correctness.
    
    Shows relationship between uncertainty and prediction correctness.
    Negative correlation expected (higher uncertainty -> lower correctness).
    
    Args:
        uncertainty: Array of uncertainty scores
        correctness: Array of binary correctness (1=correct, 0=incorrect)
        method_name: Name of uncertainty method (for title)
        save_path: Path to save figure (if None, displays)
        correlation: Optional dict with correlation metrics (for annotation)
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Scatter plot with jitter for binary correctness
    jitter = np.random.normal(0, 0.02, size=len(correctness))
    correctness_jittered = correctness + jitter
    
    ax.scatter(uncertainty, correctness_jittered, alpha=0.5, s=20)
    
    # Add correlation annotation if provided
    if correlation:
        pearson_r = correlation.get('pearson_r', 0)
        pearson_p = correlation.get('pearson_p', 1)
        text = f"Pearson r = {pearson_r:.3f}\np = {pearson_p:.3f}"
        ax.text(0.05, 0.95, text, transform=ax.transAxes, 
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax.set_xlabel('Uncertainty', fontsize=12)
    ax.set_ylabel('Correctness', fontsize=12)
    ax.set_title(f'Uncertainty vs Correctness: {method_name}', fontsize=14)
    ax.set_ylim([-0.1, 1.1])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['Incorrect', 'Correct'])
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def visualize_sample_agreement(
    samples: List[str],
    answers: List[str],
    frequencies: Dict[str, int],
    save_path: Optional[str] = None,
    title: Optional[str] = None,
) -> None:
    """
    Visualize agreement patterns across multiple samples.
    
    Displays different answer samples with their frequencies
    to show self-consistency patterns.
    
    Args:
        samples: List of generated text samples
        answers: List of extracted answers
        frequencies: Dictionary mapping answers to frequencies
        save_path: Path to save figure (if None, displays)
        title: Plot title (optional)
    """
    fig, ax = plt.subplots(figsize=(10, max(6, len(samples) * 0.5)))
    
    # Sort by frequency
    sorted_answers = sorted(frequencies.items(), key=lambda x: x[1], reverse=True)
    
    # Create bar plot
    answer_labels = [f"{ans} (n={freq})" for ans, freq in sorted_answers]
    frequencies_list = [freq for _, freq in sorted_answers]
    
    y_pos = np.arange(len(answer_labels))
    bars = ax.barh(y_pos, frequencies_list, color='steelblue', alpha=0.7)
    
    # Labels
    ax.set_yticks(y_pos)
    ax.set_yticklabels(answer_labels, fontsize=9)
    ax.set_xlabel('Frequency', fontsize=12)
    ax.set_title(title or 'Sample Agreement Patterns', fontsize=14)
    ax.set_xlim([0, max(frequencies_list) + 1])
    
    # Add value labels on bars
    for i, (bar, freq) in enumerate(zip(bars, frequencies_list)):
        ax.text(freq + 0.1, bar.get_y() + bar.get_height()/2, 
                str(freq), va='center', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

