"""
Pytest configuration and shared fixtures.

For scientific research: tests use synthetic data, no API calls.
"""

import numpy as np
import pytest


@pytest.fixture
def sample_logits():
    """Sample logits for testing entropy computation."""
    return {
        'peaked': np.array([10.0, 0.0, 0.0, 0.0]),  # Very confident
        'uniform': np.array([1.0, 1.0, 1.0, 1.0]),  # High uncertainty
        'moderate': np.array([2.0, 1.0, 0.5, 0.0]),  # Moderate uncertainty
    }


@pytest.fixture
def sample_log_probs():
    """Sample log-probabilities for testing NLL."""
    return {
        'high_confidence': [-0.01, -0.02, -0.01],  # High confidence
        'low_confidence': [-5.0, -4.0, -5.0],  # Low confidence
        'moderate': [-0.5, -0.3, -0.4],  # Moderate confidence
    }


@pytest.fixture
def sample_uncertainty_scores():
    """Sample uncertainty scores for testing."""
    return {
        'increasing': np.array([0.1, 0.3, 0.5, 0.7, 0.9]),
        'constant': np.array([0.5, 0.5, 0.5, 0.5, 0.5]),
        'mixed': np.array([0.2, 0.8, 0.3, 0.9, 0.1]),
    }

