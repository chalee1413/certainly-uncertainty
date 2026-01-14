# Unit Tests

Unit tests for critical functions in the uncertainty quantification project.

## Philosophy

For scientific research: **No fallbacks, no silent failures**. Tests verify:
- Mathematical correctness
- Edge case handling
- Explicit error behavior

## Running Tests

**IMPORTANT**: Always run tests from the `track_2` directory or use pytest:

```bash
# From track_2 directory (recommended)
cd track_2
pytest tests/ -v

# Run only unit tests (mocked, fast)
pytest tests/ -m "not integration"

# Run integration tests (real API calls - requires credentials)
pytest tests/test_api_integration.py -v

# Or from project root
pytest track_2/tests/ -v
```

**Note**: Tests can also be run directly with Python (they set up paths automatically):
```bash
python3 track_2/tests/test_api_integration.py
```

## Test Structure

### Unit Tests

- `test_uncertainty.py`: Tests for uncertainty quantification methods
- `test_evaluation.py`: Tests for evaluation metrics and calibration
- `test_data_utils.py`: Tests for data loading and preprocessing
- `test_models.py`: Tests for model utility functions

### Integration Tests

- `test_api_integration.py`: Real API connection tests (requires credentials)

## Test Coverage

Tests focus on the most critical functions:
1. Mathematical correctness (entropy, NLL formulas)
2. Edge cases (empty inputs, single values, all same)
3. Task-specific logic (QA vs Math normalization)
4. Error handling (explicit failures, no silent fallbacks)

## Integration Tests

Integration tests make **real API calls** (not mocks). They verify:
- Real API connections work
- Errors are explicit (no silent failures)
- API responses are parsed correctly

If integration tests fail with 404/401 errors, that's expected if:
- API credentials are incorrect
- Model names are wrong
- API endpoints have changed

The important thing: **errors are explicit** (not silently caught), which is correct for scientific research.
