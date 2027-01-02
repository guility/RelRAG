"""Tests for embedding response contracts."""

import pytest

from relrag.application.use_cases.embedding_validation import validate_embedding_batch


def test_accepts_matching_embedding_batch() -> None:
    validate_embedding_batch([[0.1] * 1024], expected_count=1, expected_dimensions=1024)


def test_rejects_provider_dimension_mismatch() -> None:
    with pytest.raises(ValueError, match="expected 1024, got 1536"):
        validate_embedding_batch([[0.1] * 1536], expected_count=1, expected_dimensions=1024)


def test_rejects_unexpected_vector_count() -> None:
    with pytest.raises(ValueError, match="expected 2, got 1"):
        validate_embedding_batch([[0.1] * 1024], expected_count=2, expected_dimensions=1024)


def test_rejects_dimensions_without_a_dimension_specific_hnsw_index() -> None:
    with pytest.raises(ValueError, match="dimensions 1024, 1536, and 2048"):
        validate_embedding_batch([[0.1] * 3072], expected_count=1, expected_dimensions=3072)


def test_rejects_non_finite_embedding_components() -> None:
    vector = [0.0] * 1024
    vector[-1] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        validate_embedding_batch([vector], expected_count=1, expected_dimensions=1024)


def test_accepts_provider_verified_2048_dimensions() -> None:
    validate_embedding_batch([[0.1] * 2048], expected_count=1, expected_dimensions=2048)
