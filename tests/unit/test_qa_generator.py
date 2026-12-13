"""Unit tests for QA generator."""

import json
from unittest.mock import MagicMock

import pytest

from synthetic_data_kit.generators.qa_generator import QAGenerator


@pytest.mark.unit
def test_qa_generator_initialization(patch_config):
    """Test QA generator initialization."""
    # Create mock LLM client
    mock_client = MagicMock()

    # Initialize generator
    generator = QAGenerator(client=mock_client)

    # Check that the generator was initialized correctly
    assert generator.client == mock_client
    assert generator.config is not None
    assert generator.generation_config is not None
    assert generator.curate_config is not None


@pytest.mark.unit
def test_generate_summary(patch_config):
    """Test generating summary."""
    # Create mock LLM client
    mock_client = MagicMock()
    mock_client.chat_completion.return_value = "This is a summary of the document."

    # Initialize generator
    generator = QAGenerator(client=mock_client)

    # Generate summary
    summary = generator.generate_summary("This is a document to summarize.")

    # Check that the summary was generated correctly
    assert summary == "This is a summary of the document."
    # Check that client was called
    assert mock_client.chat_completion.called


@pytest.mark.unit
def test_generate_qa_pairs(patch_config):
    """Test generating QA pairs."""
    # Create mock LLM client
    mock_client = MagicMock()
    mock_client.batch_completion.return_value = [
        json.dumps(
            [
                {
                    "question": "What is synthetic data?",
                    "answer": "Synthetic data is artificially generated data.",
                }
            ]
        ),
        json.dumps(
            [
                {
                    "question": "Why use synthetic data?",
                    "answer": "To protect privacy and create diverse training examples.",
                }
            ]
        ),
    ]

    # Initialize generator
    generator = QAGenerator(client=mock_client)

    # Generate QA pairs
    qa_pairs = generator.generate_qa_pairs(
        document_text="This is a document to generate QA pairs from.",
        summary="This is a summary of the document.",
        num_pairs=2,
    )

    # Check that the QA pairs were generated correctly
    assert len(qa_pairs) == 2
    assert qa_pairs[0]["question"] == "What is synthetic data?"
    assert qa_pairs[1]["question"] == "Why use synthetic data?"
    # Check that client was called
    assert mock_client.batch_completion.called


@pytest.mark.unit
def test_rate_qa_pairs(patch_config):
    """Test rating QA pairs."""
    # Create mock LLM client
    mock_client = MagicMock()
    mock_client.chat_completion.return_value = json.dumps(
        [
            {
                "question": "What is synthetic data?",
                "answer": "Synthetic data is artificially generated data.",
                "rating": 8,
            },
            {
                "question": "Why use synthetic data?",
                "answer": "To protect privacy and create diverse training examples.",
                "rating": 6,
            },
        ]
    )

    # Initialize generator
    generator = QAGenerator(client=mock_client)

    # Sample QA pairs to rate
    qa_pairs = [
        {
            "question": "What is synthetic data?",
            "answer": "Synthetic data is artificially generated data.",
        },
        {
            "question": "Why use synthetic data?",
            "answer": "To protect privacy and create diverse training examples.",
        },
    ]

    # Rate QA pairs with threshold 7
    rated_pairs, metrics = generator.rate_qa_pairs(
        qa_pairs=qa_pairs, summary="This is a summary of the document.", threshold=7.0
    )

    # Check that only pairs with rating >= threshold were kept
    assert len(rated_pairs) == 1
    assert rated_pairs[0]["question"] == "What is synthetic data?"
    assert rated_pairs[0]["rating"] == 8

    # Check metrics
    assert metrics["total"] == 2
    assert metrics["filtered"] == 1
    assert metrics["retention_rate"] == 0.5

    # Check that client was called
    assert mock_client.chat_completion.called


@pytest.mark.unit
def test_process_document(patch_config):
    """Test processing a document end-to-end."""
    # Create mock LLM client
    mock_client = MagicMock()
    mock_client.chat_completion.return_value = "This is a summary of the document."
    mock_client.batch_completion.return_value = [
        json.dumps(
            [
                {
                    "question": "What is synthetic data?",
                    "answer": "Synthetic data is artificially generated data.",
                }
            ]
        ),
        json.dumps(
            [
                {
                    "question": "Why use synthetic data?",
                    "answer": "To protect privacy and create diverse training examples.",
                }
            ]
        ),
    ]

    # Initialize generator
    generator = QAGenerator(client=mock_client)

    # Process document
    result = generator.process_documents(
        documents=[{"text": "This is a document to process."}], num_pairs=2, verbose=False
    )

    # Check that the result contains summary and QA pairs
    assert "summary" in result
    assert "qa_pairs" in result
    assert result["summary"] == "This is a summary of the document."
    assert len(result["qa_pairs"]) == 2


@pytest.mark.unit
@pytest.mark.parametrize("empty_text", ["", "   ", "\n\n\t\n"])
def test_generate_qa_pairs_empty_document(patch_config, empty_text):
    """Test that generate_qa_pairs handles empty/whitespace documents without ZeroDivisionError."""
    mock_client = MagicMock()
    generator = QAGenerator(client=mock_client)

    qa_pairs = generator.generate_qa_pairs(
        document_text=empty_text,
        summary="",
        num_pairs=25,
    )

    assert qa_pairs == []
    assert not mock_client.batch_completion.called


@pytest.mark.unit
def test_cot_and_multimodal_empty_document_no_zero_division(patch_config):
    """Test that CoT chunking and Multimodal QA handle empty documents without ZeroDivisionError."""
    from synthetic_data_kit.generators.cot_generator import COTGenerator
    from synthetic_data_kit.generators.multimodal_qa_generator import MultimodalQAGenerator

    mock_client = MagicMock()
    mock_client.config = {
        "generation": {"chunk_size": 4000, "overlap": 200, "batch_size": 32},
        "prompts": {"cot_generation": "{num_examples} {text}"},
    }
    cot_gen = COTGenerator(client=mock_client)
    assert cot_gen._generate_with_chunking("", num_examples=10) == []
    assert cot_gen._generate_with_chunking("   \n\n  ", num_examples=10) == []

    mm_gen = MultimodalQAGenerator(client=mock_client)
    assert mm_gen.generate_qa_pairs(documents=[{"text": ""}], num_pairs=10) == []
    assert mm_gen.generate_qa_pairs(documents=[], num_pairs=10) == []
    assert not mock_client.batch_completion.called
