import pytest
from scripts.evaluate import compute_exact_match, compute_rouge_l
from scripts.prepare_dataset import format_sample

def test_exact_match_perfect_score():
    predictions = ["Yes", "No", "Maybe"]
    references = ["Yes", "No", "Maybe"]
    score = compute_exact_match(predictions, references)
    assert score == 1.0

def test_exact_match_zero_score():
    predictions = ["Yes", "No", "Maybe"]
    references = ["No", "Yes", "Never"]
    score = compute_exact_match(predictions, references)
    assert score == 0.0

def test_rouge_l_returns_float_between_0_and_1():
    predictions = ["The quick brown fox"]
    references = ["The fast brown fox"]
    score = compute_rouge_l(predictions, references)
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0

def test_format_question_produces_correct_template():
    sample = {
        "question": "What is the capital of France?",
        "correct_answer": "Paris"
    }
    result = format_sample(sample)
    expected_text = "### Question: What is the capital of France?\n### Answer: Paris"
    assert result["text"] == expected_text
