import subprocess
import sys
from pathlib import Path


def test_import_does_not_load_models_or_reference_data():
    project_root = Path(__file__).resolve().parents[1]
    script = """
import sys
import nlp_pipeline

assert "spacy" not in sys.modules
assert "streamlit" not in sys.modules
assert "transformers" not in sys.modules
assert "sentence_transformers" not in sys.modules
assert nlp_pipeline._load_department_model.cache_info().currsize == 0
assert nlp_pipeline._load_urgency_model.cache_info().currsize == 0
assert nlp_pipeline._load_reference_data.cache_info().currsize == 0
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=project_root,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr


def test_department_model_loader_uses_department_artifact(monkeypatch):
    import nlp_pipeline

    nlp_pipeline._load_department_model.cache_clear()
    loaded_paths = []
    model = object()

    def fake_load(path):
        loaded_paths.append(path)
        return model

    monkeypatch.setattr(nlp_pipeline.joblib, "load", fake_load)

    try:
        assert nlp_pipeline._load_department_model() is model
        assert loaded_paths == ["models/department_model.pkl"]
    finally:
        nlp_pipeline._load_department_model.cache_clear()


def test_classify_department_uses_pipeline_probabilities(monkeypatch):
    import numpy as np
    import nlp_pipeline

    class Model:
        classes_ = ["Hostels", "Maintenance", "Transport"]

        def predict_proba(self, texts):
            assert texts == ["The lift is broken"]
            return np.array([[0.1, 0.75, 0.15]])

    monkeypatch.setattr(nlp_pipeline, "_load_department_model", Model)
    monkeypatch.setattr(
        nlp_pipeline,
        "rank_department_predictions",
        lambda text, predictions: predictions,
    )

    predictions = nlp_pipeline.classify_department("The lift is broken")

    assert [prediction["department"] for prediction in predictions] == [
        "Maintenance",
        "Transport",
        "Hostels",
    ]
    assert [prediction["confidence"] for prediction in predictions] == [
        75.0,
        15.0,
        10.0,
    ]


def test_complaint_emits_plain_language_progress_steps(monkeypatch):
    import nlp_pipeline

    results = {
        "classify_department": [],
        "analyze_urgency": {"probabilities": {}},
        "analyze_sentiment": {},
        "detect_emotion": {},
        "calculate_priority": {},
        "extract_keywords": [],
        "extract_entities": [],
        "find_similar_complaints": [],
        "find_tfidf_similarity": [],
    }
    for name, result in results.items():
        monkeypatch.setattr(
            nlp_pipeline,
            name,
            lambda *args, result=result: result,
        )

    progress = []
    result = nlp_pipeline.process_complaint(
        "The campus Wi-Fi is down.",
        progress_callback=progress.append,
    )

    assert result["department_predictions"][0]["department"] == "Others"
    assert result["priority"]["needs_human_review"] is True
    assert progress == [
        "Finding the right team and urgency",
        "Checking tone and emotion",
        "Assessing priority",
        "Finding keywords, locations, and durations",
        "Comparing with similar reports",
    ]


def test_positive_feedback_routes_to_others_for_manual_review():
    import nlp_pipeline

    departments, reason = nlp_pipeline.route_department_for_manual_review(
        [{"department": "Academics", "confidence": 82.0}],
        {"sentiment": "Positive", "confidence": 96.0},
    )

    assert departments == [{
        "department": "Others",
        "confidence": None,
        "routing_reason": "Positive sentiment was detected; manual review is required.",
        "suggested_department": "Academics",
        "suggested_confidence": 82.0,
    }]
    assert reason == departments[0]["routing_reason"]


def test_low_department_confidence_routes_to_others_below_50_percent():
    import nlp_pipeline

    departments, reason = nlp_pipeline.route_department_for_manual_review(
        [{"department": "Transport", "confidence": 49.99}],
        {"sentiment": "Negative", "confidence": 90.0},
    )

    assert departments[0]["department"] == "Others"
    assert departments[0]["suggested_department"] == "Transport"
    assert reason is not None


def test_department_confidence_at_50_percent_keeps_prediction():
    import nlp_pipeline

    predictions = [{"department": "Transport", "confidence": 50.0}]
    departments, reason = nlp_pipeline.route_department_for_manual_review(
        predictions,
        {"sentiment": "Negative", "confidence": 90.0},
    )

    assert departments == predictions
    assert reason is None


def test_rule_based_department_route_is_not_overridden_by_low_model_score():
    import nlp_pipeline

    predictions = [{
        "department": "Maintenance",
        "confidence": 8.2,
        "routing_reason": "Lift/elevator fault or repair request",
    }]
    departments, reason = nlp_pipeline.route_department_for_manual_review(
        predictions,
        {"sentiment": "Negative", "confidence": 90.0},
    )

    assert departments == predictions
    assert reason is None
