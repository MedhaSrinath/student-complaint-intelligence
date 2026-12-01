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
    nlp_pipeline.process_complaint(
        "The campus Wi-Fi is down.",
        progress_callback=progress.append,
    )

    assert progress == [
        "Finding the right team and urgency",
        "Checking tone and emotion",
        "Assessing priority",
        "Finding keywords, locations, and durations",
        "Comparing with similar reports",
    ]
