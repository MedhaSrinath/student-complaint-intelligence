import pytest
from edit_distance import levenshtein_distance, suggest_corrections


def test_levenshtein_kitten_sitting():
    assert levenshtein_distance("kitten", "sitting") == 3


def test_levenshtein_identical():
    assert levenshtein_distance("complaint", "complaint") == 0
    assert levenshtein_distance("", "") == 0


def test_levenshtein_empty_string():
    assert levenshtein_distance("", "test") == 4
    assert levenshtein_distance("hello", "") == 5


def test_suggest_corrections():
    vocab = ["hostel", "hospital", "hotel", "library", "wifi"]
    suggestions = suggest_corrections("hostle", vocab, max_distance=2)
    suggested_words = [w for w, d in suggestions]
    assert "hostel" in suggested_words
    # "hostel" is distance 2 from "hostle" (transpose or insert/delete)
    assert suggestions[0][0] == "hostel" or "hostel" in suggested_words[:2]
