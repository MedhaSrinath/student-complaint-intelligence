import math
import pytest
from ngram_lm import BigramLanguageModel, tokenize


def test_tokenize():
    tokens = tokenize("The Wi-Fi in Block C is down!")
    assert tokens == ["the", "wi", "fi", "in", "block", "c", "is", "down"]
    assert tokenize("") == []


def test_probability_sums_to_one_when_smoothed():
    corpus = [
        "the wi-fi in block c is down",
        "the water in hostel is cold",
        "the food in mess is bad"
    ]
    for smoothing, k in [("laplace", 1.0), ("add-k", 0.5), ("add-k", 0.05)]:
        model = BigramLanguageModel(smoothing=smoothing, k=k)
        model.train(corpus)
        for w1 in ["the", "is", "wi-fi", "nonexistent"]:
            total_prob = sum(model.probability(w1, w2) for w2 in model.vocab)
            assert total_prob == pytest.approx(1.0, rel=1e-5), f"Failed for {smoothing} k={k} word={w1}"


def test_laplace_gives_non_zero_for_unseen_bigram():
    corpus = ["the wi-fi is down"]
    model = BigramLanguageModel(smoothing="laplace")
    model.train(corpus)
    prob = model.probability("wi-fi", "cold")
    assert prob > 0.0


def test_perplexity_finite_when_smoothed():
    train = ["the wifi is slow", "water in hostel is cold"]
    test = ["the hostel is cold", "wifi is down"]
    model = BigramLanguageModel(smoothing="laplace")
    model.train(train)
    ppl = model.perplexity(test)
    assert ppl is not None
    assert math.isfinite(ppl)
    assert ppl > 1.0


def test_perplexity_unsmoothed_returns_none_for_unseen():
    train = ["the wifi is slow"]
    test = ["the hostel is cold"]
    model = BigramLanguageModel(smoothing="none")
    model.train(train)
    ppl = model.perplexity(test)
    assert ppl is None  # Unseen bigram causes 0 probability / infinite perplexity


def test_next_word_ordering():
    corpus = [
        "the wifi is good",
        "the wifi is bad",
        "the wifi is slow",
        "the wifi works"
    ]
    model = BigramLanguageModel(smoothing="none")
    model.train(corpus)
    candidates = model.next_word_candidates("wifi", top_n=5)
    words = [w for w, p in candidates]
    assert words[0] == "is"  # "is" appeared 3 times after "wifi", "works" appeared once
    probs = [p for w, p in candidates]
    assert probs[0] > probs[1]
