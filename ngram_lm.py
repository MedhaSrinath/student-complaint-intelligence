import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple


def tokenize(text: str) -> List[str]:
    """Tokenize text into lowercase word tokens."""
    if not text:
        return []
    return re.findall(r"\b\w+\b", text.lower())


class BigramLanguageModel:
    """Bigram language model with configurable smoothing: None, Laplace (add-1), or Add-k."""

    def __init__(self, smoothing: Optional[str] = None, k: float = 1.0):
        """
        Parameters
        ----------
        smoothing : Optional[str]
            None, 'laplace' (or 'add-1'), or 'add-k'.
        k : float
            Smoothing constant for add-k smoothing (defaults to 1.0 for Laplace).
        """
        self.smoothing = (smoothing or "none").lower()
        if self.smoothing in ("laplace", "add-1"):
            self.k = 1.0
        elif self.smoothing in ("add-k", "add_k"):
            self.k = float(k)
        else:
            self.smoothing = "none"
            self.k = 0.0

        self.unigram_counts: Counter[str] = Counter()
        self.bigram_counts: Dict[str, Counter[str]] = defaultdict(Counter)
        self.vocab: set[str] = set()

    def train(self, sentences: Sequence[str]) -> None:
        """Train language model on a sequence of sentences."""
        self.unigram_counts.clear()
        self.bigram_counts.clear()
        self.vocab = set()

        for sentence in sentences:
            tokens = tokenize(sentence)
            if not tokens:
                continue

            full_tokens = ["<s>"] + tokens + ["</s>"]
            for token in full_tokens:
                self.unigram_counts[token] += 1
                if token != "<s>":
                    self.vocab.add(token)

            for w1, w2 in zip(full_tokens[:-1], full_tokens[1:]):
                self.bigram_counts[w1][w2] += 1

    @property
    def vocab_size(self) -> int:
        """Number of distinct target tokens (including </s>, excluding <s>)."""
        return len(self.vocab)

    def probability(self, w1: str, w2: str) -> float:
        """
        Calculate P(w2 | w1).
        w1 is the conditioning word; w2 is the target word.
        """
        w1_norm = w1.lower()
        w2_norm = w2.lower()
        c_w1 = self.unigram_counts.get(w1_norm, 0)
        c_w1_w2 = self.bigram_counts[w1_norm].get(w2_norm, 0)
        v = self.vocab_size

        if self.smoothing in ("laplace", "add-1", "add-k", "add_k") and self.k > 0:
            if v == 0:
                return 0.0
            # P(w2 | w1) = (C(w1, w2) + k) / (C(w1) + k * |V|)
            return (c_w1_w2 + self.k) / (c_w1 + self.k * v)
        else:
            if c_w1 == 0:
                return 0.0
            return c_w1_w2 / c_w1

    def next_word_candidates(self, prev_word: str, top_n: int = 5) -> List[Tuple[str, float]]:
        """Return the top_n most likely next words for prev_word with their probabilities."""
        w1_norm = prev_word.lower()
        if not self.vocab:
            return []

        scored = [
            (w2, self.probability(w1_norm, w2))
            for w2 in self.vocab
        ]
        # Sort by probability descending, then alphabetical for deterministic order
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:top_n]

    def sentence_log_probability(self, sentence: str) -> Optional[float]:
        """
        Compute log_2 P(sentence) = sum log_2 P(w_i | w_{i-1}).
        Returns float, or None / -inf if probability is 0 (unseen bigram in unsmoothed).
        """
        tokens = tokenize(sentence)
        if not tokens:
            return 0.0

        full_tokens = ["<s>"] + tokens + ["</s>"]
        total_log_prob = 0.0

        for w1, w2 in zip(full_tokens[:-1], full_tokens[1:]):
            prob = self.probability(w1, w2)
            if prob <= 0.0:
                return None
            total_log_prob += math.log2(prob)

        return total_log_prob

    def perplexity(self, sentences: Sequence[str]) -> Optional[float]:
        """
        Compute perplexity on a list of test sentences.
        Returns None if an unseen bigram results in probability 0 (unsmoothed).
        """
        valid_sentences = [s for s in sentences if tokenize(s)]
        if not valid_sentences:
            return None

        total_log_prob = 0.0
        total_tokens = 0

        for sentence in valid_sentences:
            tokens = tokenize(sentence)
            # count N as number of words + </s> boundary
            total_tokens += len(tokens) + 1
            full_tokens = ["<s>"] + tokens + ["</s>"]

            for w1, w2 in zip(full_tokens[:-1], full_tokens[1:]):
                prob = self.probability(w1, w2)
                if prob <= 0.0:
                    return None
                total_log_prob += math.log2(prob)

        if total_tokens == 0:
            return None

        # Perplexity = 2^(-(1/N) * sum log2 P)
        avg_neg_log_prob = -total_log_prob / total_tokens
        return 2 ** avg_neg_log_prob
