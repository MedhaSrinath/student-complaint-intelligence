from typing import List, Sequence, Tuple


def levenshtein_distance(s1: str, s2: str) -> int:
    """
    Compute Levenshtein distance between two strings using dynamic programming.
    Cost 1 for insertion, deletion, and substitution.
    """
    m, n = len(s1), len(s2)
    # Distance matrix of size (m + 1) x (n + 1)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                cost = 0
            else:
                cost = 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,       # deletion
                dp[i][j - 1] + 1,       # insertion
                dp[i - 1][j - 1] + cost  # substitution
            )

    return dp[m][n]


def suggest_corrections(
    word: str,
    vocabulary: Sequence[str],
    max_distance: int = 2
) -> List[Tuple[str, int]]:
    """
    Find vocabulary words within max_distance of word, sorted by distance then alphabetically.
    Returns list of (candidate, distance) tuples.
    """
    word_norm = word.lower()
    matches = []

    for vocab_word in vocabulary:
        v_norm = vocab_word.lower()
        # Optimization: length difference cannot exceed max_distance
        if abs(len(word_norm) - len(v_norm)) > max_distance:
            continue
        dist = levenshtein_distance(word_norm, v_norm)
        if dist <= max_distance:
            matches.append((vocab_word, dist))

    matches.sort(key=lambda item: (item[1], item[0]))
    return matches
