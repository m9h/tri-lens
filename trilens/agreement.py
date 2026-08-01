"""Scoring agreement between three readouts of the same activation, and the mismatch null.

The instruments emit different shapes -- the J-lens a token list, the NLA a paragraph, the SAE
a set of feature labels -- so agreement is scored on normalised content words. The metric is
deliberately simple and symmetric; what makes it trustworthy is not its sophistication but that
the *identical* function is applied to matched and mismatched pairs. A fluent instrument will
always produce plausible-looking overlap, so only the excess over the mismatched baseline is
evidence of a shared signal.
"""
from __future__ import annotations

import re
import statistics as st

# Content-free words that would otherwise manufacture agreement between any two readouts.
STOP = {
    "the", "a", "an", "of", "to", "and", "or", "in", "on", "at", "for", "with", "is", "are",
    "was", "were", "be", "been", "being", "that", "this", "these", "those", "it", "its", "as",
    "by", "from", "about", "into", "than", "then", "there", "their", "they", "which", "who",
    "what", "when", "where", "how", "not", "no", "but", "if", "so", "such", "can", "may",
    "text", "vector", "activation", "token", "tokens", "concept", "explanation", "snippet",
    "snippets", "describing", "describes", "related", "relating", "references", "referring",
    "semantic", "content", "model", "language", "word", "words", "context", "usage", "term",
}


def norm_words(s: str) -> set[str]:
    """Lowercase content words, crudely de-pluralised so 'dogs' matches 'dog'."""
    out = set()
    for w in re.findall(r"[a-z]+", s.lower()):
        if len(w) < 3 or w in STOP:
            continue
        if len(w) > 4 and w.endswith("es"):
            out.add(w[:-2])
        if len(w) > 3 and w.endswith("s"):
            out.add(w[:-1])
        out.add(w)
    return out


def overlap(a: str | list[str], b: str | list[str]) -> float:
    """Symmetric content-word overlap in [0,1] (Szymkiewicz-Simpson: |A n B| / min(|A|,|B|)).

    Min-normalised rather than Jaccard because the readouts differ wildly in length -- a
    3-word token list against a 60-word paragraph would score near zero under Jaccard for
    reasons that have nothing to do with agreement.
    """
    A = norm_words(" ".join(a) if isinstance(a, list) else a)
    B = norm_words(" ".join(b) if isinstance(b, list) else b)
    if not A or not B:
        return 0.0
    return len(A & B) / min(len(A), len(B))


def _pairs(items: list[dict], x: str, y: str):
    return [(i, it[x], it[y]) for i, it in enumerate(items) if it.get(x) and it.get(y)]


def matched_vs_mismatched(items: list[dict], x: str, y: str, shift: int = 1) -> dict:
    """Agreement between readouts `x` and `y`, matched vs deliberately mispaired.

    The null pairs readout `x` of item i with readout `y` of item i+shift, so every readout is
    used exactly once in both conditions -- the two conditions differ only in whether the two
    readouts came from the same activation. `shift` sweeps to give the null a spread rather
    than a single draw.
    """
    P = _pairs(items, x, y)
    if len(P) < 3:
        return {"n": len(P), "matched": None, "mismatched": None, "excess": None}
    matched = [overlap(a, b) for _, a, b in P]
    n = len(P)
    nulls = []
    for s in range(1, min(shift, n - 1) + 1):
        nulls.append([overlap(P[i][1], P[(i + s) % n][2]) for i in range(n)])
    flat = [v for row in nulls for v in row]
    m, mm = st.mean(matched), st.mean(flat)
    sd = st.pstdev(flat)
    # A degenerate null (every mismatched pair scoring identically, usually 0) makes a z-score
    # meaningless -- dividing by ~0 yields astronomical values that look like overwhelming
    # evidence. Report z only when the null actually has spread; the excess is the honest
    # headline either way.
    z = (m - mm) / sd if sd > 1e-3 else None
    return {
        "n": n,
        "matched": m,
        "mismatched": mm,
        "excess": m - mm,
        "z_vs_null": z,
        "matched_sd": st.pstdev(matched),
        "mismatched_sd": st.pstdev(flat),
        "frac_items_above_own_null": sum(
            1 for i, (_, a, b) in enumerate(P)
            if overlap(a, b) > max(overlap(a, P[(i + s) % n][2]) for s in range(1, min(shift, n - 1) + 1))
        ) / n,
    }


def detection_rate(items: list[dict], readout: str, target_words: str, thresh: float = 0.10) -> float:
    """Fraction of items whose `readout` overlaps the injected concept above `thresh`.

    Used in phase 2, where the injected SAE feature's label is ground truth: a real reader
    should score high when the feature is injected and at floor for the random-direction and
    unsteered conditions.
    """
    P = [it for it in items if it.get(readout) and it.get(target_words)]
    if not P:
        return 0.0
    return sum(1 for it in P if overlap(it[readout], it[target_words]) >= thresh) / len(P)
