"""Turn frame-to-text similarities into one score per video."""

from __future__ import annotations

# CLIP cosine similarity for ViT-B/32. A real match is usually above the
# floor; unrelated frames land lower. These are absolute, not percents.
STRONG_SCORE = 0.29
POSSIBLE_SCORE = 0.25
WEAK_SCORE = 0.22


def aggregate_frame_scores(similarities: list[float], mode: str) -> float:
    """Combine per-frame similarities.

    ``mostly`` averages the strongest few frames, so one stray shot cannot
    define the video. ``once`` uses the single strongest frame.
    """
    if not similarities:
        return 0.0
    if mode == "once":
        return max(similarities)
    if mode != "mostly":
        raise ValueError(f"Unknown match mode: {mode}")
    ordered = sorted(similarities)
    strongest = ordered[-min(3, len(ordered)) :]
    return sum(strongest) / len(strongest)


def match_label(score: float) -> str:
    if score >= STRONG_SCORE:
        return "Strong match"
    if score >= POSSIBLE_SCORE:
        return "Possible match"
    if score >= WEAK_SCORE:
        return "Weak match"
    return "Unlikely"


def selection_cutoff(scores: list[float]) -> float | None:
    """Score at or above which a video is checked for moving.

    Nothing is checked when the best video is still below a real match.
    Otherwise videos close to the best score are checked.
    """
    valid = [score for score in scores if score >= 0]
    if not valid:
        return None
    best = max(valid)
    if best < WEAK_SCORE:
        return None
    if best > 0.4:
        margin = best * 0.15
    else:
        margin = 0.05
    return max(WEAK_SCORE, best - margin)
