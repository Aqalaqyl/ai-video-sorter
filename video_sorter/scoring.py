"""Turn frame-to-text similarities into one score per video."""

from __future__ import annotations

# CLIP cosine similarity for this model. Unrelated pictures land near the
# floor and a clear match lands near the ceiling. The percentage shown in
# the list is this range stretched from 0 to 100.
PERCENT_FLOOR = 0.16
PERCENT_CEILING = 0.34
SUGGEST_FLOOR = 40
SUGGEST_MARGIN = 15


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


def match_percent(score: float) -> int:
    """Map a similarity score to a percentage from 0 to 100."""
    if score < 0:
        return 0
    span = PERCENT_CEILING - PERCENT_FLOOR
    ratio = (score - PERCENT_FLOOR) / span
    return max(0, min(100, int(round(ratio * 100))))


def score_from_percent(percent: int) -> float:
    """Map a 0–100 rating back onto the similarity scale used by the list."""
    bounded = max(0, min(100, int(percent)))
    span = PERCENT_CEILING - PERCENT_FLOOR
    return PERCENT_FLOOR + (bounded / 100) * span


def match_label(score: float) -> str:
    return f"{match_percent(score)}%"


def suggested_percent(scores: list[float]) -> int | None:
    """Percent at or above which a video is checked for moving.

    Nothing is checked when the best video is still below a real match.
    Otherwise videos close to the best percentage are checked.
    """
    percents = [match_percent(score) for score in scores if score >= 0]
    if not percents:
        return None
    best = max(percents)
    if best < SUGGEST_FLOOR:
        return None
    return max(SUGGEST_FLOOR, best - SUGGEST_MARGIN)
