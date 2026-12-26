"""When does an image count as a pickle? Strict on purpose: missing a pickle is better than deleting dinner."""

MIN_SCORE = 0.65

# A GIF or video needs this many of its sampled frames to show a pickle
SAMPLED_FRAMES = 5
MIN_PICKLE_FRAMES = 2


def is_pickle(score: float) -> bool:
    return score >= MIN_SCORE


def frames_are_pickle(verdicts: list[bool]) -> bool:
    return bool(verdicts) and sum(verdicts) >= min(MIN_PICKLE_FRAMES, len(verdicts))


def sample_positions(total: int) -> list[int]:
    """Frame numbers spread evenly over the whole clip."""
    if total <= SAMPLED_FRAMES:
        return list(range(total))
    return [i * (total - 1) // (SAMPLED_FRAMES - 1) for i in range(SAMPLED_FRAMES)]
