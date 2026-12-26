"""When does an image count as a pickle? Tuned to never delete anything else, at the cost of missing some."""

# Two independent opinions must agree:
#  - trained: a small model trained on labelled pictures, including real ones from the cooking channel
#  - generic: CLIP comparing the picture with the text descriptions of pickles and of other things
MIN_TRAINED = 0.6
MIN_GENERIC = 0.2

# A GIF or video needs this many of its sampled frames to show a pickle
SAMPLED_FRAMES = 5
MIN_PICKLE_FRAMES = 2

# Things the generic model took for pickles in the cooking channel, on top of its own list
EXTRA_NON_PICKLE_PROMPTS = [
    "green olives in a bowl", "a bowl of olives", "a photo of olives",
    "guacamole", "a bowl of guacamole", "mashed avocado", "avocado slices",
    "nachos with dips", "tortilla chips with guacamole and olives", "a charcuterie plate with ham and olives",
    "a bowl of ketchup", "red sauce in a bowl", "a dip or sauce in a bowl",
    "a glass of beer", "grilled skewers on a plate", "edamame", "sushi rolls",
    "pickled chili peppers", "green beans", "asparagus", "kimchi", "a salad with green leaves",
]


def is_pickle(trained: float | None, generic: float | None) -> bool:
    """False unless both opinions exist and agree."""
    if trained is None or generic is None:
        return False
    return trained >= MIN_TRAINED and generic >= MIN_GENERIC


def frames_are_pickle(verdicts: list[bool]) -> bool:
    return bool(verdicts) and sum(verdicts) >= min(MIN_PICKLE_FRAMES, len(verdicts))


def sample_positions(total: int) -> list[int]:
    """Frame numbers spread evenly over the whole clip."""
    if total <= SAMPLED_FRAMES:
        return list(range(total))
    return [i * (total - 1) // (SAMPLED_FRAMES - 1) for i in range(SAMPLED_FRAMES)]
