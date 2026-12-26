"""
Train the pickle classifier and write pickle_model.npz. Needs scikit-learn and the pictures in
WhatAPickle/data, which are not in this repository.

Pictures saved with !pickle_teach land in discord_collected/pickle and /non_pickle and are used.
The bot's own guesses in discord_collected/unreviewed are not: move them by hand once checked.

It first prints how well the settings do on pictures the model has not seen.
"""
import glob
import os
import sys

import numpy as np
from PIL import Image

import pickle_model
import pickle_rules

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "WhatAPickle/data")

# Filed under "pickle" but showing something else
NOT_PICKLES = {
    "pickle_0033.jpg",
    "pickle_0036.jpg",
    "pickle_0060.png",
    "pickle_0094.jpg",
    "pickle_0101.jpeg",
    "pickle_0103.jpg",
    "pickle_0108.jpg",
    "pickle_0115.jpg",
    "pickle_0119.jpg",
    # From the cooking channel: olives, guacamole, a red sauce, beer with skewers
    "discord_20260327_073246_e635a7ab.jpg",
    "discord_20260406_081412_2ff7c1c9.jpg",
    "discord_20260910_192519_cf2c4c0c.jpg",
    "discord_20260910_192539_b3926765.jpg",
    "discord_20260910_192630_e7464fc0.jpg",
    "discord_20260910_192847_2c99e6e8.jpg",
    "discord_20260910_192854_1a1b204d.jpg",
}

# Too unclear to learn from
UNCLEAR = {
    "non_pickle_0028.jpg",
    "pickle_0008.jpg",
    "pickle_0049.jpg",
    "pickle_0051.jpg",
    "pickle_0057.jpg",
    "pickle_0097.jpg",
    "pickle_0098.jpeg",
    "pickle_0106.jpg",
    "non_pickle_0022.jpg",
}

PICKLE_TEXT = [
    "a photo of a pickle", "a photo of pickles", "a photo of pickled cucumbers", "a jar of pickles",
    "a plate with pickles", "pickles on a cutting board", "sliced pickles", "a pickle spear", "dill pickles", "gherkins",
    "visible pickles on a burger", "pickles on the side of a plate", "a relish tray with pickles", "fried pickles",
    "plate with some food and pickles as a side", "food with pickles on the side", "meal with pickles on the plate",
    "dinner plate with pickles", "pickles next to other food",
    "pizza with pickles", "pickles on pizza", "pickles as a pizza topping", "burger with pickles on it",
    "sandwich with pickles", "food with pickle slices on top",
    "a cartoon pickle", "pickle rick", "a funny pickle meme",
]
OTHER_TEXT = [
    "a photo of food", "a photo of a meal", "a photo of vegetables", "plate of food without pickles",
    "meal with no pickles", "a photo of a salad", "a photo of a snack",
    "a photo of a burger", "a photo of a sandwich", "pizza without pickles", "plain pizza",
    "a photo of a cucumber", "fresh cucumber slices", "a whole raw cucumber", "cucumber slices on a cutting board",
    "a cucumber salad", "zucchini slices", "green peppers", "jalapeno peppers",
    "a photo of a person", "a photo of a landscape", "a photo of an animal", "a selfie", "a screenshot", "a meme",
    "green olives in a bowl", "a bowl of olives", "a photo of olives",
    "guacamole", "a bowl of guacamole", "mashed avocado", "avocado slices",
    "nachos with dips", "tortilla chips with guacamole and olives", "a charcuterie plate with ham and olives",
    "a bowl of ketchup", "red sauce in a bowl", "a dip or sauce in a bowl",
    "a glass of beer", "grilled skewers on a plate", "edamame", "sushi rolls",
    "pickled chili peppers", "green beans", "asparagus", "kimchi", "a salad with green leaves",
]


def pictures() -> list[tuple[str, int, bool]]:
    """(path, is pickle, is from Discord)"""
    found = []
    for folder, from_discord in (("", False), ("discord_collected", True)):
        for label, name in ((1, "pickle"), (0, "non_pickle")):
            for path in sorted(glob.glob(os.path.join(DATA, folder, name, "*"))):
                base = os.path.basename(path)
                if base not in UNCLEAR:
                    found.append((path, 0 if base in NOT_PICKLES else label, from_discord))
    return found


def main() -> None:
    import open_clip
    import torch
    from scipy.sparse.csgraph import connected_components
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold

    encoder = pickle_model.ImageEncoder("cuda" if torch.cuda.is_available() else "cpu", keep_text=True)
    with torch.inference_mode():
        def embed(texts):
            out = encoder.clip.encode_text(open_clip.get_tokenizer(pickle_model.CLIP_MODEL)(texts).to(encoder.device)).float()
            return (out / out.norm(dim=-1, keepdim=True)).cpu().numpy()
        text = embed(PICKLE_TEXT), embed(OTHER_TEXT), encoder.clip.logit_scale.exp().item()

    items = pictures()
    embedded = [encoder.encode(Image.open(path)) for path, _, _ in items]
    x = np.array([pickle_model.features(e, *text) for e in embedded])
    y = np.array([label for _, label, _ in items])
    discord = np.array([d for _, _, d in items])

    def classifier():
        return LogisticRegression(C=0.3, max_iter=3000, class_weight="balanced")

    # Near-identical pictures stay in the same fold, or the test would be too easy
    whole = np.array([e[0] for e in embedded])
    groups = connected_components(whole @ whole.T > 0.9)[1]
    rounds, scores = 6, np.zeros(len(y))
    for seed in range(rounds):
        for train, test in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(x, y, groups):
            scores[test] += classifier().fit(x[train], y[train]).predict_proba(x[test])[:, 1] / rounds
    hit = scores >= pickle_rules.MIN_SCORE
    for name, part in (("all pictures", np.ones(len(y), bool)), ("from Discord", discord)):
        print(f"{name}: wrongly deleted {(hit & part & (y == 0)).sum()} of {(part & (y == 0)).sum()}, "
              f"pickles caught {(hit & part & (y == 1)).sum()} of {(part & (y == 1)).sum()}")

    final = classifier().fit(x, y)
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(DATA), "..", "pickle_model.npz")
    np.savez_compressed(
        out, clip_model=pickle_model.CLIP_MODEL, clip_weights=pickle_model.CLIP_WEIGHTS,
        pickle_text=text[0].astype(np.float32), other_text=text[1].astype(np.float32), scale=text[2],
        weights=final.coef_[0].astype(np.float32), bias=final.intercept_[0])
    print("wrote", os.path.normpath(out))


if __name__ == "__main__":
    main()
