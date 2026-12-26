"""
Scores how likely a picture shows a pickle, from 0 to 1.

A CLIP model describes the whole picture and five parts of it, so a small pickle on a big plate
still counts. A small classifier (pickle_model.npz, made by train_pickle.py) turns that into a score.
"""
import numpy as np
from PIL import Image

CLIP_MODEL = "ViT-B-16"
CLIP_WEIGHTS = "datacomp_xl_s13b_b90k"


def views(image: Image.Image) -> list[Image.Image]:
    """The whole picture, its four corners and its centre."""
    image = image.convert("RGB")
    w, h = image.size
    s = max(1, int(min(w, h) * 0.6))
    corners = [(0, 0), (w - s, 0), (0, h - s), (w - s, h - s), ((w - s) // 2, (h - s) // 2)]
    return [image] + [image.crop((x, y, x + s, y + s)) for x, y in corners]


def _logsumexp(values: np.ndarray) -> np.ndarray:
    top = values.max(-1, keepdims=True)
    return (top + np.log(np.exp(values - top).sum(-1, keepdims=True)))[..., 0]


def features(views_embedded: np.ndarray, pickle_text: np.ndarray, other_text: np.ndarray, scale: float) -> np.ndarray:
    """What the classifier looks at, from the CLIP embeddings of one picture's views."""
    margin = _logsumexp(scale * views_embedded @ pickle_text.T) - _logsumexp(scale * views_embedded @ other_text.T)
    margin = np.clip(margin, -8, 8) / 4
    return np.concatenate([views_embedded[0] * 10, [margin[0], margin.max()], views_embedded[1:].mean(0) * 5])


class ImageEncoder:
    """The picture half of CLIP. The text half is dropped after loading to save memory."""

    def __init__(self, device: str = "cpu", keep_text: bool = False):
        import open_clip
        self.device = device
        self.clip, _, self._prepare = open_clip.create_model_and_transforms(
            CLIP_MODEL, pretrained=CLIP_WEIGHTS, device=device)
        self.clip.eval()
        if not keep_text:
            del self.clip.transformer, self.clip.token_embedding

    def encode(self, image: Image.Image) -> np.ndarray:
        import torch
        with torch.inference_mode():
            batch = torch.stack([self._prepare(view) for view in views(image)]).to(self.device)
            out = self.clip.encode_image(batch).float()
            return (out / out.norm(dim=-1, keepdim=True)).cpu().numpy()


class PickleModel:
    def __init__(self, path: str, device: str = "cpu"):
        with np.load(path) as f:  # Plain numbers only, so loading it can't run code
            if (str(f["clip_model"]), str(f["clip_weights"])) != (CLIP_MODEL, CLIP_WEIGHTS):
                raise ValueError(f"{path} was trained for another CLIP model, run train_pickle.py again")
            self._text = f["pickle_text"], f["other_text"], float(f["scale"])
            self._weights, self._bias = f["weights"], float(f["bias"])
        self.encoder = ImageEncoder(device)

    def score(self, image: Image.Image) -> float:
        x = features(self.encoder.encode(image), *self._text)
        return float(1 / (1 + np.exp(-(x @ self._weights + self._bias))))
