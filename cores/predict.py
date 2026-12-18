"""Image validation, preprocessing, model loading and prediction for the lung-cancer classifier.

Preprocessing reproduces the notebook's evaluation path exactly:
    Image.open(path).convert("RGB").resize((224, 224), BILINEAR)  ->  ToTensor()  ->  Normalize(ImageNet)
and P(cancerous) = softmax(logits)[:, 1], classified as cancerous when >= 0.5.
"""
from __future__ import annotations

import io
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile, UnidentifiedImageError
from torchvision import transforms

from . import config as C

ImageFile.LOAD_TRUNCATED_IMAGES = True          # same as the notebook
Image.MAX_IMAGE_PIXELS = C.MAX_SIDE_PX * C.MAX_SIDE_PX   # protects against "decompression bomb" files

EVAL_TF = transforms.Compose([transforms.ToTensor(), transforms.Normalize(C.MEAN, C.STD)])


class ImageValidationError(ValueError):
    """Raised with a user-friendly message when an upload cannot be used."""


class ModelLoadError(RuntimeError):
    """Raised with a user-friendly message when a model file is missing or does not match."""


# --------------------------------------------------------------------------- validation
@dataclass
class ValidatedImage:
    image: Image.Image                      # RGB, original size
    original_mode: str
    original_size: tuple
    warnings: list = field(default_factory=list)


def validate_image(data: bytes, filename: str) -> ValidatedImage:
    """Check an uploaded file and return it as an RGB image, or raise ImageValidationError."""
    ext = Path(filename or "").suffix.lower()
    if ext not in C.IMG_EXTS:
        raise ImageValidationError(
            f"'{filename}' is not a supported image type. Please upload one of: "
            + ", ".join(sorted(e.lstrip('.').upper() for e in C.IMG_EXTS)) + ".")
    if not data:
        raise ImageValidationError("The uploaded file is empty. Please choose the image again.")
    size_mb = len(data) / (1024 * 1024)
    if size_mb > C.MAX_UPLOAD_MB:
        raise ImageValidationError(f"The file is {size_mb:.1f} MB; the limit is {C.MAX_UPLOAD_MB} MB.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as probe:
                probe.verify()                              # detects corrupted files (same check as the notebook EDA)
            img = Image.open(io.BytesIO(data))
            img.load()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ImageValidationError(f"The image is too large. Please use an image under {C.MAX_SIDE_PX} px per side.")
    except UnidentifiedImageError:
        raise ImageValidationError("The file could not be read as an image. It may be corrupted or not really an image.")
    except Exception as e:  # truncated / malformed files
        raise ImageValidationError(f"The image appears to be damaged and could not be opened ({type(e).__name__}).")

    if getattr(img, "is_animated", False):
        img.seek(0)                                         # animated GIF/WebP -> first frame only
    w, h = img.size
    if min(w, h) < C.MIN_SIDE_PX:
        raise ImageValidationError(f"The image is only {w}×{h} px. Please upload an image at least "
                                   f"{C.MIN_SIDE_PX}×{C.MIN_SIDE_PX} px.")
    if max(w, h) > C.MAX_SIDE_PX:
        raise ImageValidationError(f"The image is {w}×{h} px; the maximum is {C.MAX_SIDE_PX} px per side.")

    mode = img.mode
    rgb = img.convert("RGB")
    notes = []
    if getattr(img, "is_animated", False):
        notes.append("This is an animated image; only the first frame was analysed.")
    if not _is_grayscale(rgb):
        notes.append("This image is in colour, but every training image was a grayscale CT scan slice. "
                     "The models were not trained on images like this, so the estimate is likely to be meaningless.")
    if abs(w / h - 1) > 0.15:
        notes.append(f"This image is not square ({w}×{h}); it will be stretched to {C.IMG_SIZE}×{C.IMG_SIZE}, "
                     "which distorts it. Training images were all square (256×256).")
    return ValidatedImage(image=rgb, original_mode=mode, original_size=(w, h), warnings=notes)


def _is_grayscale(rgb: Image.Image, tol: float = 6.0) -> bool:
    a = np.asarray(rgb.resize((128, 128)), dtype=np.int16)
    return float(np.abs(a[..., 0] - a[..., 1]).mean() + np.abs(a[..., 1] - a[..., 2]).mean()) / 2 < tol


def preprocess(rgb: Image.Image) -> torch.Tensor:
    """Exactly the notebook's LungDataset._load + eval_tf, for one image. Returns a [1, 3, 224, 224] tensor."""
    img = rgb.convert("RGB").resize((C.IMG_SIZE, C.IMG_SIZE), Image.Resampling.BILINEAR)
    return EVAL_TF(img).unsqueeze(0)


# --------------------------------------------------------------------------- loading
def pick_device() -> torch.device:
    want = os.environ.get("APP_DEVICE", "cpu").lower()   # CPU by default: predictable and fast enough for 1 image
    if want == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if want == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _extract_state_dict(obj):
    """Accept a plain state_dict (what the notebook saves) and a few common wrappers."""
    if isinstance(obj, torch.nn.Module):
        obj = obj.state_dict()
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        obj = obj["state_dict"]
    if not isinstance(obj, dict):
        raise ModelLoadError("the file does not contain a PyTorch state_dict")
    if all(k.startswith("module.") for k in obj):        # saved from nn.DataParallel
        obj = {k[len("module."):]: v for k, v in obj.items()}
    return obj


def load_one(spec: dict, model_dir: Path, device: torch.device) -> torch.nn.Module:
    path = Path(model_dir) / spec["file"]
    if not path.exists():
        raise ModelLoadError(f"Model file not found: `{path}`. Copy `{spec['file']}` from the notebook's "
                             f"`outputs/` folder into `{model_dir}`.")
    model = spec["build"]()
    try:
        try:
            obj = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            # Files saved as a whole pickled model need weights_only=False. Only do this for files you trust.
            obj = torch.load(path, map_location="cpu", weights_only=False)
        sd = _extract_state_dict(obj)
        model.load_state_dict(sd, strict=True)
    except ModelLoadError as e:
        raise ModelLoadError(f"`{spec['file']}`: {e}.")
    except RuntimeError as e:
        msg = " ".join(line.strip() for line in str(e).splitlines()[:2])[:300]
        raise ModelLoadError(
            f"`{spec['file']}` does not match the {spec['name']} architecture the app expects "
            f"(see core/lung/config.py). This usually means the file was saved from a model with different "
            f"hyper-parameters. Details: {msg}")
    return model.to(device).eval()


def load_models(variant: str, model_dir: Path, device: torch.device | None = None):
    """Load the three models of a variant. Returns (list of (spec, model)), list of error messages)."""
    device = device or pick_device()
    loaded, errors = [], []
    for spec in C.LUNG_MODELS[variant]:
        try:
            loaded.append((spec, load_one(spec, model_dir, device)))
        except ModelLoadError as e:
            errors.append(str(e))
    return loaded, errors


# --------------------------------------------------------------------------- prediction
@torch.no_grad()
def predict(loaded, x: torch.Tensor) -> list[dict]:
    out = []
    for spec, model in loaded:
        dev = next(model.parameters()).device
        p = torch.softmax(model(x.to(dev)).float(), dim=1)[0, 1].item()
        out.append(dict(key=spec["key"], name=spec["name"], p_cancer=p,
                        label=C.CLASS_NAMES[int(p >= C.THRESHOLD)], positive=p >= C.THRESHOLD,
                        metrics=spec["metrics"], what=spec["what"]))
    return out


def combine(results: list[dict]) -> dict:
    """Majority vote of the per-model labels; average probability and spread shown for context."""
    n = len(results)
    votes = sum(r["positive"] for r in results)
    probs = np.array([r["p_cancer"] for r in results])
    majority_positive = votes * 2 > n
    tie = votes * 2 == n                          # only possible if a model failed to load (2 models, 1-1)
    unanimous = votes in (0, n)
    return dict(n_models=n, votes_cancer=int(votes), positive=bool(majority_positive), tie=bool(tie),
                label="Undecided (tie)" if tie else C.CLASS_NAMES[int(majority_positive)],
                unanimous=bool(unanimous), mean_p=float(probs.mean()), min_p=float(probs.min()),
                max_p=float(probs.max()))
