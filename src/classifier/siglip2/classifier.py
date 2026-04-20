from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image

from .config import DEFAULT_SIGLIP2_CLS_CONFIG


def _resolve_model_ref(model_path: str) -> str:
    candidate = Path(model_path)
    if candidate.exists():
        return str(candidate)

    cwd_candidate = Path.cwd() / model_path
    if cwd_candidate.exists():
        return str(cwd_candidate)

    src_candidate = Path(__file__).resolve().parents[2] / model_path
    if src_candidate.exists():
        return str(src_candidate)

    return model_path


def _to_rgb_pil(image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")

    if not isinstance(image, np.ndarray):
        raise TypeError("Siglip2ZeroShotClassifier.classify expects numpy.ndarray or PIL.Image.Image")

    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        return Image.fromarray(rgb)
    if image.ndim == 3 and image.shape[2] == 3:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)
    if image.ndim == 3 and image.shape[2] == 4:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        return Image.fromarray(rgb)

    raise ValueError(f"Unsupported image shape: {image.shape}")


class Siglip2ZeroShotClassifier:
    """SigLIP2 zero-shot image classifier with unified classify(image) output."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        candidate_labels: Optional[List[str]] = None,
        local_files_only: Optional[bool] = None,
        device: Optional[int] = None,
    ):
        try:
            from transformers import pipeline as hf_pipeline
        except ImportError as exc:
            raise ImportError(
                "Missing dependency 'transformers'. Please run: pip install transformers"
            ) from exc

        if model_path is None:
            model_path = DEFAULT_SIGLIP2_CLS_CONFIG["model_path"]
        if candidate_labels is None:
            candidate_labels = list(DEFAULT_SIGLIP2_CLS_CONFIG["candidate_labels"])
        if local_files_only is None:
            local_files_only = bool(DEFAULT_SIGLIP2_CLS_CONFIG["local_files_only"])

        if not candidate_labels:
            raise ValueError("candidate_labels cannot be empty for zero-shot classification")

        self.candidate_labels = [str(x) for x in candidate_labels]
        self._label_to_idx = {label: idx for idx, label in enumerate(self.candidate_labels)}
        self.model_ref = _resolve_model_ref(str(model_path))

        self.model = hf_pipeline(
            task="zero-shot-image-classification",
            model=self.model_ref,
            local_files_only=bool(local_files_only),
            device=device,
        )

    def classify(self, image):
        pil_image = _to_rgb_pil(image)
        outputs = self.model(pil_image, candidate_labels=self.candidate_labels)
        return self._format_outputs(outputs)

    def classify_batch(self, images):
        if not images:
            return []

        pil_images = [_to_rgb_pil(img) for img in images]
        outputs = self.model(pil_images, candidate_labels=self.candidate_labels)
        if isinstance(outputs, dict):
            outputs = [outputs]

        return [self._format_outputs(items) for items in outputs]

    def _format_outputs(self, outputs):
        predictions = []
        for item in outputs:
            label = str(item.get("label", "unknown"))
            score = float(item.get("score", 0.0))
            predictions.append(
                {
                    "class_id": int(self._label_to_idx.get(label, -1)),
                    "class": label,
                    "confidence": score,
                }
            )

        return predictions
