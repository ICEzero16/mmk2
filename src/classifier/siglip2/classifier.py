from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
        prototype: bool = False,
        prototype_dir: Optional[str] = None,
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

        self.prototype = bool(prototype)
        self.model_ref = _resolve_model_ref(str(model_path))
        self.candidate_labels = [str(x) for x in (candidate_labels or [])]

        if self.prototype:
            self._init_prototype_backend(
                local_files_only=bool(local_files_only),
                prototype_dir=prototype_dir,
            )
        else:
            if not self.candidate_labels:
                raise ValueError("candidate_labels cannot be empty for zero-shot classification")
            self._label_to_idx = {label: idx for idx, label in enumerate(self.candidate_labels)}
            self.model = hf_pipeline(
                task="zero-shot-image-classification",
                model=self.model_ref,
                local_files_only=bool(local_files_only),
                device=device,
            )

    def classify(self, image):
        if self.prototype:
            features = self._encode_images([_to_rgb_pil(image)])
            return self._classify_from_features(features[0])

        pil_image = _to_rgb_pil(image)
        outputs = self.model(pil_image, candidate_labels=self.candidate_labels)
        return self._format_outputs(outputs)

    def classify_batch(self, images):
        if not images:
            return []

        if self.prototype:
            pil_images = [_to_rgb_pil(img) for img in images]
            features = self._encode_images(pil_images)
            return [self._classify_from_features(features[i]) for i in range(features.shape[0])]

        pil_images = [_to_rgb_pil(img) for img in images]
        outputs = self.model(pil_images, candidate_labels=self.candidate_labels)
        if isinstance(outputs, dict):
            outputs = [outputs]

        return [self._format_outputs(items) for items in outputs]

    def _init_prototype_backend(
        self,
        local_files_only: bool,
        prototype_dir: Optional[str],
    ) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "Prototype mode requires 'transformers' and 'torch'."
            ) from exc

        if prototype_dir is None:
            prototype_dir = "models/siglip_features"

        self._torch = torch
        self._processor = AutoProcessor.from_pretrained(
            self.model_ref,
            local_files_only=bool(local_files_only),
        )
        self._embed_model = AutoModel.from_pretrained(
            self.model_ref,
            local_files_only=bool(local_files_only),
        )
        self._embed_model.eval()

        self._prototype_labels, self._prototype_vectors = self._load_prototypes(prototype_dir)
        self._label_to_idx = {label: idx for idx, label in enumerate(self._prototype_labels)}

    def _load_prototypes(self, prototype_dir: str) -> Tuple[List[str], np.ndarray]:
        root = Path(prototype_dir)
        if not root.exists():
            raise FileNotFoundError(f"prototype_dir not found: {prototype_dir}")

        labels: List[str] = []
        vectors: List[np.ndarray] = []
        files = sorted(root.glob("*.npz"))
        if not files:
            raise ValueError(f"no prototype npz found in: {prototype_dir}")

        for fp in files:
            with np.load(fp, allow_pickle=False) as data:
                label = str(data["class_name"].item()) if "class_name" in data else fp.stem
                arr = None
                if "features" in data:
                    arr = np.asarray(data["features"], dtype=np.float32)
                elif "embeddings" in data:
                    arr = np.asarray(data["embeddings"], dtype=np.float32)
                elif "prototype" in data:
                    arr = np.asarray(data["prototype"], dtype=np.float32)
                if arr is None:
                    raise ValueError(f"prototype npz has no valid features: {fp}")

            if arr.ndim == 1:
                arr = arr[None, :]
            if arr.ndim != 2 or arr.shape[1] <= 0:
                raise ValueError(f"invalid feature shape in {fp}: {arr.shape}")

            mean_vec = arr.mean(axis=0)
            norm = np.linalg.norm(mean_vec) + 1e-12
            mean_vec = mean_vec / norm

            labels.append(label)
            vectors.append(mean_vec.astype(np.float32))

        proto_mat = np.stack(vectors, axis=0)
        return labels, proto_mat

    def _encode_images(self, pil_images: List[Image.Image]) -> np.ndarray:
        def _to_feature_tensor(output):
            if self._torch.is_tensor(output):
                return output
            if hasattr(output, "image_embeds") and self._torch.is_tensor(output.image_embeds):
                return output.image_embeds
            if hasattr(output, "pooler_output") and self._torch.is_tensor(output.pooler_output):
                return output.pooler_output
            if hasattr(output, "last_hidden_state") and self._torch.is_tensor(output.last_hidden_state):
                return output.last_hidden_state[:, 0, :]
            raise TypeError(f"Unsupported model output type for feature extraction: {type(output)}")

        model_device = next(self._embed_model.parameters()).device
        with self._torch.no_grad():
            inputs = self._processor(images=pil_images, return_tensors="pt")
            inputs = {k: v.to(model_device) for k, v in inputs.items()}
            if hasattr(self._embed_model, "get_image_features"):
                raw = self._embed_model.get_image_features(**inputs)
            else:
                raw = self._embed_model(**inputs)
            image_features = _to_feature_tensor(raw)
            image_features = image_features.detach().cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(image_features, axis=1, keepdims=True) + 1e-12
        return image_features / norms

    def _classify_from_features(self, image_feature: np.ndarray) -> List[Dict[str, float]]:
        sims = self._prototype_vectors @ image_feature  # cosine similarity
        order = np.argsort(-sims)
        predictions = []
        for idx in order.tolist():
            predictions.append(
                {
                    "class_id": int(idx),
                    "class": str(self._prototype_labels[idx]),
                    "confidence": float(sims[idx]),
                }
            )
        return predictions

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
