#!/usr/bin/env python3

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _resolve_model_ref(model_path: str) -> str:
    candidate = Path(model_path)
    if candidate.exists():
        return str(candidate)

    cwd_candidate = Path.cwd() / model_path
    if cwd_candidate.exists():
        return str(cwd_candidate)

    src_candidate = Path(__file__).resolve().parent / model_path
    if src_candidate.exists():
        return str(src_candidate)

    return model_path


def _normalize_label(text: str) -> str:
    return "".join(str(text).split()).lower()


def _list_images(folder: Path, recursive: bool) -> List[Path]:
    if recursive:
        files = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    else:
        files = [p for p in folder.glob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    files.sort()
    return files


def _collect_class_images(
    input_root: Path,
    recursive: bool,
    single_class_name: str,
) -> Dict[str, List[Path]]:
    class_to_images: Dict[str, List[Path]] = {}

    subdirs = [p for p in input_root.iterdir() if p.is_dir()]
    subdirs.sort()

    if subdirs:
        for cls_dir in subdirs:
            images = _list_images(cls_dir, recursive=recursive)
            if images:
                class_to_images[cls_dir.name] = images
        return class_to_images

    images = _list_images(input_root, recursive=recursive)
    if images:
        class_name = single_class_name.strip() or input_root.name
        class_to_images[class_name] = images
    return class_to_images


def _load_pil(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def _encode_images(
    model,
    processor,
    image_paths: List[Path],
    batch_size: int,
    device: str,
) -> np.ndarray:
    def _to_feature_tensor(output) -> torch.Tensor:
        if torch.is_tensor(output):
            return output
        # HF model output objects
        if hasattr(output, "image_embeds") and torch.is_tensor(output.image_embeds):
            return output.image_embeds
        if hasattr(output, "pooler_output") and torch.is_tensor(output.pooler_output):
            return output.pooler_output
        if hasattr(output, "last_hidden_state") and torch.is_tensor(output.last_hidden_state):
            # [B, T, D] -> use CLS token
            return output.last_hidden_state[:, 0, :]
        raise TypeError(f"Unsupported model output type for feature extraction: {type(output)}")

    feats: List[np.ndarray] = []
    for i in range(0, len(image_paths), batch_size):
        chunk = image_paths[i : i + batch_size]
        images = [_load_pil(p) for p in chunk]
        inputs = processor(images=images, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            if hasattr(model, "get_image_features"):
                raw = model.get_image_features(**inputs)
            else:
                raw = model(**inputs)
            image_features = _to_feature_tensor(raw)
        arr = image_features.detach().cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        arr = arr / norms
        feats.append(arr)
    return np.concatenate(feats, axis=0)


def _save_class_features(
    output_dir: Path,
    class_name: str,
    features: np.ndarray,
    image_paths: List[Path],
    normalize_label: bool,
) -> Path:
    label = _normalize_label(class_name) if normalize_label else class_name
    proto = features.mean(axis=0)
    proto = proto / (np.linalg.norm(proto) + 1e-12)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{label}.npz"
    np.savez_compressed(
        out_path,
        class_name=np.array(label),
        num_images=np.array(int(features.shape[0]), dtype=np.int32),
        feature_dim=np.array(int(features.shape[1]), dtype=np.int32),
        prototype=proto.astype(np.float32),
        features=features.astype(np.float32),
        image_paths=np.array([str(p) for p in image_paths], dtype=np.str_),
    )
    return out_path


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract SigLIP image features and save per-class json files.")
    parser.add_argument("--input-root", type=str, required=True, help="Root folder of class image folders.")
    parser.add_argument("--output-dir", type=str, default="models/siglip_features")
    parser.add_argument("--model-path", type=str, default="models/siglip2")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--recursive", action="store_true", help="Recursively read images inside each class folder.")
    parser.add_argument(
        "--single-class-name",
        type=str,
        default="",
        help="Used when input-root has images directly without subfolders.",
    )
    parser.add_argument(
        "--normalize-label",
        action="store_true",
        help="Normalize output class names to lowercase without spaces.",
    )
    return parser


def main() -> int:
    args = build_argparser().parse_args()

    input_root = Path(args.input_root).resolve()
    if not input_root.exists() or not input_root.is_dir():
        raise FileNotFoundError(f"input-root not found or not directory: {input_root}")
    output_dir = Path(args.output_dir).resolve()
    model_ref = _resolve_model_ref(str(args.model_path))

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")

    processor = AutoProcessor.from_pretrained(model_ref, local_files_only=True)
    model = AutoModel.from_pretrained(model_ref, local_files_only=True)
    model.eval()
    model.to(device)

    class_to_images = _collect_class_images(
        input_root=input_root,
        recursive=bool(args.recursive),
        single_class_name=args.single_class_name,
    )
    if not class_to_images:
        raise ValueError(f"No images found under: {input_root}")

    print(f"[INFO] model={model_ref}")
    print(f"[INFO] device={device}")
    print(f"[INFO] classes={len(class_to_images)}")

    total_images = 0
    for class_name, images in class_to_images.items():
        total_images += len(images)
        features = _encode_images(
            model=model,
            processor=processor,
            image_paths=images,
            batch_size=max(1, int(args.batch_size)),
            device=device,
        )
        out_path = _save_class_features(
            output_dir=output_dir,
            class_name=class_name,
            features=features,
            image_paths=images,
            normalize_label=bool(args.normalize_label),
        )
        print(f"[OK] {class_name}: {len(images)} images -> {out_path}")

    print(f"[DONE] total_images={total_images}, output_dir={output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
