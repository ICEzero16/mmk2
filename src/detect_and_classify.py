#!/usr/bin/env python3

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
from ultralytics import YOLO

from classifier import create_classifier


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _sanitize_name(text: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text.strip())
    return safe or "unknown"


def _clamp_bbox(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> Optional[Tuple[int, int, int, int]]:
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(1, min(x2, w))
    y2 = max(1, min(y2, h))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _crop_by_bbox(image_bgr, bbox: Tuple[int, int, int, int]):
    x1, y1, x2, y2 = bbox
    return image_bgr[y1:y2, x1:x2].copy()


def run_classify(
    image_path: str,
    det_model_path: str,
    cls_model_path: str,
    results_dir: str,
    bowl_class_name: str = "bowl",
    det_conf: float = 0.25,
) -> Dict:
    image_path_obj = Path(image_path)
    image_bgr = cv2.imread(str(image_path_obj))
    if image_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    save_root = Path(results_dir)
    _ensure_dir(save_root)

    det_model = YOLO(det_model_path)
    classifier = create_classifier("ultralytics", model_path=cls_model_path)

    det_result = det_model.predict(source=image_bgr, conf=float(det_conf), verbose=False)[0]
    names = det_result.names if hasattr(det_result, "names") else {}
    boxes = getattr(det_result, "boxes", None)
    if boxes is None or boxes.data is None:
        raise RuntimeError("Detection result has no boxes. Please check your YOLO detect model.")

    xyxy = boxes.xyxy.detach().cpu().numpy().astype(int)
    cls_ids = boxes.cls.detach().cpu().numpy().astype(int)
    confs = boxes.conf.detach().cpu().numpy()

    vis = image_bgr.copy()
    output_items: List[Dict] = []
    bowl_idx = 0

    h, w = image_bgr.shape[:2]
    for i in range(xyxy.shape[0]):
        cls_id = int(cls_ids[i])
        cls_name = str(names.get(cls_id, cls_id))
        if cls_name != bowl_class_name:
            continue

        bbox = _clamp_bbox(int(xyxy[i][0]), int(xyxy[i][1]), int(xyxy[i][2]), int(xyxy[i][3]), w, h)
        if bbox is None:
            continue
        x1, y1, x2, y2 = bbox
        crop = _crop_by_bbox(image_bgr, bbox)
        if crop.size == 0:
            continue

        bowl_idx += 1
        bowl_id = f"bowl_{bowl_idx:02d}"
        bowl_dir = save_root / bowl_id
        _ensure_dir(bowl_dir)

        crop_path = bowl_dir / "crop.png"
        cv2.imwrite(str(crop_path), crop)

        cls_preds = classifier.classify_and_postprocess(crop)
        top1 = cls_preds[0] if cls_preds else {"class": "unknown", "confidence": 0.0}

        color = (0, 200, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"{bowl_id} | {top1['class']} {top1['confidence']:.2f}"
        cv2.putText(vis, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

        item = {
            "id": bowl_id,
            "det_class": cls_name,
            "det_confidence": float(confs[i]),
            "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            "top1_class": str(top1.get("class", "unknown")),
            "top1_confidence": float(top1.get("confidence", 0.0)),
            "all_predictions": cls_preds,
            "crop_path": str(crop_path),
        }
        with open(bowl_dir / "result.json", "w", encoding="utf-8") as f:
            json.dump(item, f, ensure_ascii=False, indent=2)
        output_items.append(item)

    vis_path = save_root / f"{_sanitize_name(image_path_obj.stem)}_vis.jpg"
    summary_path = save_root / "summary.json"
    cv2.imwrite(str(vis_path), vis)

    summary = {
        "image_path": str(image_path_obj),
        "det_model_path": str(det_model_path),
        "cls_model_path": str(cls_model_path),
        "bowl_class_name": bowl_class_name,
        "total_bowls": len(output_items),
        "visualization_path": str(vis_path),
        "results": output_items,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect bowls first, then classify each bowl crop.")
    parser.add_argument("--image", type=str, required=True, help="Input image path")
    parser.add_argument("--det-model-path", type=str, required=True, help="YOLO detect model path")
    parser.add_argument("--cls-model-path", type=str, required=True, help="YOLO classification model path")
    parser.add_argument("--results-dir", type=str, default="results", help="Output directory")
    parser.add_argument("--bowl-class-name", type=str, default="bowl", help="Class name for bowl in detect model")
    parser.add_argument("--det-conf", type=float, default=0.25, help="Detection confidence threshold")
    return parser


def main() -> None:
    args = _build_argparser().parse_args()
    summary = run_classify(
        image_path=args.image,
        det_model_path=args.det_model_path,
        cls_model_path=args.cls_model_path,
        results_dir=args.results_dir,
        bowl_class_name=args.bowl_class_name,
        det_conf=args.det_conf,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
