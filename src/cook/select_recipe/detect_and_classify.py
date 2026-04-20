#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
from ultralytics import YOLO

from classifier import create_classifier
from rule import select_recipe_from_ingredients


DEFAULT_CANDIDATE_LABELS = [
    "potato",
    "lotus root",
    "green pepper",
    "yellow pepper",
    "red pepper",
    "garlic",
    "ginger",
]

# English label -> Chinese ingredient name (rule uses Chinese)
DEFAULT_LABEL_MAP = {
    "potato": "土豆",
    "lotus root": "藕",
    "green pepper": "青椒",
    "yellow pepper": "黄椒",
    "red pepper": "红椒",
    "garlic": "大蒜",
    "ginger": "姜",
}


class ZeroShotIngredientClassifier:
    def __init__(
        self,
        ckpt: str = "models/siglip2",
        candidate_labels: Optional[List[str]] = None,
        label_map: Optional[Dict[str, str]] = None,
    ) -> None:
        self.candidate_labels = candidate_labels or list(DEFAULT_CANDIDATE_LABELS)
        self.label_map = label_map or dict(DEFAULT_LABEL_MAP)
        self._classifier = create_classifier(
            "siglip2",
            model_path=ckpt,
            candidate_labels=self.candidate_labels,
            post_kwargs={
                "conf_threshold": 0.0,
                "class_whitelist": None,
                "top_k": None,
            },
        )

    def classify_bgr(self, image_bgr) -> List[Dict]:
        if hasattr(self._classifier, "classify_and_postprocess"):
            outputs = self._classifier.classify_and_postprocess(image_bgr)
        else:
            outputs = self._classifier.classify(image_bgr)

        results: List[Dict] = []
        for x in outputs:
            label_en = str(x.get("class", "unknown"))
            label_zh = self.label_map.get(label_en, label_en)
            results.append(
                {
                    "label": label_en,
                    "label_zh": label_zh,
                    "score": float(x.get("confidence", 0.0)),
                }
            )
        return results


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _clamp_bbox(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    w: int,
    h: int,
) -> Optional[Tuple[int, int, int, int]]:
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


def _parse_csv_list(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def run_select_recipe(
    image_path: str,
    det_model_path: str,
    results_dir: str,
    bowl_class_name: str = "bowl",
    det_conf: float = 0.25,
    max_bowls: int = 0,
    zero_shot_ckpt: str = "models/siglip2",
    candidate_labels: Optional[List[str]] = None,
    target_dish: Optional[str] = None,
) -> Dict:
    image_path_obj = Path(image_path)
    image_bgr = cv2.imread(str(image_path_obj))
    if image_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    save_root = Path(results_dir)
    _ensure_dir(save_root)

    print("Starting detection and classification...")
    det_model = YOLO(det_model_path)
    classifier = ZeroShotIngredientClassifier(
        ckpt=zero_shot_ckpt,
        candidate_labels=candidate_labels,
    )

    det_result = det_model.predict(source=image_bgr, conf=float(det_conf), verbose=False)[0]

    print(f"Detection completed. Found {len(det_result.boxes)} total objects.")
    names = det_result.names if hasattr(det_result, "names") else {}
    boxes = getattr(det_result, "boxes", None)
    if boxes is None or boxes.data is None:
        raise RuntimeError("Detection result has no boxes. Please check your YOLO detect model.")

    xyxy = boxes.xyxy.detach().cpu().numpy().astype(int)
    cls_ids = boxes.cls.detach().cpu().numpy().astype(int)
    confs = boxes.conf.detach().cpu().numpy()

    bowl_indices = [
        i
        for i in range(xyxy.shape[0])
        if str(names.get(int(cls_ids[i]), cls_ids[i])) == bowl_class_name
    ]
    bowl_indices.sort(key=lambda i: float(confs[i]), reverse=True)
    if max_bowls > 0:
        bowl_indices = bowl_indices[:max_bowls]

    observed_ingredients: List[str] = []
    vis = image_bgr.copy()

    h, w = image_bgr.shape[:2]
    print("Processing detected bowls for ingredient classification...")
    for i in bowl_indices:
        bbox = _clamp_bbox(
            int(xyxy[i][0]),
            int(xyxy[i][1]),
            int(xyxy[i][2]),
            int(xyxy[i][3]),
            w,
            h,
        )
        if bbox is None:
            continue

        x1, y1, x2, y2 = bbox
        crop = _crop_by_bbox(image_bgr, bbox)
        if crop.size == 0:
            continue

        cls_preds = classifier.classify_bgr(crop)
        top1 = cls_preds[0] if cls_preds else {"label": "unknown", "label_zh": "unknown", "score": 0.0}
        top1_label_en = str(top1.get("label", "unknown"))
        top1_ingredient = str(top1.get("label_zh", "unknown"))
        if top1_ingredient != "unknown":
            observed_ingredients.append(top1_ingredient)

        color = (0, 200, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = top1_label_en
        cv2.putText(vis, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    
    print(f"Observed ingredients: {observed_ingredients}")

    rule_result = select_recipe_from_ingredients(observed_ingredients, target_dish=target_dish)
    vis_path = save_root / f"{image_path_obj.stem}_cls_bbox.jpg"
    cv2.imwrite(str(vis_path), vis)
    rule_result["visualization_path"] = str(vis_path)

    summary_path = save_root / "rule_result.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(rule_result, f, ensure_ascii=False, indent=2)

    return rule_result


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detect bowls -> zero-shot classify bowl contents -> rule-based dish selection",
    )
    parser.add_argument("--image", type=str, required=True, help="Input image path")
    parser.add_argument("--det-model-path", type=str, required=True, help="YOLO detect model path")
    parser.add_argument("--results-dir", type=str, default="results", help="Output directory")
    parser.add_argument("--bowl-class-name", type=str, default="bowl", help="Class name for bowl")
    parser.add_argument("--det-conf", type=float, default=0.8, help="Detection confidence threshold")
    parser.add_argument("--max-bowls", type=int, default=0, help="Max bowls to process, 0 means all")
    parser.add_argument(
        "--zero-shot-ckpt",
        type=str,
        default="models/siglip2",
        help="SigLIP2 model path (local) or HuggingFace checkpoint id",
    )
    parser.add_argument(
        "--candidate-labels",
        type=str,
        default=",".join(DEFAULT_CANDIDATE_LABELS),
        help="Comma-separated candidate labels",
    )
    parser.add_argument(
        "--target-dish",
        type=str,
        default="",
        help="Optional target dish. Empty means auto recommend.",
    )
    return parser


def main() -> None:
    args = _build_argparser().parse_args()
    rule_result = run_select_recipe(
        image_path=args.image,
        det_model_path=args.det_model_path,
        results_dir=args.results_dir,
        bowl_class_name=args.bowl_class_name,
        det_conf=args.det_conf,
        max_bowls=args.max_bowls,
        zero_shot_ckpt=args.zero_shot_ckpt,
        candidate_labels=_parse_csv_list(args.candidate_labels),
        target_dish=args.target_dish.strip() or None,
    )
    print(json.dumps(rule_result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
