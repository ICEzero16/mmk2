#!/usr/bin/env python3

import argparse
import base64
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Ensure `src` is importable when running this file directly from various cwd.
_SRC_CANDIDATES = [
    Path(__file__).resolve().parents[1],  # .../src
    Path.cwd() / "src",
]
for _p in _SRC_CANDIDATES:
    _ps = str(_p.resolve())
    if _p.exists() and _ps not in sys.path:
        sys.path.append(_ps)

from classifier import create_classifier
from detector import create_detector


def _decode_image_b64(image_b64: str) -> np.ndarray:
    if not image_b64:
        raise ValueError("image_b64 is empty")
    data = base64.b64decode(image_b64.encode("utf-8"))
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("failed to decode image")
    return img


def _clamp_bbox(bbox: Dict[str, Any], width: int, height: int) -> Optional[Tuple[int, int, int, int]]:
    if not isinstance(bbox, dict):
        return None
    required = ("x1", "y1", "x2", "y2")
    if not all(k in bbox for k in required):
        return None
    x1 = int(np.clip(int(bbox["x1"]), 0, width - 1))
    y1 = int(np.clip(int(bbox["y1"]), 0, height - 1))
    x2 = int(np.clip(int(bbox["x2"]), 0, width))
    y2 = int(np.clip(int(bbox["y2"]), 0, height))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return x1, y1, x2, y2


class InferenceService:
    def __init__(
        self,
        detector_model_path: str,
        detector_conf_thres: float,
        classifier_name: str,
        classifier_model_path: str,
        classifier_candidate_labels: Optional[List[str]],
        siglip_prototype: bool = False,
        siglip_prototype_dir: Optional[str] = None,
    ) -> None:
        self.detector = create_detector(
            "yolo",
            model_path=detector_model_path,
            post_kwargs={
                "conf_threshold": float(detector_conf_thres),
                "class_whitelist": None,
                "top_k": None,
                "add_center": True,
            },
        )

        classifier_kwargs: Dict[str, Any] = {"model_path": classifier_model_path}
        if classifier_name == "siglip2" and classifier_candidate_labels:
            classifier_kwargs["candidate_labels"] = classifier_candidate_labels
        if classifier_name == "siglip2":
            classifier_kwargs["prototype"] = bool(siglip_prototype)
            classifier_kwargs["prototype_dir"] = siglip_prototype_dir

        self.classifier = create_classifier(
            classifier_name,
            **classifier_kwargs,
            post_kwargs={
                "conf_threshold": 0.0,
                "class_whitelist": None,
                "top_k": None,
            },
        )

    def detect(self, image_bgr: np.ndarray) -> List[Dict[str, Any]]:
        return self.detector.detect_and_postprocess(image_bgr)

    def classify(self, image_bgr: np.ndarray) -> List[Dict[str, Any]]:
        if hasattr(self.classifier, "classify_and_postprocess"):
            return self.classifier.classify_and_postprocess(image_bgr)
        if hasattr(self.classifier, "detect_and_postprocess"):
            return self.classifier.detect_and_postprocess(image_bgr)
        if hasattr(self.classifier, "classify"):
            return self.classifier.classify(image_bgr)
        raise TypeError("classifier must provide classify_and_postprocess / detect_and_postprocess / classify")

    def classify_batch(self, images_bgr: List[np.ndarray]) -> List[List[Dict[str, Any]]]:
        if not images_bgr:
            return []
        if hasattr(self.classifier, "classify_batch_and_postprocess"):
            return self.classifier.classify_batch_and_postprocess(images_bgr)
        if hasattr(self.classifier, "classify_batch"):
            return self.classifier.classify_batch(images_bgr)
        return [self.classify(img) for img in images_bgr]

    def detect_and_classify(self, image_bgr: np.ndarray, detector_class_name: Optional[str] = None) -> Dict[str, Any]:
        detections = self.detect(image_bgr)
        if detector_class_name:
            target = str(detector_class_name).strip().lower()
            detections = [d for d in detections if str(d.get("class", "")).strip().lower() == target]

        h, w = image_bgr.shape[:2]
        crops: List[np.ndarray] = []
        valid_idx: List[int] = []
        for idx, det in enumerate(detections):
            clamped = _clamp_bbox(det.get("bbox", {}), w, h)
            if clamped is None:
                continue
            x1, y1, x2, y2 = clamped
            crop = image_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            valid_idx.append(idx)
            crops.append(crop)

        cls_batch = self.classify_batch(crops)
        out: List[Dict[str, Any]] = []
        cls_map = {idx: preds for idx, preds in zip(valid_idx, cls_batch)}
        for idx, det in enumerate(detections):
            preds = cls_map.get(idx, [])
            top1 = preds[0] if preds else None
            item = dict(det)
            item["classifier"] = {
                "top1_class": (str(top1.get("class", "")) if top1 is not None else None),
                "top1_confidence": (float(top1.get("confidence", 0.0)) if top1 is not None else 0.0),
                "predictions": preds,
            }
            out.append(item)

        return {"detections": out}


class InferenceHandler(BaseHTTPRequestHandler):
    service: Optional[InferenceService] = None
    start_ts: float = time.time()

    def _send_json(self, payload: Dict[str, Any], code: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/health":
            try:
                import torch

                cuda_available = bool(torch.cuda.is_available())
                cuda_count = int(torch.cuda.device_count())
                torch_version = str(torch.__version__)
            except Exception:
                cuda_available = False
                cuda_count = 0
                torch_version = "unknown"

            self._send_json(
                {
                    "ok": True,
                    "uptime_sec": round(time.time() - self.start_ts, 3),
                    "torch_version": torch_version,
                    "cuda_available": cuda_available,
                    "cuda_device_count": cuda_count,
                }
            )
            return
        self._send_json({"ok": False, "error": f"unsupported path: {self.path}"}, code=404)

    def do_POST(self) -> None:
        if self.service is None:
            self._send_json({"ok": False, "error": "service not initialized"}, code=500)
            return
        if self.path.rstrip("/") != "/infer":
            self._send_json({"ok": False, "error": f"unsupported path: {self.path}"}, code=404)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            mode = str(payload.get("mode", "detect_and_classify")).strip().lower()
            image_b64 = str(payload.get("image_b64", ""))
            detector_class_name = payload.get("detector_class_name", None)
            image_bgr = _decode_image_b64(image_b64)

            t0 = time.time()
            if mode == "detect":
                data = {"detections": self.service.detect(image_bgr)}
            elif mode == "classify":
                data = {"predictions": self.service.classify(image_bgr)}
            elif mode == "detect_and_classify":
                data = self.service.detect_and_classify(image_bgr, detector_class_name=detector_class_name)
            else:
                raise ValueError(f"unsupported mode: {mode}")
            latency_ms = (time.time() - t0) * 1000.0

            self._send_json({"ok": True, "mode": mode, "latency_ms": round(latency_ms, 2), "data": data})
        except Exception as e:
            self._send_json({"ok": False, "error": str(e)}, code=400)


def _parse_str_list(text: str) -> List[str]:
    return [x.strip() for x in str(text).split(",") if x.strip()]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inference server for detector + classifier (run in bigrobot env).")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8899)
    parser.add_argument("--detector-model-path", type=str, default="models/best.pt")
    parser.add_argument("--detector-conf-thres", type=float, default=0.8)
    parser.add_argument("--classifier-name", type=str, default="ultralytics", choices=("ultralytics", "siglip2"))
    parser.add_argument("--classifier-model-path", type=str, default="models/best_cls.pt")
    parser.add_argument("--siglip-prototype", action="store_true")
    parser.add_argument("--siglip-prototype-dir", type=str, default="models/siglip_features")
    parser.add_argument(
        "--classifier-candidate-labels",
        type=str,
        default="potato,lotus root,green pepper,yellow pepper,garlic,carrot,empty bowl",
    )
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    labels = _parse_str_list(args.classifier_candidate_labels)

    InferenceHandler.service = InferenceService(
        detector_model_path=args.detector_model_path,
        detector_conf_thres=float(args.detector_conf_thres),
        classifier_name=args.classifier_name,
        classifier_model_path=args.classifier_model_path,
        classifier_candidate_labels=labels,
        siglip_prototype=bool(args.siglip_prototype),
        siglip_prototype_dir=args.siglip_prototype_dir,
    )

    server = ThreadingHTTPServer((args.host, int(args.port)), InferenceHandler)
    print(f"[INFO] Inference server started at http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
