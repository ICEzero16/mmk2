#!/usr/bin/env python3

import argparse
import base64
import json
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

import cv2
import numpy as np


def _encode_image_b64(image_bgr: np.ndarray, jpeg_quality: int = 95) -> str:
    ok, enc = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise ValueError("failed to encode image")
    return base64.b64encode(enc.tobytes()).decode("utf-8")


class InferenceClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 8899, timeout_sec: float = 3.0):
        self.base_url = f"http://{host}:{int(port)}"
        self.timeout_sec = float(timeout_sec)

    def _request(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
        req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")
            try:
                return json.loads(body)
            except Exception:
                return {"ok": False, "error": f"HTTP {e.code}: {body}"}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/health")

    def infer(
        self,
        image_bgr: np.ndarray,
        mode: str = "detect_and_classify",
        detector_class_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload = {
            "mode": str(mode),
            "image_b64": _encode_image_b64(image_bgr),
            "detector_class_name": detector_class_name,
        }
        return self._request("POST", "/infer", payload=payload)

    def detect(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        return self.infer(image_bgr, mode="detect")

    def classify(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        return self.infer(image_bgr, mode="classify")

    def detect_and_classify(self, image_bgr: np.ndarray, detector_class_name: Optional[str] = None) -> Dict[str, Any]:
        return self.infer(image_bgr, mode="detect_and_classify", detector_class_name=detector_class_name)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inference client demo (run in mmk2 env).")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8899)
    parser.add_argument("--timeout-sec", type=float, default=3.0)
    parser.add_argument("--image-path", type=str, default="")
    parser.add_argument("--mode", type=str, default="detect_and_classify", choices=("detect", "classify", "detect_and_classify"))
    parser.add_argument("--detector-class-name", type=str, default="")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    client = InferenceClient(host=args.host, port=args.port, timeout_sec=args.timeout_sec)

    health = client.health()
    print("[HEALTH]", json.dumps(health, ensure_ascii=False))

    if not args.image_path:
        return

    image = cv2.imread(args.image_path)
    if image is None:
        raise ValueError(f"failed to read image: {args.image_path}")

    result = client.infer(
        image_bgr=image,
        mode=args.mode,
        detector_class_name=(args.detector_class_name or None),
    )
    print("[INFER]", json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

