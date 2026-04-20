#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path

import cv2

# Allow running this file directly: python src/servers_and_clients/test.py
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.append(str(THIS_DIR))

from inference_client import InferenceClient


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Simple test script for inference server (run in mmk2 env).")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8899)
    parser.add_argument("--timeout-sec", type=float, default=3.0)
    parser.add_argument("--image-path", type=str, default="", help="Optional. If set, run infer with this image.")
    parser.add_argument(
        "--mode",
        type=str,
        default="detect_and_classify",
        choices=("detect", "classify", "detect_and_classify"),
    )
    parser.add_argument("--detector-class-name", type=str, default="", help="Optional. e.g. bowl")
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    client = InferenceClient(host=args.host, port=args.port, timeout_sec=args.timeout_sec)

    print("=== Step 1: health check ===")
    health = client.health()
    print(json.dumps(health, ensure_ascii=False, indent=2))
    if not health.get("ok", False):
        print("\n[ERROR] Server is not reachable. Please start inference_server.py first.")
        return 1

    if not args.image_path:
        print("\n[INFO] health check passed. No --image-path provided, stop here.")
        return 0

    print("\n=== Step 2: inference test ===")
    image = cv2.imread(args.image_path)
    if image is None:
        print(f"[ERROR] Failed to read image: {args.image_path}")
        return 2

    result = client.infer(
        image_bgr=image,
        mode=args.mode,
        detector_class_name=(args.detector_class_name or None),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if not result.get("ok", False):
        return 3

    print("\n[INFO] inference test finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

