#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from typing import List

import numpy as np
import requests

from tf_provider.http_provider.provider import HttpProviderConfig, HttpTransformProvider


def _parse_targets(primary: str, extras: List[str]) -> List[str]:
    targets = []
    for item in [primary] + list(extras or []):
        name = str(item).strip()
        if not name:
            continue
        if name not in targets:
            targets.append(name)
    return targets


def _print_http_raw(tf_url: str, target: str, source: str, timeout_s: float) -> None:
    print(f"\n[RAW HTTP] target={target}, source={source}")
    try:
        resp = requests.get(
            tf_url,
            params={"target": target, "source": source},
            timeout=timeout_s,
        )
    except Exception as e:
        print(f"request failed: {e}")
        return

    print(f"status={resp.status_code}")
    try:
        payload = resp.json()
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    except Exception:
        text = resp.text.strip()
        print(text if text else "<empty body>")


def _print_transform(T: np.ndarray) -> None:
    print("matrix_4x4 =")
    print(np.array2string(T, precision=6, suppress_small=True))
    xyz = T[:3, 3]
    print(f"translation_xyz = [{xyz[0]:.6f}, {xyz[1]:.6f}, {xyz[2]:.6f}]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test TF HTTP provider and print return values.")
    parser.add_argument("--url", type=str, default="http://127.0.0.1:8765/tf")
    parser.add_argument("--target", type=str, default="base_link")
    parser.add_argument("--source", type=str, default="head_camera_link")
    parser.add_argument("--extra-target", action="append", default=[], help="Additional target frame(s) to test.")
    parser.add_argument("--timeout", type=float, default=0.8)
    parser.add_argument("--cache-ttl", type=float, default=0.2)
    parser.add_argument("--repeat", type=int, default=1, help="Repeat provider query count for each target.")
    parser.add_argument("--show-raw", action="store_true", help="Show raw HTTP status/body before provider query.")
    args = parser.parse_args()

    targets = _parse_targets(args.target, args.extra_target)
    cfg = HttpProviderConfig(
        tf_url=str(args.url),
        timeout_s=max(0.1, float(args.timeout)),
        cache_ttl_s=max(0.0, float(args.cache_ttl)),
    )
    provider = HttpTransformProvider(cfg)

    print("[CONFIG]")
    print(f"url={cfg.tf_url}")
    print(f"timeout_s={cfg.timeout_s}")
    print(f"cache_ttl_s={cfg.cache_ttl_s}")
    print(f"source={args.source}")
    print(f"targets={targets}")

    for target in targets:
        if args.show_raw:
            _print_http_raw(cfg.tf_url, target=target, source=args.source, timeout_s=cfg.timeout_s)

        for i in range(max(1, int(args.repeat))):
            print(f"\n[PROVIDER] query#{i + 1} target={target}, source={args.source}")
            try:
                T = provider.get_transform(target_frame=target, source_frame=args.source)
                _print_transform(T)
            except Exception as e:
                print(f"provider.get_transform failed: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()

