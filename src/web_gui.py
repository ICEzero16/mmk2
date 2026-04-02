#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import base64
import json
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, request, render_template

from detector import (
    DEFAULT_ARUCO_CONFIG,
    DEFAULT_MANUAL_BBOX_CONFIG,
    DEFAULT_YOLO_CONFIG,
    DetectorWrapper,
    create_detector,
)
from pc import PointCloudConfig, PointCloudWorker

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, "web_gui_pages", "templates")
STATIC_DIR = os.path.join(BASE_DIR, "web_gui_pages", "static")



class MMK2WebGUI:
    def __init__(self, host="0.0.0.0", port=8080, display_height=480, jpeg_quality=65):
        self.host = host
        self.port = port
        self.display_height = int(display_height)
        self.jpeg_quality = int(jpeg_quality)

        from robot.mmk2_controller import MMK2Controller
        self.controller = MMK2Controller()

        self.state_lock = threading.Lock()
        self.frame_cond = threading.Condition()
        self.log_lock = threading.Lock()

        self.state = {
            "arm_type": "left_arm",
            "gripper_value": 30,
            "angle_x": 0.0,
            "angle_y": 90.0,
            "angle_z": 0.0,
            "ready_distance": 0.10,
            "rush_distance": 0.13,
            "delta_spine": 0.0,
            "click_target_base_position": None,
        }

        self.latest_head = None
        self.latest_depth = None
        self.latest_jpeg = None
        self.frame_id = 0

        self.logs = deque(maxlen=500)
        self.action_executor = ThreadPoolExecutor(max_workers=1)
        self.stop_event = threading.Event()

        self.pc_config = PointCloudConfig.from_env()
        self.pc_worker = None
        self.detector_lock = threading.Lock()
        self.detector_run_lock = threading.Lock()
        self.detector_cache = {}
        self.detector_runtime_key = None
        self.detector_runtime_instance = None
        registry = getattr(DetectorWrapper, "_REGISTRY", {}) or {}
        supported = tuple(sorted(registry.keys()))
        self.supported_detectors = supported if supported else ("aruco", "yolo")
        self.detector_default_configs = self._build_detector_default_configs()
        self.detector_active_key = None

        self.app = Flask(__name__, template_folder=TEMPLATE_DIR, static_folder=STATIC_DIR, static_url_path="/static")
        # Keep template changes visible without enabling Flask debug mode.
        self.app.config["TEMPLATES_AUTO_RELOAD"] = True
        self.app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
        self.app.jinja_env.auto_reload = True
        self._setup_routes()

        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()
        self._start_pointcloud_worker()

        self.log("Web GUI initialized")

    def log(self, msg):
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        with self.log_lock:
            self.logs.append(line)
        print(line)

    def _update_state_from_params(self, params):
        with self.state_lock:
            if "arm_type" in params and params["arm_type"] in ("left_arm", "right_arm"):
                self.state["arm_type"] = params["arm_type"]
            if "gripper_value" in params:
                self.state["gripper_value"] = int(params["gripper_value"])
            for k in ("angle_x", "angle_y", "angle_z", "ready_distance", "rush_distance", "delta_spine"):
                if k in params:
                    self.state[k] = float(params[k])

    def _snapshot_controls(self):
        with self.state_lock:
            s = dict(self.state)
        angles = {"x": float(s["angle_x"]), "y": float(s["angle_y"]), "z": float(s["angle_z"])}
        gripper_val = float(s["gripper_value"]) / 55.0
        return s, angles, gripper_val

    def _capture_loop(self):
        self.log("Camera capture thread started")
        while not self.stop_event.is_set():
            try:
                img_head, img_depth, _, _ = next(self.controller.mmk2.camera)
            except Exception as e:
                self.log(f"camera read failed: {e}")
                time.sleep(0.2)
                continue

            if img_head is None:
                continue

            h, w = img_head.shape[:2]
            show_w = int(w * (self.display_height / h))
            vis = cv2.resize(img_head, (show_w, self.display_height), interpolation=cv2.INTER_AREA)

            with self.state_lock:
                arm = self.state["arm_type"]
                click_pose = self.state["click_target_base_position"]

            cv2.putText(vis, "Click image to set target", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(vis, f"Arm: {arm}", (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            if click_pose is not None:
                cv2.putText(
                    vis,
                    f"Target base: {click_pose['X']:.3f}, {click_pose['Y']:.3f}, {click_pose['Z']:.3f}",
                    (10, 82),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (255, 210, 80),
                    2,
                )

            ok, enc = cv2.imencode(
                ".jpg",
                vis,
                [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
            )
            if not ok:
                continue

            with self.frame_cond:
                self.latest_head = img_head
                self.latest_depth = img_depth
                self.latest_jpeg = enc.tobytes()
                self.frame_id += 1
                self.frame_cond.notify_all()

    def _stream_generator(self):
        last_id = -1
        while True:
            with self.frame_cond:
                if self.frame_id == last_id:
                    self.frame_cond.wait(timeout=0.05)
                frame_id = self.frame_id
                jpg = self.latest_jpeg

            if jpg is None:
                time.sleep(0.01)
                continue
            if frame_id == last_id:
                continue

            last_id = frame_id
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                + jpg
                + b"\r\n"
            )

    def _set_click_target_from_norm(self, nx, ny):
        with self.frame_cond:
            img_head = None if self.latest_head is None else self.latest_head.copy()
            img_depth = None if self.latest_depth is None else self.latest_depth.copy()

        if img_head is None or img_depth is None:
            raise RuntimeError("尚未收到相机帧")

        h, w = img_head.shape[:2]
        x = int(np.clip(nx, 0.0, 1.0) * (w - 1))
        y = int(np.clip(ny, 0.0, 1.0) * (h - 1))

        depth_mm = float(img_depth[y, x])
        if depth_mm <= 1.0:
            raise RuntimeError("点击点深度无效，请点击有深度区域")

        fx = float(self.controller.camera_intrinsic[0, 0])
        fy = float(self.controller.camera_intrinsic[1, 1])
        cx = float(self.controller.camera_intrinsic[0, 2])
        cy = float(self.controller.camera_intrinsic[1, 2])

        Z = depth_mm / 1000.0
        X = (x - cx) * Z / fx
        Y = (y - cy) * Z / fy
        target_cam = {"X": X, "Y": Y, "Z": Z}

        obj_base_pose = self.controller.convert_camera_to_base(target_cam)
        click_target = {
            "class": "click_point",
            "X": round(float(obj_base_pose[0]), 4),
            "Y": round(float(obj_base_pose[1]), 4),
            "Z": round(float(obj_base_pose[2]), 4),
        }

        self.controller.click_target_base_position = click_target

        arm = "left_arm" if click_target["Y"] > 0 else "right_arm"
        with self.state_lock:
            self.state["arm_type"] = arm
            self.state["click_target_base_position"] = click_target

        self.log(f"click set target cam=({X:.3f},{Y:.3f},{Z:.3f}) base=({click_target['X']},{click_target['Y']},{click_target['Z']}) arm={arm}")
        return {"target_cam": target_cam, "target_base": click_target, "arm_type": arm}

    def _dispatch_action(self, action, params):
        self._update_state_from_params(params)
        self.log(f"action queued: {action}")
        self.action_executor.submit(self._execute_action, action)

    def _snapshot_latest_rgbd(self):
        with self.frame_cond:
            if self.latest_head is None or self.latest_depth is None:
                return None
            return self.frame_id, self.latest_head.copy(), self.latest_depth.copy()

    def _snapshot_latest_head(self):
        with self.frame_cond:
            if self.latest_head is None:
                return None
            return self.frame_id, self.latest_head.copy()

    def _build_detector_default_configs(self):
        fallback_yolo = {
            "model_path": str(DEFAULT_YOLO_CONFIG.get("model_path", "yolo11x.onnx")),
            "conf_threshold": float(DEFAULT_YOLO_CONFIG.get("conf_threshold", 0.6)),
            "class_whitelist": DEFAULT_YOLO_CONFIG.get("class_whitelist"),
            "top_k": DEFAULT_YOLO_CONFIG.get("top_k"),
            "add_center": bool(DEFAULT_YOLO_CONFIG.get("add_center", True)),
        }
        aruco_default_id = int(DEFAULT_ARUCO_CONFIG.get("aruco_dict", cv2.aruco.DICT_4X4_1000))
        fallback_aruco = {
            "aruco_dict": self._aruco_dict_id_to_name(aruco_default_id) or aruco_default_id,
            "marker_size": float(DEFAULT_ARUCO_CONFIG.get("marker_size", 0.04)),
        }
        fallback_manual_bbox = {
            "class_name": str(DEFAULT_MANUAL_BBOX_CONFIG.get("class_name", "bowl")),
            "confidence": float(DEFAULT_MANUAL_BBOX_CONFIG.get("confidence", 1.0)),
            "persist_selection": bool(DEFAULT_MANUAL_BBOX_CONFIG.get("persist_selection", True)),
            "window_name": str(DEFAULT_MANUAL_BBOX_CONFIG.get("window_name", "Manual BBox Selector")),
            "show_crosshair": bool(DEFAULT_MANUAL_BBOX_CONFIG.get("show_crosshair", True)),
            "from_center": bool(DEFAULT_MANUAL_BBOX_CONFIG.get("from_center", False)),
            "enable_interactive_select": bool(DEFAULT_MANUAL_BBOX_CONFIG.get("enable_interactive_select", True)),
            "add_center": bool(DEFAULT_MANUAL_BBOX_CONFIG.get("add_center", True)),
            "default_bbox": None,
        }

        cfg = {
            "yolo": dict(fallback_yolo),
            "aruco": dict(fallback_aruco),
            "manual_bbox": dict(fallback_manual_bbox),
        }
        json_paths = {
            "yolo": os.path.join(BASE_DIR, "detector", "yolo", "config.json"),
            "aruco": os.path.join(BASE_DIR, "detector", "aruco", "config.json"),
            "manual_bbox": os.path.join(BASE_DIR, "detector", "manual_bbox", "config.json"),
        }

        for name, path in json_paths.items():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    cfg[name].update(data)
            except Exception as e:
                self.log(f"detector default config fallback to python for {name}: {e}")

        return cfg

    @staticmethod
    def _aruco_name_to_id_map():
        return {
            name: value
            for name, value in vars(cv2.aruco).items()
            if name.startswith("DICT_") and isinstance(value, int)
        }

    @classmethod
    def _aruco_dict_id_to_name(cls, aruco_id: int):
        id_to_name = {}
        for name, value in cls._aruco_name_to_id_map().items():
            if value not in id_to_name:
                id_to_name[value] = name
        return id_to_name.get(int(aruco_id))

    @classmethod
    def _resolve_aruco_dict_id(cls, value):
        if isinstance(value, int):
            return int(value)

        if value is None:
            return int(cv2.aruco.DICT_4X4_1000)

        name_to_id = cls._aruco_name_to_id_map()
        s = str(value).strip()
        if not s:
            return int(cv2.aruco.DICT_4X4_1000)

        if s in name_to_id:
            return int(name_to_id[s])

        if s.lstrip("-").isdigit():
            return int(s)

        raise ValueError(
            f"Unknown aruco_dict '{value}'. Supported: {', '.join(sorted(name_to_id.keys()))}"
        )

    @staticmethod
    def _to_bool(v, default=False):
        if isinstance(v, bool):
            return v
        if v is None:
            return bool(default)
        s = str(v).strip().lower()
        if s in ("1", "true", "yes", "y", "on"):
            return True
        if s in ("0", "false", "no", "n", "off"):
            return False
        return bool(default)

    @staticmethod
    def _normalize_manual_bbox_value(raw_bbox):
        if raw_bbox is None:
            return None

        if isinstance(raw_bbox, dict):
            if not all(k in raw_bbox for k in ("x1", "y1", "x2", "y2")):
                raise ValueError("default_bbox must include x1,y1,x2,y2")
            x1 = int(raw_bbox["x1"])
            y1 = int(raw_bbox["y1"])
            x2 = int(raw_bbox["x2"])
            y2 = int(raw_bbox["y2"])
        elif isinstance(raw_bbox, (list, tuple)):
            if len(raw_bbox) != 4:
                raise ValueError("default_bbox list/tuple must contain 4 values")
            x1, y1, x2, y2 = [int(v) for v in raw_bbox]
        elif isinstance(raw_bbox, str):
            text = raw_bbox.strip()
            if not text:
                return None
            parts = [x.strip() for x in text.split(",")]
            if len(parts) != 4:
                raise ValueError("default_bbox string format must be 'x1,y1,x2,y2'")
            x1, y1, x2, y2 = [int(float(v)) for v in parts]
        else:
            raise ValueError("default_bbox must be object, list, tuple, string, or null")

        if x2 <= x1 or y2 <= y1:
            raise ValueError("default_bbox requires x2>x1 and y2>y1")
        return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}

    def _normalize_detector_config(self, detector_name: str, config):
        name = str(detector_name or "").strip().lower()
        base = dict(self.detector_default_configs.get(name, {}))
        user_cfg = dict(config or {})

        if name == "yolo":
            if "model_path" in user_cfg and user_cfg["model_path"] is not None:
                base["model_path"] = str(user_cfg["model_path"]).strip() or base["model_path"]
            if "conf_threshold" in user_cfg and user_cfg["conf_threshold"] is not None:
                base["conf_threshold"] = float(user_cfg["conf_threshold"])
            if "class_whitelist" in user_cfg:
                raw = user_cfg["class_whitelist"]
                if raw is None or raw == "":
                    base["class_whitelist"] = None
                elif isinstance(raw, str):
                    items = [x.strip() for x in raw.split(",")]
                    items = [x for x in items if x]
                    base["class_whitelist"] = items or None
                elif isinstance(raw, (list, tuple)):
                    items = [str(x).strip() for x in raw if str(x).strip()]
                    base["class_whitelist"] = items or None
                else:
                    base["class_whitelist"] = None
            if "top_k" in user_cfg:
                raw_top_k = user_cfg["top_k"]
                if raw_top_k is None or raw_top_k == "":
                    base["top_k"] = None
                else:
                    top_k = int(raw_top_k)
                    base["top_k"] = top_k if top_k > 0 else None
            if "add_center" in user_cfg:
                base["add_center"] = self._to_bool(user_cfg["add_center"], default=True)
            return base

        if name == "aruco":
            if "aruco_dict" in user_cfg and user_cfg["aruco_dict"] is not None:
                base["aruco_dict"] = user_cfg["aruco_dict"]
            if "marker_size" in user_cfg and user_cfg["marker_size"] is not None:
                base["marker_size"] = float(user_cfg["marker_size"])
            aruco_id = self._resolve_aruco_dict_id(base.get("aruco_dict"))
            base["aruco_dict"] = self._aruco_dict_id_to_name(aruco_id) or aruco_id
            return base

        if name == "manual_bbox":
            if "class_name" in user_cfg and user_cfg["class_name"] is not None:
                base["class_name"] = str(user_cfg["class_name"]).strip() or "bowl"
            if "confidence" in user_cfg and user_cfg["confidence"] is not None:
                base["confidence"] = float(user_cfg["confidence"])
            if "persist_selection" in user_cfg:
                base["persist_selection"] = self._to_bool(user_cfg["persist_selection"], default=True)
            if "window_name" in user_cfg and user_cfg["window_name"] is not None:
                base["window_name"] = str(user_cfg["window_name"])
            if "show_crosshair" in user_cfg:
                base["show_crosshair"] = self._to_bool(user_cfg["show_crosshair"], default=True)
            if "from_center" in user_cfg:
                base["from_center"] = self._to_bool(user_cfg["from_center"], default=False)
            if "enable_interactive_select" in user_cfg:
                base["enable_interactive_select"] = self._to_bool(user_cfg["enable_interactive_select"], default=True)
            if "add_center" in user_cfg:
                base["add_center"] = self._to_bool(user_cfg["add_center"], default=True)
            if "default_bbox" in user_cfg:
                base["default_bbox"] = self._normalize_manual_bbox_value(user_cfg["default_bbox"])
            else:
                base["default_bbox"] = self._normalize_manual_bbox_value(base.get("default_bbox"))
            return base

        return base

    @staticmethod
    def _detector_cache_key(detector_name: str, normalized_config: dict):
        name = str(detector_name or "").strip().lower()
        cfg_text = json.dumps(normalized_config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return f"{name}:{cfg_text}"

    def _create_detector_with_config(self, detector_name: str, normalized_config: dict):
        name = str(detector_name or "").strip().lower()
        if name == "yolo":
            return create_detector(
                "yolo",
                model_path=normalized_config.get("model_path"),
                post_kwargs={
                    "conf_threshold": float(normalized_config.get("conf_threshold", 0.6)),
                    "class_whitelist": normalized_config.get("class_whitelist"),
                    "top_k": normalized_config.get("top_k"),
                    "add_center": bool(normalized_config.get("add_center", True)),
                },
            )
        if name == "aruco":
            aruco_id = self._resolve_aruco_dict_id(normalized_config.get("aruco_dict"))
            return create_detector(
                "aruco",
                aruco_dict=aruco_id,
                post_kwargs={"marker_size": float(normalized_config.get("marker_size", 0.04))},
            )
        if name == "manual_bbox":
            return create_detector(
                "manual_bbox",
                class_name=str(normalized_config.get("class_name", "bowl")),
                confidence=float(normalized_config.get("confidence", 1.0)),
                persist_selection=bool(normalized_config.get("persist_selection", True)),
                window_name=str(normalized_config.get("window_name", "Manual BBox Selector")),
                show_crosshair=bool(normalized_config.get("show_crosshair", True)),
                from_center=bool(normalized_config.get("from_center", False)),
                default_bbox=normalized_config.get("default_bbox"),
                enable_interactive_select=False,
                post_kwargs={
                    "conf_threshold": 0.0,
                    "class_whitelist": None,
                    "top_k": 1,
                    "add_center": bool(normalized_config.get("add_center", True)),
                },
            )
        return create_detector(name)

    def _next_default_display_name(self, detector_name: str):
        name = str(detector_name or "").strip().lower()
        with self.detector_lock:
            count = sum(1 for item in self.detector_cache.values() if item.get("name") == name)
        return f"{name}_{count + 1}"

    def _load_detector(self, detector_name: str, config=None, model_name: str = None):
        name = str(detector_name or "").strip().lower()
        if name not in self.supported_detectors:
            supported = ", ".join(self.supported_detectors)
            raise ValueError(f"unsupported detector '{name}', supported: {supported}")

        explicit_display_name = str(model_name or "").strip()
        normalized_config = self._normalize_detector_config(name, config)
        cache_key = self._detector_cache_key(name, normalized_config)

        with self.detector_lock:
            if explicit_display_name:
                duplicate = any(
                    str(item.get("display_name", "")).strip().lower() == explicit_display_name.lower()
                    for item in self.detector_cache.values()
                )
                if duplicate:
                    raise ValueError(f"duplicate model name: '{explicit_display_name}'")

            existing = self.detector_cache.get(cache_key)
            if existing is not None:
                # If same config but new explicit name, keep the old profile and add a new named one.
                if explicit_display_name and explicit_display_name != existing.get("display_name", existing.get("name")):
                    alias_key = f"{cache_key}::name::{explicit_display_name}"
                    alias_existing = self.detector_cache.get(alias_key)
                    if alias_existing is not None:
                        self.detector_active_key = alias_key
                        if self.detector_runtime_key != alias_key:
                            self.detector_runtime_key = None
                            self.detector_runtime_instance = None
                        return alias_key, alias_existing, True

                    alias_entry = {
                        "key": alias_key,
                        "name": name,
                        "display_name": explicit_display_name,
                        "config": normalized_config,
                        "created_ts": time.time(),
                    }
                    self.detector_cache[alias_key] = alias_entry
                    self.detector_active_key = alias_key
                    self.detector_runtime_key = None
                    self.detector_runtime_instance = None
                    return alias_key, alias_entry, False

                self.detector_active_key = cache_key
                if self.detector_runtime_key != cache_key:
                    self.detector_runtime_key = None
                    self.detector_runtime_instance = None
                return cache_key, existing, True

        display_name = explicit_display_name or self._next_default_display_name(name)
        entry = {
            "key": cache_key,
            "name": name,
            "display_name": display_name,
            "config": normalized_config,
            "created_ts": time.time(),
        }
        with self.detector_lock:
            existing = self.detector_cache.get(cache_key)
            if existing is None:
                self.detector_cache[cache_key] = entry
                self.log(f"detector loaded: {name} key={cache_key[:24]}...")
                self.detector_active_key = cache_key
                self.detector_runtime_key = None
                self.detector_runtime_instance = None
                return cache_key, entry, False

            if explicit_display_name:
                existing["display_name"] = explicit_display_name
            self.detector_active_key = cache_key
            if self.detector_runtime_key != cache_key:
                self.detector_runtime_key = None
                self.detector_runtime_instance = None
            return cache_key, existing, True

    def _switch_active_detector(self, detector_key: str):
        key = str(detector_key or "").strip()
        with self.detector_lock:
            entry = self.detector_cache.get(key)
            if entry is None:
                return None
            self.detector_active_key = key
            if self.detector_runtime_key != key:
                self.detector_runtime_key = None
                self.detector_runtime_instance = None
            return entry

    def _remove_detector(self, detector_key: str):
        key = str(detector_key or "").strip()
        with self.detector_lock:
            entry = self.detector_cache.pop(key, None)
            if entry is None:
                return None

            if self.detector_active_key == key:
                self.detector_active_key = None
            if self.detector_runtime_key == key:
                self.detector_runtime_key = None
                self.detector_runtime_instance = None
            return entry

    def _ensure_active_detector(self):
        with self.detector_lock:
            active_key = self.detector_active_key
            if active_key is not None and active_key in self.detector_cache:
                return active_key

            if self.detector_cache:
                # Prefer reusing an existing loaded config profile before creating a new default one.
                entries = list(self.detector_cache.values())
                entries.sort(key=lambda x: float(x.get("created_ts", 0.0)), reverse=True)
                chosen_key = entries[0]["key"]
                self.detector_active_key = chosen_key
                if self.detector_runtime_key != chosen_key:
                    self.detector_runtime_key = None
                    self.detector_runtime_instance = None
                return chosen_key

        raise RuntimeError("尚未加载任何 detector，请先在 Detector 页面点击“加载模型”")

    def _list_loaded_detectors(self):
        with self.detector_lock:
            entries = list(self.detector_cache.values())
            active_key = self.detector_active_key
        entries.sort(key=lambda x: float(x.get("created_ts", 0.0)))
        payload = []
        for item in entries:
            payload.append(
                {
                    "key": item["key"],
                    "name": item["name"],
                    "display_name": item.get("display_name", item["name"]),
                    "config": item["config"],
                    "created_ts": float(item.get("created_ts", 0.0)),
                    "active": item["key"] == active_key,
                }
            )
        return payload

    def _get_detector_entry(self, detector_key: str):
        with self.detector_lock:
            return self.detector_cache.get(detector_key)

    def _get_or_build_runtime_detector(self, detector_key: str, entry: dict):
        with self.detector_lock:
            if self.detector_runtime_key == detector_key and self.detector_runtime_instance is not None:
                return self.detector_runtime_instance

        detector = self._create_detector_with_config(entry["name"], entry["config"])
        with self.detector_lock:
            self.detector_runtime_key = detector_key
            self.detector_runtime_instance = detector
        return detector

    def _set_manual_bbox_for_detector(self, detector_key: str, bbox: dict):
        raw_key = str(detector_key or "").strip()
        key = raw_key if raw_key else self._ensure_active_detector()
        normalized_bbox = self._normalize_manual_bbox_value(bbox)
        if normalized_bbox is None:
            raise ValueError("manual bbox is empty")

        with self.detector_run_lock:
            with self.detector_lock:
                entry = self.detector_cache.get(key)
                if entry is None:
                    raise RuntimeError("detector key not found")
                if str(entry.get("name", "")).strip().lower() != "manual_bbox":
                    raise RuntimeError("active detector is not manual_bbox")

                cfg = dict(entry.get("config", {}) or {})
                cfg["default_bbox"] = dict(normalized_bbox)
                entry["config"] = cfg

                runtime = None
                if self.detector_runtime_key == key:
                    runtime = self.detector_runtime_instance

            if runtime is not None:
                raw_detector = getattr(runtime, "detector", None)
                if raw_detector is None or not hasattr(raw_detector, "set_bbox"):
                    raise RuntimeError("manual_bbox runtime does not support set_bbox")
                ok = raw_detector.set_bbox(normalized_bbox)
                if not ok:
                    raise RuntimeError("failed to set manual bbox on runtime detector")

        return key, normalized_bbox

    def _clear_manual_bbox_for_detector(self, detector_key: str):
        raw_key = str(detector_key or "").strip()
        key = raw_key if raw_key else self._ensure_active_detector()

        with self.detector_run_lock:
            with self.detector_lock:
                entry = self.detector_cache.get(key)
                if entry is None:
                    raise RuntimeError("detector key not found")
                if str(entry.get("name", "")).strip().lower() != "manual_bbox":
                    raise RuntimeError("active detector is not manual_bbox")

                cfg = dict(entry.get("config", {}) or {})
                cfg["default_bbox"] = None
                entry["config"] = cfg

                runtime = None
                if self.detector_runtime_key == key:
                    runtime = self.detector_runtime_instance

            if runtime is not None:
                raw_detector = getattr(runtime, "detector", None)
                if raw_detector is not None and hasattr(raw_detector, "clear_bbox"):
                    raw_detector.clear_bbox()

        return key

    def _run_detector_on_latest_frame(self, detector_key: str = None):
        snap = self._snapshot_latest_head()
        if snap is None:
            raise RuntimeError("尚未收到相机帧")
        frame_id, img_head = snap

        if detector_key is None:
            detector_key = self._ensure_active_detector()

        entry = self._get_detector_entry(detector_key)
        if entry is None:
            raise RuntimeError("指定 detector 未加载，请先加载模型")

        detector_name = entry["name"]
        run_kwargs = {}
        if detector_name == "aruco":
            run_kwargs["camera_intrinsic"] = self.controller.camera_intrinsic
            run_kwargs["camera_dist_coeffs"] = self.controller.camera_distCoeffs

        with self.detector_run_lock:
            detector = self._get_or_build_runtime_detector(detector_key, entry)
            vis_frame, detections = detector.run(img_head, **run_kwargs)
        ok, enc = cv2.imencode(
            ".jpg",
            vis_frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )
        if not ok:
            raise RuntimeError("检测结果图像编码失败")

        return {
            "ok": True,
            "frame_id": int(frame_id),
            "frame_width": int(vis_frame.shape[1]),
            "frame_height": int(vis_frame.shape[0]),
            "detector": detector_name,
            "display_name": entry.get("display_name", detector_name),
            "detector_key": detector_key,
            "detector_config": entry["config"],
            "count": int(len(detections)),
            "detections": detections,
            "image_jpeg_b64": base64.b64encode(enc.tobytes()).decode("ascii"),
            "ts_unix": time.time(),
        }

    def _start_pointcloud_worker(self):
        if not self.pc_config.enabled:
            self.log("PointCloud worker disabled by MMK2_PC_ENABLE=0")
            return
        if self.pc_config.enforce_base_origin and self.pc_config.target_frame != "base_link":
            self.log(
                f"PointCloud target_frame override: {self.pc_config.target_frame} -> base_link "
                "(MMK2_PC_ENFORCE_BASE_ORIGIN=1)"
            )
            self.pc_config.target_frame = "base_link"
        self.pc_worker = PointCloudWorker(
            frame_provider=self._snapshot_latest_rgbd,
            camera_intrinsic=self.controller.camera_intrinsic,
            config=self.pc_config,
            log_fn=self.log,
        )
        self.pc_worker.start()

    def _execute_action(self, action):
        s, angles, gripper_val = self._snapshot_controls()
        arm = s["arm_type"]
        ready_distance = float(s["ready_distance"])
        rush_distance = float(s["rush_distance"])
        delta_spine = float(s["delta_spine"])

        try:
            if action == "click_grasp":
                self.controller.trigger_select_grasp_flow(arm, gripper_val, angles)
            elif action == "click_move":
                self.controller.trigger_move_flow(arm, gripper_val, angles)
            elif action == "place":
                self.controller.trigger_place_flow(arm, 1.0, angles)
            elif action == "set_spine":
                self.controller.set_spine_pose(-delta_spine)
            elif action == "head_reset":
                self.controller.set_head_pose(0, -1.08)
            elif action == "head_45":
                self.controller.set_head_pose(0, -0.7854)
            elif action == "head_25":
                self.controller.set_head_pose(0, -0.45)
            elif action == "head_0":
                self.controller.set_head_pose(0, 0.0)
            elif action == "move_ready":
                self.controller.move_to_ready_position(arm, None, ready_distance, angles, use_click_target=True)
            elif action == "move_rush":
                self.controller.move_to_grasp_position(arm, forward_distance=rush_distance)
            elif action == "grasp":
                self.controller.set_gripper_val(arm, gripper_val=gripper_val)
            elif action == "open_door":
                self.controller.trigger_open_door_flow()
            elif action == "pour_low":
                self.controller.mmk2.pour_low()
            elif action == "pour_high":
                self.controller.mmk2.pour_high()
            elif action == "pour_rotate":
                self.controller.mmk2.pour_rotate()
            elif action.startswith("move_arm_"):
                move_type = action.replace("move_arm_", "")
                self.controller.move_arm_position(arm, move_type)
            elif action == "down_all":
                self.controller.mmk2.reset_stop()
            elif action == "reset_arms":
                self.controller.mmk2.reset_start("all_arm")
            elif action == "back_left":
                self.controller.mmk2.back_arm("left_arm")
            elif action == "back_right":
                self.controller.mmk2.back_arm("right_arm")
            elif action == "reset_spine":
                self.controller.mmk2.set_robot_spine(0.0)
            elif action == "throw":
                self.controller.throw_trash()
            elif action == "base_f_500":
                self.controller.move_by_base("forward", 500)
            elif action == "base_f_1000":
                self.controller.move_by_base("forward", 1000)
            elif action == "base_f_2000":
                self.controller.move_by_base("forward", 2000)
            elif action == "base_b_500":
                self.controller.move_by_base("backward", 500)
            elif action == "base_b_1000":
                self.controller.move_by_base("backward", 1000)
            elif action == "base_b_2000":
                self.controller.move_by_base("backward", 2000)
            elif action == "base_l_200":
                self.controller.move_by_base("left", 200)
            elif action == "base_l_500":
                self.controller.move_by_base("left", 500)
            elif action == "base_l_1000":
                self.controller.move_by_base("left", 1000)
            elif action == "base_r_200":
                self.controller.move_by_base("right", 200)
            elif action == "base_r_500":
                self.controller.move_by_base("right", 500)
            elif action == "base_r_1000":
                self.controller.move_by_base("right", 1000)
            else:
                self.log(f"unknown action: {action}")
                return

            self.log(f"action done: {action}")
        except Exception as e:
            self.log(f"action failed: {action}, error={e}")

    def _setup_routes(self):
        app = self.app

        @app.after_request
        def add_no_cache_headers(resp):
            if resp.mimetype == "text/html":
                resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
                resp.headers["Pragma"] = "no-cache"
                resp.headers["Expires"] = "0"
            return resp

        @app.route("/")
        def index():
            return render_template("index.html")

        @app.route("/pages/<page_name>")
        def render_page(page_name):
            # Keep template loading local to TEMPLATE_DIR and avoid path traversal.
            if "/" in page_name or "\\" in page_name or ".." in page_name:
                abort(400)
            template_name = page_name if page_name.endswith(".html") else f"{page_name}.html"
            return render_template(template_name)

        @app.route("/stream.mjpeg")
        def stream_mjpeg():
            return Response(
                self._stream_generator(),
                mimetype="multipart/x-mixed-replace; boundary=frame",
                headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
            )

        @app.route("/api/click", methods=["POST"])
        def api_click():
            data = request.get_json(silent=True) or {}
            nx = float(data.get("nx", -1.0))
            ny = float(data.get("ny", -1.0))
            if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
                return jsonify({"ok": False, "error": "nx/ny must be within [0,1]"}), 400

            try:
                click_data = self._set_click_target_from_norm(nx, ny)
                return jsonify({"ok": True, **click_data})
            except Exception as e:
                return jsonify({"ok": False, "error": str(e)}), 500

        @app.route("/api/action", methods=["POST"])
        def api_action():
            data = request.get_json(silent=True) or {}
            action = str(data.get("action", "")).strip()
            params = data.get("params", {}) or {}
            if not action:
                return jsonify({"ok": False, "error": "missing action"}), 400

            self._dispatch_action(action, params)
            return jsonify({"ok": True, "queued": action})

        @app.route("/api/state")
        def api_state():
            with self.state_lock:
                snap = dict(self.state)
            return jsonify({"ok": True, **snap})

        @app.route("/api/logs")
        def api_logs():
            with self.log_lock:
                lines = list(self.logs)
            return jsonify({"ok": True, "logs": lines})

        @app.route("/api/pcd")
        def api_pcd():
            if self.pc_worker is None:
                return jsonify({"ok": False, "error": "pointcloud worker disabled"}), 503

            payload = self.pc_worker.get_latest_payload()
            if payload is None:
                err = self.pc_worker.get_latest_error() or "pointcloud not ready"
                return jsonify({"ok": False, "error": err}), 503
            return jsonify(payload)

        @app.route("/api/pcd_raw")
        def api_pcd_raw():
            if self.pc_worker is None:
                return jsonify({"ok": False, "error": "pointcloud worker disabled"}), 503

            payload = self.pc_worker.get_latest_raw_payload()
            if payload is None:
                err = self.pc_worker.get_latest_error() or "raw pointcloud not available"
                return jsonify({"ok": False, "error": err}), 503
            return jsonify(payload)

        @app.route("/api/detector/list")
        def api_detector_list():
            self.detector_default_configs = self._build_detector_default_configs()
            default_detector = "yolo" if "yolo" in self.supported_detectors else self.supported_detectors[0]
            return jsonify(
                {
                    "ok": True,
                    "detectors": list(self.supported_detectors),
                    "default": default_detector,
                    "defaults": self.detector_default_configs,
                    "loaded": self._list_loaded_detectors(),
                    "active_key": self.detector_active_key,
                }
            )

        @app.route("/api/detector/load", methods=["POST"])
        def api_detector_load():
            data = request.get_json(silent=True) or {}
            detector_name = str(data.get("name", "")).strip().lower()
            config = data.get("config", {}) or {}
            model_name = str(data.get("model_name", "")).strip()
            if not detector_name:
                return jsonify({"ok": False, "error": "missing detector name"}), 400

            if detector_name not in self.supported_detectors:
                return (
                    jsonify(
                        {
                            "ok": False,
                            "error": f"unsupported detector '{detector_name}'",
                            "supported": list(self.supported_detectors),
                        }
                    ),
                    400,
                )

            try:
                cache_key, entry, cache_hit = self._load_detector(detector_name, config=config, model_name=model_name)
                return jsonify(
                    {
                        "ok": True,
                        "detector": detector_name,
                        "display_name": entry.get("display_name", detector_name),
                        "detector_key": cache_key,
                        "config": entry["config"],
                        "cache_hit": bool(cache_hit),
                        "loaded": self._list_loaded_detectors(),
                        "active_key": self.detector_active_key,
                    }
                )
            except Exception as e:
                return jsonify({"ok": False, "error": str(e)}), 500

        @app.route("/api/detector/switch", methods=["POST"])
        def api_detector_switch():
            data = request.get_json(silent=True) or {}
            detector_key = str(data.get("key", "")).strip()
            if not detector_key:
                return jsonify({"ok": False, "error": "missing detector key"}), 400

            entry = self._switch_active_detector(detector_key)
            if entry is None:
                return jsonify({"ok": False, "error": "detector key not found"}), 404

            return jsonify(
                {
                    "ok": True,
                    "active_key": self.detector_active_key,
                    "detector": entry["name"],
                    "display_name": entry.get("display_name", entry["name"]),
                    "config": entry["config"],
                    "loaded": self._list_loaded_detectors(),
                }
            )

        @app.route("/api/detector/remove", methods=["POST"])
        def api_detector_remove():
            data = request.get_json(silent=True) or {}
            detector_key = str(data.get("key", "")).strip()
            if not detector_key:
                return jsonify({"ok": False, "error": "missing detector key"}), 400

            removed = self._remove_detector(detector_key)
            if removed is None:
                return jsonify({"ok": False, "error": "detector key not found"}), 404

            return jsonify(
                {
                    "ok": True,
                    "removed_key": detector_key,
                    "removed_name": removed.get("display_name", removed.get("name")),
                    "active_key": self.detector_active_key,
                    "loaded": self._list_loaded_detectors(),
                }
            )

        @app.route("/api/detector/manual_bbox", methods=["POST"])
        def api_detector_manual_bbox():
            data = request.get_json(silent=True) or {}
            detector_key = str(data.get("key", "")).strip() or None
            clear_flag = bool(data.get("clear", False))

            try:
                if clear_flag:
                    resolved_key = self._clear_manual_bbox_for_detector(detector_key)
                    entry = self._get_detector_entry(resolved_key)
                    return jsonify(
                        {
                            "ok": True,
                            "detector_key": resolved_key,
                            "bbox": None,
                            "detector_config": None if entry is None else entry.get("config", {}),
                        }
                    )

                bbox = data.get("bbox")
                if bbox is None:
                    return jsonify({"ok": False, "error": "missing bbox"}), 400
                resolved_key, normalized_bbox = self._set_manual_bbox_for_detector(detector_key, bbox)
                entry = self._get_detector_entry(resolved_key)
                return jsonify(
                    {
                        "ok": True,
                        "detector_key": resolved_key,
                        "bbox": normalized_bbox,
                        "detector_config": None if entry is None else entry.get("config", {}),
                    }
                )
            except ValueError as e:
                return jsonify({"ok": False, "error": str(e)}), 400
            except RuntimeError as e:
                return jsonify({"ok": False, "error": str(e)}), 404
            except Exception as e:
                return jsonify({"ok": False, "error": str(e)}), 500

        @app.route("/api/detector/run")
        def api_detector_run():
            detector_key = str(request.args.get("key", "")).strip() or None
            if detector_key is not None and self._get_detector_entry(detector_key) is None:
                return jsonify({"ok": False, "error": "detector key not found"}), 404

            try:
                payload = self._run_detector_on_latest_frame(detector_key=detector_key)
                return jsonify(payload)
            except RuntimeError as e:
                return jsonify({"ok": False, "error": str(e)}), 503
            except Exception as e:
                return jsonify({"ok": False, "error": str(e)}), 500

    def run(self):
        self.log(f"Starting web server at http://{self.host}:{self.port}")
        try:
            self.app.run(host=self.host, port=self.port, debug=False, threaded=True)
        finally:
            self.stop_event.set()
            if self.pc_worker is not None:
                self.pc_worker.stop()


def main():
    parser = argparse.ArgumentParser(description="MMK2 Web GUI (low-latency)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--display-height", type=int, default=480)
    parser.add_argument("--jpeg-quality", type=int, default=65)
    args = parser.parse_args()

    gui = MMK2WebGUI(
        host=args.host,
        port=args.port,
        display_height=args.display_height,
        jpeg_quality=args.jpeg_quality,
    )
    gui.run()


if __name__ == "__main__":
    main()
