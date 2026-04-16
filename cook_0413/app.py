#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import atexit
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

DISHES: List[Dict] = [
    {
        "id": "garlic_potato_pepper",
        "name": "青椒土豆丝",
        "subtitle": "Green peppers and potatoes",
        "description": "Green pepper and potato is a home-cooked dish mainly made of potatoes and green peppers, belonging to the Shandong cuisine.",
        "thumbnail": "/static/images/pepper_and_potato.jpg",
        "preview": "/static/images/pepper_and_potato.jpg",
        "ingredients": [
            {"name": "Garlic", "classifier": "garlic", "image": "/static/images/garlic.jpg"},
            {"name": "Potato", "classifier": "potato", "image": "/static/images/potato.jpg"},
            {"name": "GreenPepper", "classifier": "greenpepper", "image": "/static/images/pepper.jpg"},
        ],
    },
    {
        "id": "double_pepper_garlic",
        "name": "素炒三丝",
        "subtitle": "Stir-Fried Three Shreds with Vegetables",
        "description": "Stir-fried Three Shreds is a home-style vegetarian dish made by stir-frying three kinds of plant-based ingredients cut into thin strips, and the main ingredients are chosen for their variety.。",
        "thumbnail": "/static/images/carrot_potato_pepper.jpg",
        "preview": "/static/images/carrot_potato_pepper.jpg",
        "ingredients": [
            {"name": "Garlic", "classifier": "pepper", "image": "/static/images/garlic.jpg"},
            {"name": "Carrot", "classifier": "garlic", "image": "/static/images/carrot.jpg"},
            {"name": "Lettuce", "classifier": "garlic", "image": "/static/images/lettuce.jpg"},
            {"name": "Potato", "classifier": "garlic", "image": "/static/images/potato.jpg"},
        ],
    },
]


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _serialize_dish(dish: Dict) -> Dict:
    return {
        "id": dish["id"],
        "name": dish["name"],
        "subtitle": dish["subtitle"],
        "description": dish["description"],
        "thumbnail": dish.get("thumbnail", ""),
        "preview": dish.get("preview", ""),
        "ingredients": [
            {
                "name": item.get("name", ""),
                "image": item.get("image", ""),
            }
            for item in dish["ingredients"]
        ],
    }


class CameraStreamService:
    def __init__(self, display_height: int = 540, jpeg_quality: int = 80):
        self.display_height = int(display_height)
        self.jpeg_quality = int(jpeg_quality)

        self.frame_cond = threading.Condition()
        self.latest_jpeg: Optional[bytes] = None
        self.frame_id = 0

        self.mode = "init"
        self.error_message = ""
        self._controller = None
        self._last_retry_ts = 0.0

        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def _try_init_controller(self) -> bool:
        try:
            if str(SRC_DIR) not in sys.path:
                sys.path.insert(0, str(SRC_DIR))
            from robot.mmk2_controller import MMK2Controller

            self._controller = MMK2Controller()
            self.mode = "robot"
            self.error_message = ""
            return True
        except Exception as exc:
            self._controller = None
            self.mode = "mock"
            self.error_message = f"机器人相机初始化失败，当前使用演示画面: {exc}"
            return False

    def _encode_and_publish(self, image_bgr: np.ndarray) -> None:
        ok, enc = cv2.imencode(
            ".jpg",
            image_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )
        if not ok:
            return
        with self.frame_cond:
            self.latest_jpeg = enc.tobytes()
            self.frame_id += 1
            self.frame_cond.notify_all()

    def _decorate_robot_frame(self, img_head: np.ndarray) -> np.ndarray:
        h, w = img_head.shape[:2]
        show_w = int(w * (self.display_height / max(h, 1)))
        vis = cv2.resize(img_head, (show_w, self.display_height), interpolation=cv2.INTER_AREA)
        cv2.rectangle(vis, (16, 14), (440, 86), (235, 248, 255), -1)
        cv2.rectangle(vis, (16, 14), (440, 86), (176, 214, 238), 2)
        cv2.putText(vis, "Robot Camera Live", (28, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (55, 92, 121), 2)
        cv2.putText(vis, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), (28, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (62, 104, 136), 1)
        return vis

    def _build_mock_frame(self, tick: int) -> np.ndarray:
        width = int(self.display_height * 16 / 9)
        frame = np.full((self.display_height, width, 3), 245, dtype=np.uint8)

        for y in range(self.display_height):
            alpha = y / max(self.display_height - 1, 1)
            frame[y, :, 0] = int(255 - alpha * 22)
            frame[y, :, 1] = int(255 - alpha * 12)
            frame[y, :, 2] = 255

        pulse = 140 + int(40 * np.sin(tick / 8.0))
        cv2.rectangle(frame, (36, 28), (width - 36, self.display_height - 28), (pulse, 198, 235), 3)

        title = "Robot Camera Preview (Mock)"
        msg = "Waiting for hardware camera stream"
        cv2.putText(frame, title, (56, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (64, 110, 145), 2)
        cv2.putText(frame, msg, (56, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (84, 126, 158), 2)
        cv2.putText(frame, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), (56, 188), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (90, 133, 166), 2)
        if self.error_message:
            cv2.putText(frame, "Camera fallback enabled", (56, self.display_height - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (87, 126, 160), 2)
        return frame

    def _capture_loop(self) -> None:
        self._try_init_controller()
        tick = 0
        while not self.stop_event.is_set():
            tick += 1

            if self.mode == "robot" and self._controller is not None:
                try:
                    img_head, _, _, _ = next(self._controller.mmk2.camera)
                    if img_head is not None:
                        self._encode_and_publish(self._decorate_robot_frame(img_head))
                        continue
                except Exception as exc:
                    self.mode = "mock"
                    self.error_message = f"机器人相机读取失败，已切换演示画面: {exc}"
                    self._controller = None

            now = time.time()
            if now - self._last_retry_ts > 5.0:
                self._last_retry_ts = now
                self._try_init_controller()

            self._encode_and_publish(self._build_mock_frame(tick))
            time.sleep(0.05)

    def stream_generator(self):
        last_id = -1
        while True:
            with self.frame_cond:
                if self.frame_id == last_id:
                    self.frame_cond.wait(timeout=0.08)
                current_id = self.frame_id
                jpg = self.latest_jpeg

            if jpg is None or current_id == last_id:
                continue

            last_id = current_id
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                + jpg
                + b"\r\n"
            )

    def get_meta(self) -> Dict:
        with self.frame_cond:
            frame_id = self.frame_id
        return {
            "mode": self.mode,
            "error_message": self.error_message,
            "frame_id": frame_id,
        }

    def shutdown(self) -> None:
        self.stop_event.set()


class AutoCookRunner:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc: Optional[subprocess.Popen] = None
        self.status = "idle"
        self.return_code: Optional[int] = None
        self.started_at: Optional[str] = None
        self.finished_at: Optional[str] = None
        self.last_command: List[str] = []
        self.logs = deque(maxlen=600)

    def _append_log(self, line: str) -> None:
        clean = line.rstrip("\n")
        if not clean:
            return
        self.logs.append(f"[{_ts()}] {clean}")

    def _read_output_thread(self, proc: subprocess.Popen) -> None:
        try:
            if proc.stdout is None:
                return
            for line in iter(proc.stdout.readline, ""):
                if not line:
                    break
                self._append_log(line)
        except Exception as exc:
            self._append_log(f"读取 test_auto_cook_0413 输出失败: {exc}")

    def _wait_thread(self, proc: subprocess.Popen) -> None:
        rc = proc.wait()
        with self.lock:
            self.return_code = rc
            self.finished_at = datetime.now().isoformat(timespec="seconds")
            self.status = "finished" if rc == 0 else "failed"
            self.proc = None
        self._append_log(f"test_auto_cook_0413 结束，返回码={rc}")

    def start(self, ingredients: List[str]) -> Dict:
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                return {"ok": False, "message": "已有做菜任务正在运行，请稍候。"}

            cmd = [
                sys.executable,
                "src/test_auto_cook_0413.py",
                "--detector-model-path",
                "/home/locobot/ssd/mmk2/src/models/best.pt",
                "--classifier-model-path",
                "/home/locobot/ssd/mmk2/src/models/best_cls.pt",
                "--ingredients",
                ",".join(ingredients),
            ]

            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(PROJECT_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
            except Exception as exc:
                self.status = "failed"
                self.return_code = -1
                self.finished_at = datetime.now().isoformat(timespec="seconds")
                msg = f"启动 test_auto_cook_0413 失败: {exc}"
                self._append_log(msg)
                return {"ok": False, "message": msg}

            self.proc = proc
            self.status = "running"
            self.return_code = None
            self.started_at = datetime.now().isoformat(timespec="seconds")
            self.finished_at = None
            self.last_command = cmd
            self.logs.clear()
            self._append_log("已启动 test_auto_cook_0413，正在执行做菜流程。")
            self._append_log("执行命令: " + " ".join(cmd))

            threading.Thread(target=self._read_output_thread, args=(proc,), daemon=True).start()
            threading.Thread(target=self._wait_thread, args=(proc,), daemon=True).start()

            return {"ok": True, "message": "做菜任务已启动。"}

    def stop(self) -> Dict:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                return {"ok": False, "message": "当前没有运行中的做菜任务。"}
            proc = self.proc

        try:
            proc.terminate()
            rc = proc.wait(timeout=4)
            with self.lock:
                self.status = "failed"
                self.return_code = rc
                self.finished_at = datetime.now().isoformat(timespec="seconds")
                self.proc = None
            self._append_log(f"任务已手动停止，返回码={rc}")
            return {"ok": True, "message": "任务已停止。"}
        except Exception as exc:
            return {"ok": False, "message": f"停止任务失败: {exc}"}

    def get_status(self) -> Dict:
        with self.lock:
            running = self.proc is not None and self.proc.poll() is None
            data = {
                "status": self.status,
                "running": running,
                "return_code": self.return_code,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "last_command": self.last_command,
            }
        return data

    def get_logs(self, limit: int = 80) -> List[str]:
        limit = max(1, min(int(limit), 300))
        return list(self.logs)[-limit:]


def create_app(host: str = "0.0.0.0", port: int = 8090) -> Flask:
    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
        static_url_path="/static",
    )

    camera_service = CameraStreamService()
    cook_runner = AutoCookRunner()

    session_lock = threading.Lock()
    session_state = {
        "dish_id": None,
        "dish_name": None,
        "ingredients_display": [],
        "ingredients_classifier": [],
        "selected_at": None,
    }

    def _find_dish(dish_id: str) -> Optional[Dict]:
        for dish in DISHES:
            if dish["id"] == dish_id:
                return dish
        return None

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/camera")
    def camera_page():
        return render_template("camera.html")

    @app.get("/api/dishes")
    def api_dishes():
        return jsonify({"dishes": [_serialize_dish(d) for d in DISHES]})

    @app.post("/api/select-dish")
    def api_select_dish():
        payload = request.get_json(silent=True) or {}
        dish_id = str(payload.get("dishId", "")).strip()
        dish = _find_dish(dish_id)
        if not dish:
            return jsonify({"ok": False, "message": "未找到对应菜品。"}), 404

        ingredients_display = [x["name"] for x in dish["ingredients"]]
        ingredients_classifier = [x["classifier"] for x in dish["ingredients"]]
        start_result = cook_runner.start(ingredients_classifier)
        if not start_result.get("ok", False):
            return jsonify(start_result), 400

        with session_lock:
            session_state["dish_id"] = dish["id"]
            session_state["dish_name"] = dish["name"]
            session_state["ingredients_display"] = ingredients_display
            session_state["ingredients_classifier"] = ingredients_classifier
            session_state["selected_at"] = datetime.now().isoformat(timespec="seconds")

        return jsonify(
            {
                "ok": True,
                "message": "已进入相机演示模式，后端已启动做菜任务。",
                "redirect": "/camera",
            }
        ), 200

    @app.get("/api/session")
    def api_session():
        with session_lock:
            session_copy = dict(session_state)
        return jsonify(
            {
                "session": session_copy,
                "cook": cook_runner.get_status(),
                "camera": camera_service.get_meta(),
            }
        )

    @app.get("/api/logs")
    def api_logs():
        limit = request.args.get("limit", default=80, type=int)
        return jsonify({"logs": cook_runner.get_logs(limit=limit)})

    @app.post("/api/stop")
    def api_stop():
        result = cook_runner.stop()
        return jsonify(result), (200 if result["ok"] else 400)

    @app.get("/api/stream.mjpg")
    def api_stream_mjpg():
        return Response(
            camera_service.stream_generator(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.get("/api/health")
    def api_health():
        return jsonify({"ok": True, "time": datetime.now().isoformat(timespec="seconds")})

    def _cleanup() -> None:
        camera_service.shutdown()
        cook_runner.stop()

    atexit.register(_cleanup)
    app.config["COOK_0413_BIND"] = {"host": host, "port": port}
    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cook 0413 demo web server")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(host=args.host, port=args.port)
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
