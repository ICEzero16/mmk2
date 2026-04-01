#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, request, render_template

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
