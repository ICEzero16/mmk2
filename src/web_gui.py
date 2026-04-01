#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, render_template_string

HTML_PAGE = """
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MMK2 Web Control</title>
  <style>
    :root {
      --bg: #0b1118;
      --panel: #121a24;
      --card: #182331;
      --text: #e8eff8;
      --muted: #8fa3bb;
      --accent: #15c39a;
      --danger: #ff6b6b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: radial-gradient(circle at 20% 10%, #1a2738 0%, var(--bg) 55%);
      color: var(--text);
      font-family: "Noto Sans SC", "PingFang SC", "Microsoft YaHei", sans-serif;
    }
    .wrap {
      display: grid;
      grid-template-columns: minmax(320px, 2fr) minmax(360px, 1fr);
      gap: 14px;
      padding: 14px;
      min-height: 100vh;
    }
    .panel {
      background: linear-gradient(180deg, #1a2635 0%, var(--panel) 100%);
      border: 1px solid #26374d;
      border-radius: 12px;
      padding: 12px;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
    }
    .video-box {
      position: relative;
      overflow: hidden;
      border-radius: 10px;
      border: 1px solid #304660;
      background: #0a0f15;
    }
    #stream {
      display: block;
      width: 100%;
      height: auto;
      cursor: crosshair;
      user-select: none;
    }
    .hint {
      margin-top: 8px;
      color: var(--muted);
      font-size: 13px;
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }
    .card {
      background: var(--card);
      border: 1px solid #2f435d;
      border-radius: 10px;
      padding: 10px;
    }
    .card h4 {
      margin: 0 0 8px;
      font-size: 14px;
      color: #c6d8ec;
    }
    .row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
    .row + .row { margin-top: 8px; }
    input[type="number"], input[type="text"] {
      width: 90px;
      background: #0f1722;
      color: var(--text);
      border: 1px solid #375172;
      border-radius: 7px;
      padding: 6px 7px;
    }
    input[type="range"] { width: 170px; }
    button {
      background: #223449;
      color: var(--text);
      border: 1px solid #3c5675;
      border-radius: 8px;
      padding: 7px 10px;
      cursor: pointer;
      transition: 120ms ease;
    }
    button:hover { border-color: var(--accent); transform: translateY(-1px); }
    .primary { background: #1a4b43; border-color: #1f7f6d; }
    .warn { background: #5d2525; border-color: #8f4444; }
    .chip {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      background: #112030;
      border: 1px solid #355070;
      font-size: 12px;
      color: #b8d0ea;
    }
    #status { color: #9bd9ff; font-size: 13px; }
    #logs {
      width: 100%;
      height: 220px;
      resize: vertical;
      background: #0c131d;
      color: #9fc4e8;
      border: 1px solid #2f4562;
      border-radius: 8px;
      padding: 8px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
      font-size: 12px;
    }
    .base-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 6px;
    }
    @media (max-width: 1100px) {
      .wrap { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class="wrap">
    <section class="panel">
      <div class="video-box">
        <img id="stream" src="/stream.mjpeg" alt="MMK2 Camera Stream" />
      </div>
      <div class="hint">点击图像选取抓取点（会自动根据Y选择左右臂）。</div>
      <div class="row" style="margin-top:8px;">
        <span class="chip" id="clickInfo">未点击目标</span>
        <span class="chip" id="armInfo">Arm: left_arm</span>
        <span id="status">就绪</span>
      </div>
    </section>

    <section class="panel">
      <div class="grid">
        <div class="card">
          <h4>基础参数</h4>
          <div class="row">
            <label><input type="radio" name="arm" value="left_arm" checked> Left</label>
            <label><input type="radio" name="arm" value="right_arm"> Right</label>
          </div>
          <div class="row">
            <label>Gripper</label>
            <input id="gripper" type="range" min="0" max="55" value="30" />
            <span id="gripperVal">30</span>
          </div>
          <div class="row">
            <label>X</label><input id="anglex" type="number" step="0.1" value="0" />
            <label>Y</label><input id="angley" type="number" step="0.1" value="90" />
            <label>Z</label><input id="anglez" type="number" step="0.1" value="0" />
          </div>
          <div class="row">
            <label>Ready</label><input id="ready" type="number" step="0.01" value="0.10" />
            <label>Rush</label><input id="rush" type="number" step="0.01" value="0.13" />
          </div>
          <div class="row">
            <label>Spine Shift</label><input id="spine" type="number" step="0.01" value="0.00" />
          </div>
        </div>

        <div class="card">
          <h4>点击流程</h4>
          <div class="row">
            <button class="primary" onclick="act('click_grasp')">Click Grasp</button>
            <button onclick="act('click_move')">Move</button>
            <button onclick="act('place')">Place</button>
          </div>
          <div class="row">
            <button onclick="act('move_ready')">Ready</button>
            <button onclick="act('move_rush')">Rush</button>
            <button onclick="act('grasp')">Grasp</button>
          </div>
          <div class="row">
            <button onclick="act('set_spine')">Set Spine</button>
            <button onclick="act('open_door')">Open Door</button>
          </div>
        </div>

        <div class="card">
          <h4>头部与姿态</h4>
          <div class="row">
            <button onclick="act('head_reset')">Head Reset</button>
            <button onclick="act('head_45')">45°</button>
            <button onclick="act('head_25')">25°</button>
            <button onclick="act('head_0')">0°</button>
          </div>
          <div class="row">
            <button onclick="act('pour_low')">Pour Low</button>
            <button onclick="act('pour_high')">Pour High</button>
            <button onclick="act('pour_rotate')">Pour Rotate</button>
          </div>
          <div class="row">
            <button onclick="act('move_arm_up')">Up</button>
            <button onclick="act('move_arm_down')">Down</button>
            <button onclick="act('move_arm_left')">Left</button>
            <button onclick="act('move_arm_right')">Right</button>
            <button onclick="act('move_arm_forward')">Forward</button>
            <button onclick="act('move_arm_backward')">Backward</button>
          </div>
        </div>

        <div class="card">
          <h4>复位与底盘</h4>
          <div class="row">
            <button onclick="act('down_all')">Down All</button>
            <button onclick="act('reset_arms')">Reset Arms</button>
            <button onclick="act('back_left')">Back Left</button>
            <button onclick="act('back_right')">Back Right</button>
            <button onclick="act('reset_spine')">Reset Spine</button>
            <button class="warn" onclick="act('throw')">Throw</button>
          </div>
          <div class="base-grid" style="margin-top:8px;">
            <button onclick="act('base_f_500')">F 0.5s</button>
            <button onclick="act('base_f_1000')">F 1s</button>
            <button onclick="act('base_f_2000')">F 2s</button>
            <button onclick="act('base_b_500')">B 0.5s</button>
            <button onclick="act('base_b_1000')">B 1s</button>
            <button onclick="act('base_b_2000')">B 2s</button>
            <button onclick="act('base_l_200')">L 0.2s</button>
            <button onclick="act('base_l_500')">L 0.5s</button>
            <button onclick="act('base_l_1000')">L 1s</button>
            <button onclick="act('base_r_200')">R 0.2s</button>
            <button onclick="act('base_r_500')">R 0.5s</button>
            <button onclick="act('base_r_1000')">R 1s</button>
          </div>
        </div>
      </div>

      <div class="card" style="margin-top:10px;">
        <h4>日志</h4>
        <textarea id="logs" readonly></textarea>
      </div>
    </section>
  </div>

<script>
const $ = (id) => document.getElementById(id);
const stream = $("stream");
const statusEl = $("status");

$("gripper").addEventListener("input", () => {
  $("gripperVal").textContent = $("gripper").value;
});

function getArmType() {
  const v = document.querySelector('input[name="arm"]:checked');
  return v ? v.value : "left_arm";
}

function controls() {
  return {
    arm_type: getArmType(),
    gripper_value: Number($("gripper").value),
    angle_x: Number($("anglex").value),
    angle_y: Number($("angley").value),
    angle_z: Number($("anglez").value),
    ready_distance: Number($("ready").value),
    rush_distance: Number($("rush").value),
    delta_spine: Number($("spine").value),
  };
}

function setStatus(msg, isErr=false) {
  statusEl.textContent = msg;
  statusEl.style.color = isErr ? "#ff9e9e" : "#9bd9ff";
}

async function act(action) {
  const body = {
    action,
    params: controls(),
  };
  try {
    const r = await fetch("/api/action", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body),
    });
    const data = await r.json();
    if (!r.ok || !data.ok) {
      throw new Error(data.error || "请求失败");
    }
    setStatus(`已提交: ${action}`);
  } catch (e) {
    setStatus(`动作失败: ${e.message}`, true);
  }
}

stream.addEventListener("click", async (e) => {
  const rect = stream.getBoundingClientRect();
  const nx = (e.clientX - rect.left) / rect.width;
  const ny = (e.clientY - rect.top) / rect.height;

  try {
    const r = await fetch("/api/click", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({nx, ny}),
    });
    const data = await r.json();
    if (!r.ok || !data.ok) {
      throw new Error(data.error || "点击失败");
    }
    setStatus("点击目标已更新");
  } catch (e) {
    setStatus(`点击失败: ${e.message}`, true);
  }
});

async function pollState() {
  try {
    const r = await fetch("/api/state");
    const data = await r.json();
    if (!r.ok || !data.ok) return;

    if (data.arm_type === "left_arm") {
      document.querySelector('input[name="arm"][value="left_arm"]').checked = true;
    } else {
      document.querySelector('input[name="arm"][value="right_arm"]').checked = true;
    }
    $("armInfo").textContent = `Arm: ${data.arm_type}`;

    if (data.click_target_base_position) {
      const p = data.click_target_base_position;
      $("clickInfo").textContent = `Click Base: X=${p.X.toFixed(3)} Y=${p.Y.toFixed(3)} Z=${p.Z.toFixed(3)}`;
    } else {
      $("clickInfo").textContent = "未点击目标";
    }
  } catch (e) {
    // ignore transient errors
  }
}

async function pollLogs() {
  try {
    const r = await fetch("/api/logs");
    const data = await r.json();
    if (!r.ok || !data.ok) return;
    $("logs").value = data.logs.join("\n");
    $("logs").scrollTop = $("logs").scrollHeight;
  } catch (e) {
    // ignore transient errors
  }
}

setInterval(pollState, 800);
setInterval(pollLogs, 900);
pollState();
pollLogs();
</script>
</body>
</html>
"""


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

        self.app = Flask(__name__)
        self._setup_routes()

        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()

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

        @app.route("/")
        def index():
            return render_template_string(HTML_PAGE)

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

    def run(self):
        self.log(f"Starting web server at http://{self.host}:{self.port}")
        self.app.run(host=self.host, port=self.port, debug=False, threaded=True)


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
