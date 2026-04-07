const dishTitle = document.getElementById("dishTitle");
const ingredientLine = document.getElementById("ingredientLine");
const cameraMode = document.getElementById("cameraMode");
const cookStateTag = document.getElementById("cookStateTag");
const logBox = document.getElementById("logBox");
const stopBtn = document.getElementById("stopBtn");

let lastLogText = "";

function statusText(statusObj) {
  const status = statusObj?.status || "idle";
  if (status === "running") return "运行中";
  if (status === "finished") return "已完成";
  if (status === "failed") return "失败/已停止";
  return "未开始";
}

function syncSessionView(payload) {
  const session = payload.session || {};
  const cook = payload.cook || {};
  const camera = payload.camera || {};

  dishTitle.textContent = session.dish_name || "等待选择菜品";
  const ingredients = session.ingredients_display || [];
  ingredientLine.textContent = `原材料: ${ingredients.length ? ingredients.join("、") : "-"}`;

  const cameraLabel = camera.mode === "robot" ? "机器人相机在线" : "演示画面(MOCK)";
  cameraMode.textContent = `相机状态: ${cameraLabel}`;
  if (camera.error_message && camera.mode !== "robot") {
    cameraMode.title = camera.error_message;
  } else {
    cameraMode.title = "";
  }

  let state = `任务状态: ${statusText(cook)}`;
  if (cook.running) {
    state += " (执行中)";
  } else if (cook.return_code !== null && cook.return_code !== undefined) {
    state += ` (返回码 ${cook.return_code})`;
  }
  cookStateTag.textContent = state;
}

async function refreshSession() {
  try {
    const resp = await fetch("/api/session");
    const payload = await resp.json();
    if (!resp.ok) {
      return;
    }
    syncSessionView(payload);
  } catch (_err) {
  }
}

async function refreshLogs() {
  try {
    const resp = await fetch("/api/logs?limit=120");
    const payload = await resp.json();
    if (!resp.ok) {
      return;
    }

    const logs = payload.logs || [];
    const text = logs.length ? logs.join("\n") : "[等待日志输出]";
    if (text !== lastLogText) {
      lastLogText = text;
      logBox.textContent = text;
      logBox.scrollTop = logBox.scrollHeight;
    }
  } catch (_err) {
  }
}

stopBtn.addEventListener("click", async () => {
  stopBtn.disabled = true;
  try {
    const resp = await fetch("/api/stop", { method: "POST" });
    const payload = await resp.json();
    if (!resp.ok) {
      alert(payload.message || "停止任务失败");
    }
  } catch (_err) {
    alert("停止任务失败");
  } finally {
    stopBtn.disabled = false;
    refreshSession();
    refreshLogs();
  }
});

refreshSession();
refreshLogs();
setInterval(refreshSession, 1200);
setInterval(refreshLogs, 1300);
