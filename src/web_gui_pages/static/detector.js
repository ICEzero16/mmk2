(function () {
  var detectorSelect = document.getElementById("detectorSelect");
  var intervalSelect = document.getElementById("intervalSelect");
  var toggleBtn = document.getElementById("toggleBtn");
  var refreshBtn = document.getElementById("refreshBtn");
  var statusEl = document.getElementById("status");
  var frameEl = document.getElementById("detectorFrame");
  var detectionsListEl = document.getElementById("detectionsList");

  var defaultConfigView = document.getElementById("defaultConfigView");
  var configEditor = document.getElementById("configEditor");
  var resetConfigBtn = document.getElementById("resetConfigBtn");
  var loadModelBtn = document.getElementById("loadModelBtn");
  var loadedModelSelect = document.getElementById("loadedModelSelect");
  var switchModelBtn = document.getElementById("switchModelBtn");
  var activeModelInfo = document.getElementById("activeModelInfo");

  var running = true;
  var inFlight = false;
  var timer = null;
  var pollIntervalMs = 250;

  var defaultsByDetector = {};
  var loadedModels = [];
  var activeModelKey = null;
  var defaultDetectorName = "yolo";

  function setStatus(msg, isErr) {
    statusEl.textContent = msg;
    statusEl.classList.toggle("error", !!isErr);
  }

  function pretty(obj) {
    return JSON.stringify(obj == null ? {} : obj, null, 2);
  }

  function formatNum(v, digits) {
    if (typeof v !== "number" || !isFinite(v)) return "-";
    return v.toFixed(digits == null ? 3 : digits);
  }

  function formatBBox(bbox) {
    if (!bbox || typeof bbox !== "object") return "-";
    return "(" + String(bbox.x1) + ", " + String(bbox.y1) + ", " + String(bbox.x2) + ", " + String(bbox.y2) + ")";
  }

  function renderDetections(detections) {
    if (!Array.isArray(detections) || detections.length === 0) {
      detectionsListEl.innerHTML = '<div class="empty">当前帧无检测目标</div>';
      return;
    }

    var html = detections
      .map(function (det, idx) {
        var conf = formatNum(det.confidence, 3);
        var cls = det.class == null ? "unknown" : String(det.class);
        var idText = det.id == null ? "-" : String(det.id);
        return (
          '<div class="det-item">' +
          "[" +
          idx +
          "] class=" +
          cls +
          "  conf=" +
          conf +
          "  id=" +
          idText +
          "<br>" +
          "bbox=" +
          formatBBox(det.bbox) +
          "</div>"
        );
      })
      .join("");
    detectionsListEl.innerHTML = html;
  }

  function loadedLabel(item) {
    var cfg = item && item.config ? item.config : {};
    var keyShort = item && item.key ? String(item.key).slice(0, 20) + "..." : "-";
    return String(item.name || "detector") + " | " + keyShort + " | " + pretty(cfg).replace(/\s+/g, " ").slice(0, 88);
  }

  function renderLoadedModels() {
    if (!Array.isArray(loadedModels) || loadedModels.length === 0) {
      loadedModelSelect.innerHTML = '<option value="">(无已加载模型)</option>';
      activeModelInfo.textContent = "active: none";
      return;
    }

    loadedModelSelect.innerHTML = loadedModels
      .map(function (item) {
        var selected = item.key === activeModelKey ? " selected" : "";
        return (
          '<option value="' +
          String(item.key) +
          '"' +
          selected +
          ">" +
          loadedLabel(item) +
          "</option>"
        );
      })
      .join("");

    var active = loadedModels.find(function (x) {
      return x.key === activeModelKey;
    });
    activeModelInfo.textContent = active ? "active: " + loadedLabel(active) : "active: none";
  }

  function applyActiveModelToEditor() {
    var active = loadedModels.find(function (x) {
      return x.key === activeModelKey;
    });
    if (!active) return;
    if (active.name && detectorSelect.querySelector('option[value="' + String(active.name) + '"]')) {
      detectorSelect.value = String(active.name);
    }
    renderDefaultsAndEditor(false);
    configEditor.value = pretty(active.config || {});
  }

  function getSelectedDetectorDefaults() {
    var detectorName = detectorSelect.value || defaultDetectorName;
    var cfg = defaultsByDetector[detectorName];
    return cfg == null ? {} : cfg;
  }

  function renderDefaultsAndEditor(useDefaultInEditor) {
    var defaults = getSelectedDetectorDefaults();
    defaultConfigView.textContent = pretty(defaults);
    if (useDefaultInEditor) {
      configEditor.value = pretty(defaults);
    }
  }

  function scheduleNext() {
    if (!running) return;
    if (timer) clearTimeout(timer);
    timer = setTimeout(fetchDetections, pollIntervalMs);
  }

  async function fetchDetections() {
    if (!running || inFlight) {
      scheduleNext();
      return;
    }
    inFlight = true;
    try {
      var params = "?t=" + Date.now();
      if (activeModelKey) {
        params += "&key=" + encodeURIComponent(activeModelKey);
      }
      var resp = await fetch("/api/detector/run" + params, { cache: "no-store" });
      var data = await resp.json();
      if (!resp.ok || !data.ok) {
        throw new Error(data.error || "HTTP " + resp.status);
      }

      if (data.image_jpeg_b64) {
        frameEl.src = "data:image/jpeg;base64," + data.image_jpeg_b64;
      }
      if (data.detector_key) {
        activeModelKey = data.detector_key;
      }
      renderDetections(data.detections || []);
      setStatus(
        "detector=" +
          String(data.detector) +
          " frame=" +
          String(data.frame_id) +
          " count=" +
          String(data.count),
        false
      );
      renderLoadedModels();
      applyActiveModelToEditor();
    } catch (err) {
      setStatus("检测失败: " + (err && err.message ? err.message : String(err)), true);
    } finally {
      inFlight = false;
      scheduleNext();
    }
  }

  async function syncDetectorMeta() {
    var resp = await fetch("/api/detector/list?t=" + Date.now(), { cache: "no-store" });
    var data = await resp.json();
    if (!resp.ok || !data.ok) {
      throw new Error(data.error || "HTTP " + resp.status);
    }

    var detectors = Array.isArray(data.detectors) ? data.detectors : [];
    if (detectors.length === 0) {
      throw new Error("detector 列表为空");
    }
    defaultsByDetector = data.defaults || {};
    loadedModels = Array.isArray(data.loaded) ? data.loaded : [];
    activeModelKey = data.active_key || null;
    defaultDetectorName = data.default && detectors.indexOf(data.default) >= 0 ? data.default : detectors[0];

    var oldValue = detectorSelect.value;
    detectorSelect.innerHTML = detectors
      .map(function (name) {
        return '<option value="' + String(name) + '">' + String(name) + "</option>";
      })
      .join("");
    if (oldValue && detectors.indexOf(oldValue) >= 0) {
      detectorSelect.value = oldValue;
    } else {
      detectorSelect.value = defaultDetectorName;
    }
    renderLoadedModels();
    applyActiveModelToEditor();
  }

  function parseConfigEditor() {
    var text = String(configEditor.value || "").trim();
    if (!text) {
      return {};
    }
    try {
      var obj = JSON.parse(text);
      if (obj == null || typeof obj !== "object" || Array.isArray(obj)) {
        throw new Error("config 必须是 JSON 对象");
      }
      return obj;
    } catch (err) {
      throw new Error("config JSON 解析失败: " + (err && err.message ? err.message : String(err)));
    }
  }

  async function loadModelWithEditorConfig() {
    var detectorName = detectorSelect.value || defaultDetectorName;
    var cfg = parseConfigEditor();

    setStatus("模型加载中，请稍候...", false);
    var resp = await fetch("/api/detector/load?t=" + Date.now(), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: detectorName,
        config: cfg,
      }),
    });
    var data = await resp.json();
    if (!resp.ok || !data.ok) {
      throw new Error(data.error || "HTTP " + resp.status);
    }

    loadedModels = Array.isArray(data.loaded) ? data.loaded : [];
    activeModelKey = data.active_key || data.detector_key || null;
    renderLoadedModels();
    applyActiveModelToEditor();
    setStatus(data.cache_hit ? "已切换到缓存模型" : "模型加载成功", false);
  }

  async function switchToLoadedModel() {
    var key = String(loadedModelSelect.value || "").trim();
    if (!key) {
      throw new Error("请先选择已加载模型");
    }

    var resp = await fetch("/api/detector/switch?t=" + Date.now(), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ key: key }),
    });
    var data = await resp.json();
    if (!resp.ok || !data.ok) {
      throw new Error(data.error || "HTTP " + resp.status);
    }
    loadedModels = Array.isArray(data.loaded) ? data.loaded : [];
    activeModelKey = data.active_key || key;
    renderLoadedModels();
    applyActiveModelToEditor();
    setStatus("已切换到所选模型", false);
  }

  detectorSelect.addEventListener("change", function () {
    renderDefaultsAndEditor(true);
  });

  intervalSelect.addEventListener("change", function () {
    var nextVal = parseInt(intervalSelect.value, 10);
    if (isFinite(nextVal) && nextVal >= 80) {
      pollIntervalMs = nextVal;
    }
    fetchDetections();
  });

  refreshBtn.addEventListener("click", function () {
    fetchDetections();
  });

  resetConfigBtn.addEventListener("click", function () {
    renderDefaultsAndEditor(true);
    setStatus("已恢复为默认 config", false);
  });

  loadModelBtn.addEventListener("click", async function () {
    try {
      await loadModelWithEditorConfig();
      fetchDetections();
    } catch (err) {
      setStatus(err && err.message ? err.message : String(err), true);
    }
  });

  switchModelBtn.addEventListener("click", async function () {
    try {
      await switchToLoadedModel();
      fetchDetections();
    } catch (err) {
      setStatus(err && err.message ? err.message : String(err), true);
    }
  });

  toggleBtn.addEventListener("click", function () {
    running = !running;
    toggleBtn.textContent = running ? "暂停" : "继续";
    if (running) {
      fetchDetections();
    } else if (timer) {
      clearTimeout(timer);
      timer = null;
    }
  });

  (async function init() {
    try {
      await syncDetectorMeta();
      renderDefaultsAndEditor(true);
      setStatus("detector 已就绪，请先加载模型", false);
      await loadModelWithEditorConfig();
      fetchDetections();
    } catch (err) {
      setStatus("初始化失败: " + (err && err.message ? err.message : String(err)), true);
    }
  })();
})();
