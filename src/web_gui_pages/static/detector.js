(function () {
  var detectorSelect = document.getElementById("detectorSelect");
  var intervalSelect = document.getElementById("intervalSelect");
  var toggleBtn = document.getElementById("toggleBtn");
  var refreshBtn = document.getElementById("refreshBtn");
  var statusEl = document.getElementById("status");
  var frameEl = document.getElementById("detectorFrame");
  var detectionsListEl = document.getElementById("detectionsList");
  var detectorConfigPanel = document.getElementById("detectorConfigPanel");

  var defaultConfigView = document.getElementById("defaultConfigView");
  var configEditor = document.getElementById("configEditor");
  var modelNameInput = document.getElementById("modelNameInput");
  var resetConfigBtn = document.getElementById("resetConfigBtn");
  var loadModelBtn = document.getElementById("loadModelBtn");
  var loadedModelSelect = document.getElementById("loadedModelSelect");
  var switchModelBtn = document.getElementById("switchModelBtn");
  var removeModelBtn = document.getElementById("removeModelBtn");
  var activeModelInfo = document.getElementById("activeModelInfo");

  var running = false;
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

  function updateConfigPanelVisibility() {
    if (!detectorConfigPanel) return;
    detectorConfigPanel.style.display = running ? "none" : "grid";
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
    return String((item && (item.display_name || item.name)) || "detector");
  }

  function getVisibleLoadedModels() {
    var selectedDetector = String(detectorSelect.value || defaultDetectorName || "").trim();
    if (!selectedDetector) return [];
    return loadedModels.filter(function (item) {
      return String(item && item.name || "") === selectedDetector;
    });
  }

  function renderLoadedModels() {
    var visibleModels = getVisibleLoadedModels();
    if (!Array.isArray(visibleModels) || visibleModels.length === 0) {
      loadedModelSelect.innerHTML = "";
      var emptyOpt = document.createElement("option");
      emptyOpt.value = "";
      emptyOpt.textContent = "(无已加载模型)";
      loadedModelSelect.appendChild(emptyOpt);
      var activeAll = loadedModels.find(function (x) {
        return x.key === activeModelKey;
      });
      if (activeAll) {
        activeModelInfo.textContent = "active(其他类型): " + loadedLabel(activeAll);
      } else {
        activeModelInfo.textContent = "active: none";
      }
      return;
    }

    loadedModelSelect.innerHTML = "";
    visibleModels.forEach(function (item) {
      var opt = document.createElement("option");
      opt.value = String(item.key);
      opt.textContent = loadedLabel(item);
      if (item.key === activeModelKey) {
        opt.selected = true;
      }
      loadedModelSelect.appendChild(opt);
    });

    var active = visibleModels.find(function (x) {
      return x.key === activeModelKey;
    });
    if (active) {
      activeModelInfo.textContent = "active: " + loadedLabel(active);
      return;
    }
    var activeAll = loadedModels.find(function (x) {
      return x.key === activeModelKey;
    });
    if (activeAll) {
      activeModelInfo.textContent = "active(其他类型): " + loadedLabel(activeAll);
    } else {
      activeModelInfo.textContent = "active: none";
    }
  }

  function applyActiveModelToEditor(forceApply) {
    var active = loadedModels.find(function (x) {
      return x.key === activeModelKey;
    });
    if (!active) return;
    var selectedDetector = String(detectorSelect.value || defaultDetectorName || "").trim();
    if (!forceApply && selectedDetector && String(active.name || "") !== selectedDetector) {
      return;
    }
    if (active.name && detectorSelect.querySelector('option[value="' + String(active.name) + '"]')) {
      detectorSelect.value = String(active.name);
    }
    if (modelNameInput) {
      modelNameInput.value = String(active.display_name || active.name || detectorSelect.value || "");
    }
    renderDefaultsAndEditor(false);
    configEditor.value = pretty(active.config || {});
  }

  function getSelectedDetectorDefaults() {
    var detectorName = detectorSelect.value || defaultDetectorName;
    var cfg = defaultsByDetector[detectorName];
    return cfg == null ? {} : cfg;
  }

  function suggestModelName(detectorName) {
    var name = String(detectorName || detectorSelect.value || defaultDetectorName || "detector").trim();
    var count = loadedModels.filter(function (item) {
      return String(item.name || "") === name;
    }).length;
    return name + "_" + String(count + 1);
  }

  function renderDefaultsAndEditor(useDefaultInEditor) {
    var defaults = getSelectedDetectorDefaults();
    defaultConfigView.textContent = pretty(defaults);
    if (useDefaultInEditor) {
      configEditor.value = pretty(defaults);
    }
    if (modelNameInput && !String(modelNameInput.value || "").trim()) {
      modelNameInput.value = suggestModelName(detectorSelect.value || defaultDetectorName);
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
      var msg = err && err.message ? String(err.message) : String(err);
      if (msg.indexOf("detector key not found") >= 0) {
        activeModelKey = null;
        try {
          await syncDetectorMeta();
          setStatus("模型已失效，已刷新列表，请重新选择并切换", true);
        } catch (_e) {
          setStatus("检测失败: " + msg, true);
        }
        return;
      }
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
    if (modelNameInput && !String(modelNameInput.value || "").trim()) {
      modelNameInput.value = suggestModelName(detectorSelect.value || defaultDetectorName);
    }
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
    var modelName = String((modelNameInput && modelNameInput.value) || "").trim();
    if (modelName) {
      var duplicated = loadedModels.some(function (item) {
        return String((item && (item.display_name || "") )).trim().toLowerCase() === modelName.toLowerCase();
      });
      if (duplicated) {
        throw new Error("模型名称重复，请换一个名字");
      }
    }

    setStatus("模型加载中，请稍候...", false);
    var resp = await fetch("/api/detector/load?t=" + Date.now(), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: detectorName,
        config: cfg,
        model_name: modelName,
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
    if (modelNameInput && data.display_name) {
      modelNameInput.value = String(data.display_name);
    }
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
    applyActiveModelToEditor(true);
    setStatus("已切换到所选模型", false);
  }

  async function removeLoadedModel() {
    var key = String(loadedModelSelect.value || "").trim();
    if (!key) {
      throw new Error("请先选择要移除的模型");
    }

    var resp = await fetch("/api/detector/remove?t=" + Date.now(), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ key: key }),
    });
    var data = await resp.json();
    if (!resp.ok || !data.ok) {
      throw new Error(data.error || "HTTP " + resp.status);
    }
    loadedModels = Array.isArray(data.loaded) ? data.loaded : [];
    activeModelKey = data.active_key || null;
    renderLoadedModels();
    applyActiveModelToEditor();
    if (modelNameInput && !String(modelNameInput.value || "").trim()) {
      modelNameInput.value = suggestModelName(detectorSelect.value || defaultDetectorName);
    }
    setStatus("已移除模型: " + String(data.removed_name || data.removed_key || key), false);
  }

  detectorSelect.addEventListener("change", function () {
    if (modelNameInput) {
      modelNameInput.value = suggestModelName(detectorSelect.value || defaultDetectorName);
    }
    renderDefaultsAndEditor(true);
    renderLoadedModels();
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

  if (removeModelBtn) {
    removeModelBtn.addEventListener("click", async function () {
      try {
        await removeLoadedModel();
      } catch (err) {
        setStatus(err && err.message ? err.message : String(err), true);
      }
    });
  }

  toggleBtn.addEventListener("click", function () {
    running = !running;
    toggleBtn.textContent = running ? "暂停" : "继续";
    updateConfigPanelVisibility();
    if (running) {
      fetchDetections();
      setStatus("运行中：配置面板已隐藏，点击“暂停”后可编辑/加载模型", false);
    } else if (timer) {
      clearTimeout(timer);
      timer = null;
      setStatus("已暂停：可编辑配置、加载/切换/移除模型", false);
    }
  });

  (async function init() {
    try {
      await syncDetectorMeta();
      if (toggleBtn) {
        toggleBtn.textContent = "继续";
      }
      if (modelNameInput && !String(modelNameInput.value || "").trim()) {
        modelNameInput.value = suggestModelName(detectorSelect.value || defaultDetectorName);
      }
      renderDefaultsAndEditor(true);
      setStatus("已暂停：请先编辑 JSON 并点击“加载模型”", false);
      updateConfigPanelVisibility();
    } catch (err) {
      setStatus("初始化失败: " + (err && err.message ? err.message : String(err)), true);
    }
  })();
})();
