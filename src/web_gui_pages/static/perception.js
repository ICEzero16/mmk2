(function () {
  var BASE_WIDTH = 1920;
  var BASE_HEIGHT = 1080;

  var container = document.getElementById("pcdView");
  var viewBoxEl = container ? container.parentElement : null;
  var panelEl = viewBoxEl ? viewBoxEl.closest(".panel") : null;
  var wrapEl = document.querySelector(".wrap");

  var titleEl = panelEl ? panelEl.querySelector("h4") : null;
  var statusRowEl = panelEl ? panelEl.querySelector(".status-row") : null;
  var controlBoxEl = panelEl ? panelEl.querySelector(".control-box") : null;
  var hintEl = panelEl ? panelEl.querySelector(".hint") : null;

  var frameEl = document.getElementById("pcFrame");
  var countEl = document.getElementById("pcCount");
  var coordEl = document.getElementById("pcCoord");
  var originEl = document.getElementById("pcOrigin");
  var statusEl = document.getElementById("pcStatus");

  var toggleCloudBtn = document.getElementById("toggleCloudBtn");
  var yawSlider = document.getElementById("yawSlider");
  var fbSlider = document.getElementById("fbSlider");
  var lrSlider = document.getElementById("lrSlider");
  var udSlider = document.getElementById("udSlider");
  var zoomSlider = document.getElementById("zoomSlider");
  var yawVal = document.getElementById("yawVal");
  var fbVal = document.getElementById("fbVal");
  var lrVal = document.getElementById("lrVal");
  var udVal = document.getElementById("udVal");
  var zoomVal = document.getElementById("zoomVal");

  var rgbOverlayEl = document.getElementById("rgbOverlay");
  var rgbOverlayToggleBtn = document.getElementById("rgbOverlayToggle");
  var rgbOverlayHeadEl = rgbOverlayEl ? rgbOverlayEl.querySelector(".rgb-overlay-head") : null;
  var rgbResizeHandles = rgbOverlayEl ? rgbOverlayEl.querySelectorAll(".rgb-resize-handle") : [];

  var RGB_MIN_WIDTH = 220;
  var RGB_MIN_HEIGHT = 140;
  var rgbExpandedHeight = 260;

  function setStatus(msg, isErr) {
    statusEl.textContent = msg;
    statusEl.style.color = isErr ? "#ff9e9e" : "#9bd9ff";
  }

  if (!window.THREE || !container) {
    if (container) {
      container.textContent = "three.js 未加载，无法渲染点云";
      container.style.color = "#ff9e9e";
      container.style.display = "grid";
      container.style.placeItems = "center";
    }
    setStatus("three.js 加载失败", true);
    return;
  }

  THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

  var scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0a0f15);

  var camera = new THREE.PerspectiveCamera(60, 1.0, 0.01, 100.0);
  camera.position.set(1.5, -1.6, 1.1);
  camera.lookAt(0.0, 0.0, 0.0);

  var renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(1);
  renderer.domElement.style.width = "100%";
  renderer.domElement.style.height = "100%";
  renderer.domElement.style.display = "block";
  container.appendChild(renderer.domElement);

  function toPx(v) {
    var n = parseFloat(v || "0");
    return isFinite(n) ? n : 0;
  }

  function fitViewSize() {
    if (!viewBoxEl || !panelEl || !wrapEl) {
      return { width: BASE_WIDTH, height: BASE_HEIGHT };
    }

    var panelStyle = window.getComputedStyle(panelEl);
    var padX = toPx(panelStyle.paddingLeft) + toPx(panelStyle.paddingRight);
    var padY = toPx(panelStyle.paddingTop) + toPx(panelStyle.paddingBottom);
    var borderX = toPx(panelStyle.borderLeftWidth) + toPx(panelStyle.borderRightWidth);
    var rowGap = toPx(panelStyle.rowGap || panelStyle.gap);

    var fixedRows = [titleEl, statusRowEl, controlBoxEl, hintEl];
    var fixedRowsH = 0;
    var fixedCount = 0;
    for (var i = 0; i < fixedRows.length; i++) {
      if (fixedRows[i]) {
        fixedRowsH += fixedRows[i].offsetHeight;
        fixedCount += 1;
      }
    }

    var fixedGapsH = rowGap * Math.max(0, fixedCount - 1);
    var reserveY = padY + fixedRowsH + fixedGapsH + 6;
    var reserveX = padX + borderX + 6;

    var maxW = Math.max(320, wrapEl.clientWidth - reserveX);
    var maxH = Math.max(180, wrapEl.clientHeight - reserveY);
    var scale = Math.min(maxW / BASE_WIDTH, maxH / BASE_HEIGHT, 1.0);

    var width = Math.max(320, Math.floor(BASE_WIDTH * scale));
    var height = Math.max(180, Math.floor(BASE_HEIGHT * scale));

    viewBoxEl.style.width = String(width) + "px";
    viewBoxEl.style.height = String(height) + "px";
    return { width: width, height: height };
  }

  function onResize() {
    var size = fitViewSize();
    camera.aspect = size.width / size.height;
    camera.updateProjectionMatrix();
    renderer.setSize(size.width, size.height, false);
    clampRgbOverlay();
  }

  window.addEventListener("resize", onResize);
  onResize();

  var grid = new THREE.GridHelper(2.5, 25, 0x547fa8, 0x2d3f56);
  grid.rotation.x = Math.PI / 2.0;
  grid.position.set(0, 0, 0);
  scene.add(grid);

  var baseAxes = new THREE.AxesHelper(0.7);
  baseAxes.position.set(0, 0, 0);
  scene.add(baseAxes);

  var originMarker = new THREE.Mesh(
    new THREE.SphereGeometry(0.03, 16, 16),
    new THREE.MeshBasicMaterial({ color: 0xff4444 })
  );
  originMarker.position.set(0, 0, 0);
  scene.add(originMarker);

  var light = new THREE.DirectionalLight(0xffffff, 0.8);
  light.position.set(0.5, -0.6, 1.2);
  scene.add(light);
  scene.add(new THREE.AmbientLight(0xffffff, 0.25));

  var geometry = new THREE.BufferGeometry();
  var material = new THREE.PointsMaterial({
    size: 0.015,
    vertexColors: true,
    sizeAttenuation: true,
  });
  var cloud = new THREE.Points(geometry, material);
  scene.add(cloud);

  var controls = null;
  var baseOrigin = new THREE.Vector3(0, 0, 0);
  var viewCtrl = {
    baseCenter: new THREE.Vector3(0, 0, 0),
    baseDistance: 2.0,
    baseElevation: 0.4,
    baseAzimuth: -0.8,
    yawDeg: 0.0,
    moveForward: 0.0,
    moveLeft: 0.0,
    moveUp: 0.0,
    zoomScale: 1.0,
  };

  var cloudVisible = true;
  var latestFitDistance = 2.0;

  function captureBaseView() {
    var center = controls ? controls.target.clone() : baseOrigin.clone();
    var vec = new THREE.Vector3().subVectors(camera.position, center);
    var dist = vec.length();
    var az = Math.atan2(vec.y, vec.x);
    var elev = Math.atan2(vec.z, Math.sqrt(vec.x * vec.x + vec.y * vec.y));
    viewCtrl.baseCenter.copy(center);
    viewCtrl.baseDistance = Math.max(0.2, dist * Math.max(0.1, viewCtrl.zoomScale));
    viewCtrl.baseAzimuth = az;
    viewCtrl.baseElevation = elev;
  }

  function estimateFitDistanceFromOrigin(pts) {
    if (!pts || pts.length < 3) return 2.0;
    var maxR2 = 0.0;
    for (var i = 0; i < pts.length; i += 3) {
      var x = pts[i];
      var y = pts[i + 1];
      var z = pts[i + 2];
      var r2 = x * x + y * y + z * z;
      if (r2 > maxR2) maxR2 = r2;
    }
    var radius = Math.sqrt(maxR2);
    if (!isFinite(radius) || radius < 1e-6) return 2.0;

    var vHalf = THREE.MathUtils.degToRad(camera.fov * 0.5);
    var hHalf = Math.atan(Math.tan(vHalf) * camera.aspect);
    var minHalf = Math.min(vHalf, hHalf);
    var sinHalf = Math.max(Math.sin(minHalf), 1e-3);
    var d = (radius / sinHalf) * 1.08;
    return Math.max(1.0, Math.min(20.0, d));
  }

  function updateCameraClipFromDistance(dist) {
    camera.near = Math.max(0.01, dist / 200.0);
    camera.far = Math.max(30.0, dist * 10.0);
    camera.updateProjectionMatrix();
  }

  function updateSliderText() {
    if (yawVal) yawVal.textContent = String(Math.round(viewCtrl.yawDeg)) + "°";
    if (fbVal) fbVal.textContent = viewCtrl.moveForward.toFixed(2) + "m";
    if (lrVal) lrVal.textContent = viewCtrl.moveLeft.toFixed(2) + "m";
    if (udVal) udVal.textContent = viewCtrl.moveUp.toFixed(2) + "m";
    if (zoomVal) zoomVal.textContent = viewCtrl.zoomScale.toFixed(2) + "x";
  }

  function applyViewBySliders() {
    var target = viewCtrl.baseCenter.clone();
    var az = viewCtrl.baseAzimuth + THREE.MathUtils.degToRad(viewCtrl.yawDeg);
    var camDist = viewCtrl.baseDistance / Math.max(0.1, viewCtrl.zoomScale);
    var rxy = camDist * Math.cos(viewCtrl.baseElevation);
    var z = camDist * Math.sin(viewCtrl.baseElevation);

    var forward = new THREE.Vector3(Math.cos(az), Math.sin(az), 0.0);
    var left = new THREE.Vector3(-Math.sin(az), Math.cos(az), 0.0);
    var up = new THREE.Vector3(0.0, 0.0, 1.0);

    var pan = new THREE.Vector3()
      .addScaledVector(forward, viewCtrl.moveForward)
      .addScaledVector(left, viewCtrl.moveLeft)
      .addScaledVector(up, viewCtrl.moveUp);

    var shiftedTarget = target.clone().add(pan);
    var camPos = new THREE.Vector3(
      shiftedTarget.x + rxy * Math.cos(az),
      shiftedTarget.y + rxy * Math.sin(az),
      shiftedTarget.z + z
    );

    camera.position.copy(camPos);
    if (controls) {
      controls.target.copy(shiftedTarget);
      controls.update();
    } else {
      camera.lookAt(shiftedTarget);
    }
    updateSliderText();
  }

  function resetSlidersToZero() {
    viewCtrl.yawDeg = 0.0;
    viewCtrl.moveForward = 0.0;
    viewCtrl.moveLeft = 0.0;
    viewCtrl.moveUp = 0.0;

    if (yawSlider) yawSlider.value = "0";
    if (fbSlider) fbSlider.value = "0";
    if (lrSlider) lrSlider.value = "0";
    if (udSlider) udSlider.value = "0";

    updateSliderText();
  }

  function resetViewToBaseOrigin() {
    viewCtrl.baseDistance = latestFitDistance * Math.max(0.1, viewCtrl.zoomScale);
    resetSlidersToZero();
    applyViewBySliders();
  }

  function clampRgbOverlay() {
    if (!rgbOverlayEl || !wrapEl) return;
    var maxW = Math.max(RGB_MIN_WIDTH, wrapEl.clientWidth - 4);
    var maxH = Math.max(RGB_MIN_HEIGHT, wrapEl.clientHeight - 4);

    var width = Math.min(Math.max(RGB_MIN_WIDTH, rgbOverlayEl.offsetWidth), maxW);
    rgbOverlayEl.style.width = String(width) + "px";
    if (!rgbOverlayEl.classList.contains("collapsed")) {
      var height = Math.min(Math.max(RGB_MIN_HEIGHT, rgbOverlayEl.offsetHeight), maxH);
      rgbExpandedHeight = height;
      rgbOverlayEl.style.height = String(height) + "px";
    }

    var maxX = Math.max(0, wrapEl.clientWidth - rgbOverlayEl.offsetWidth - 4);
    var maxY = Math.max(0, wrapEl.clientHeight - rgbOverlayEl.offsetHeight - 4);
    var left = parseFloat(rgbOverlayEl.style.left || "0");
    var top = parseFloat(rgbOverlayEl.style.top || "0");
    if (!isFinite(left)) left = 0;
    if (!isFinite(top)) top = 0;
    left = Math.min(Math.max(0, left), maxX);
    top = Math.min(Math.max(0, top), maxY);
    rgbOverlayEl.style.left = String(left) + "px";
    rgbOverlayEl.style.top = String(top) + "px";
  }

  function initRgbOverlayPosition() {
    if (!rgbOverlayEl || !wrapEl) return;
    if (!rgbOverlayEl.style.width) {
      rgbOverlayEl.style.width = String(Math.max(RGB_MIN_WIDTH, rgbOverlayEl.offsetWidth || 360)) + "px";
    }
    if (!rgbOverlayEl.classList.contains("collapsed") && !rgbOverlayEl.style.height) {
      rgbExpandedHeight = Math.max(RGB_MIN_HEIGHT, rgbOverlayEl.offsetHeight || 260);
      rgbOverlayEl.style.height = String(rgbExpandedHeight) + "px";
    }
    var margin = 10;
    var left = Math.max(margin, wrapEl.clientWidth - rgbOverlayEl.offsetWidth - margin);
    rgbOverlayEl.style.left = String(left) + "px";
    rgbOverlayEl.style.top = String(margin) + "px";
    rgbOverlayEl.style.right = "auto";
  }

  if (typeof THREE.OrbitControls !== "undefined") {
    controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 0, 0);
    controls.enableDamping = true;
    controls.dampingFactor = 0.1;
    controls.enablePan = true;
    controls.enableZoom = true;
    controls.enableRotate = true;
    controls.mouseButtons = {
      LEFT: THREE.MOUSE.ROTATE,
      MIDDLE: THREE.MOUSE.DOLLY,
      RIGHT: THREE.MOUSE.PAN,
    };
    controls.addEventListener("end", function () {
      captureBaseView();
      resetSlidersToZero();
    });
    controls.update();
  }

  captureBaseView();
  resetSlidersToZero();
  applyViewBySliders();

  function decodeBase64ToBytes(base64Text) {
    var bin = atob(base64Text);
    var out = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  function setPointCloud(pointsF32b64, colorsU8b64) {
    var pointsBytes = decodeBase64ToBytes(pointsF32b64);
    var colorsBytes = decodeBase64ToBytes(colorsU8b64);

    var pts = new Float32Array(
      pointsBytes.buffer,
      pointsBytes.byteOffset,
      Math.floor(pointsBytes.byteLength / 4)
    );
    var cols = new Uint8Array(
      colorsBytes.buffer,
      colorsBytes.byteOffset,
      colorsBytes.byteLength
    );

    geometry.setAttribute("position", new THREE.BufferAttribute(pts, 3));
    geometry.setAttribute("color", new THREE.Uint8BufferAttribute(cols, 3, true));
    geometry.computeBoundingSphere();

    var fitDist = estimateFitDistanceFromOrigin(pts);
    latestFitDistance = fitDist;
    updateCameraClipFromDistance(fitDist);
  }

  function pollPointCloud() {
    fetch("/api/pcd", { cache: "no-store" })
      .then(function (r) {
        return r.json().then(function (data) {
          return { okHttp: r.ok, data: data };
        });
      })
      .then(function (res) {
        if (!res.okHttp || !res.data.ok) {
          setStatus("点云接口未就绪: " + (res.data.error || "unknown"), true);
          return;
        }
        var d = res.data;
        setPointCloud(d.points_f32_b64, d.colors_u8_b64);
        frameEl.textContent = "frame: " + d.frame_id;
        countEl.textContent = "points: " + d.num_points;
        coordEl.textContent =
          "target: " + d.target_frame +
          " | source: " + (d.source_frame || "-");
        if (originEl) {
          originEl.textContent =
            "origin: " +
            (d.origin_frame || d.target_frame || "base_link") +
            "(0,0,0)";
        }
        setStatus("点云更新正常");
      })
      .catch(function (e) {
        setStatus("点云请求失败: " + String(e), true);
      });
  }

  function animate() {
    requestAnimationFrame(animate);
    if (controls) controls.update();
    renderer.render(scene, camera);
  }
  animate();

  renderer.domElement.addEventListener("dblclick", function () {
    resetViewToBaseOrigin();
    setStatus("已重置到当前基准视角");
  });

  if (toggleCloudBtn) {
    toggleCloudBtn.addEventListener("click", function () {
      cloudVisible = !cloudVisible;
      cloud.visible = cloudVisible;
      toggleCloudBtn.textContent = cloudVisible ? "隐藏点云" : "显示点云";
      setStatus(cloudVisible ? "点云显示中" : "点云已隐藏");
    });
  }

  if (yawSlider) {
    yawSlider.addEventListener("input", function () {
      viewCtrl.yawDeg = parseFloat(yawSlider.value || "0");
      applyViewBySliders();
    });
  }
  if (fbSlider) {
    fbSlider.addEventListener("input", function () {
      viewCtrl.moveForward = parseFloat(fbSlider.value || "0");
      applyViewBySliders();
    });
  }
  if (lrSlider) {
    lrSlider.addEventListener("input", function () {
      viewCtrl.moveLeft = parseFloat(lrSlider.value || "0");
      applyViewBySliders();
    });
  }
  if (udSlider) {
    udSlider.addEventListener("input", function () {
      viewCtrl.moveUp = parseFloat(udSlider.value || "0");
      applyViewBySliders();
    });
  }

  if (rgbOverlayEl && rgbOverlayToggleBtn) {
    rgbOverlayToggleBtn.addEventListener("click", function () {
      var willCollapse = !rgbOverlayEl.classList.contains("collapsed");
      if (willCollapse) {
        rgbExpandedHeight = Math.max(RGB_MIN_HEIGHT, rgbOverlayEl.offsetHeight || rgbExpandedHeight);
      }
      var collapsed = rgbOverlayEl.classList.toggle("collapsed");
      rgbOverlayToggleBtn.textContent = collapsed ? "展开" : "收起";
      if (collapsed) {
        rgbOverlayEl.style.height = "auto";
      } else {
        rgbOverlayEl.style.height = String(Math.max(RGB_MIN_HEIGHT, rgbExpandedHeight)) + "px";
      }
      setTimeout(clampRgbOverlay, 0);
    });
  }

  if (zoomSlider) {
    zoomSlider.addEventListener("input", function () {
      viewCtrl.zoomScale = parseFloat(zoomSlider.value || "1");
      if (!isFinite(viewCtrl.zoomScale) || viewCtrl.zoomScale <= 0) {
        viewCtrl.zoomScale = 1.0;
      }
      applyViewBySliders();
    });
  }

  if (rgbOverlayEl && rgbOverlayHeadEl && wrapEl) {
    var dragState = {
      active: false,
      startX: 0,
      startY: 0,
      startLeft: 0,
      startTop: 0,
    };

    function onDragMove(ev) {
      if (!dragState.active) return;
      var dx = ev.clientX - dragState.startX;
      var dy = ev.clientY - dragState.startY;
      rgbOverlayEl.style.left = String(dragState.startLeft + dx) + "px";
      rgbOverlayEl.style.top = String(dragState.startTop + dy) + "px";
      clampRgbOverlay();
    }

    function onDragUp() {
      dragState.active = false;
      window.removeEventListener("mousemove", onDragMove);
      window.removeEventListener("mouseup", onDragUp);
    }

    rgbOverlayHeadEl.addEventListener("mousedown", function (ev) {
      if (ev.button !== 0) return;
      if (ev.target && ev.target.closest(".rgb-overlay-toggle")) return;
      ev.preventDefault();
      var left = parseFloat(rgbOverlayEl.style.left || "0");
      var top = parseFloat(rgbOverlayEl.style.top || "0");
      if (!isFinite(left) || !isFinite(top)) {
        initRgbOverlayPosition();
        left = parseFloat(rgbOverlayEl.style.left || "0");
        top = parseFloat(rgbOverlayEl.style.top || "0");
      }
      dragState.active = true;
      dragState.startX = ev.clientX;
      dragState.startY = ev.clientY;
      dragState.startLeft = left;
      dragState.startTop = top;
      window.addEventListener("mousemove", onDragMove);
      window.addEventListener("mouseup", onDragUp);
    });
  }

  if (rgbOverlayEl && rgbResizeHandles && rgbResizeHandles.length > 0 && wrapEl) {
    var resizeState = {
      active: false,
      dir: "",
      startX: 0,
      startY: 0,
      startLeft: 0,
      startTop: 0,
      startWidth: 0,
      startHeight: 0,
    };

    function clampVal(v, lo, hi) {
      return Math.min(Math.max(v, lo), hi);
    }

    function onResizeMove(ev) {
      if (!resizeState.active) return;

      var dx = ev.clientX - resizeState.startX;
      var dy = ev.clientY - resizeState.startY;
      var dir = resizeState.dir;
      var wrapW = Math.max(100, wrapEl.clientWidth - 4);
      var wrapH = Math.max(100, wrapEl.clientHeight - 4);

      var left = resizeState.startLeft;
      var top = resizeState.startTop;
      var width = resizeState.startWidth;
      var height = resizeState.startHeight;

      var rightAnchor = resizeState.startLeft + resizeState.startWidth;
      var bottomAnchor = resizeState.startTop + resizeState.startHeight;

      if (dir.indexOf("w") >= 0) {
        left = clampVal(resizeState.startLeft + dx, 0, rightAnchor - RGB_MIN_WIDTH);
        width = rightAnchor - left;
      } else if (dir.indexOf("e") >= 0) {
        width = clampVal(resizeState.startWidth + dx, RGB_MIN_WIDTH, wrapW - resizeState.startLeft);
      }

      if (!rgbOverlayEl.classList.contains("collapsed")) {
        if (dir.indexOf("n") >= 0) {
          top = clampVal(resizeState.startTop + dy, 0, bottomAnchor - RGB_MIN_HEIGHT);
          height = bottomAnchor - top;
        } else if (dir.indexOf("s") >= 0) {
          height = clampVal(resizeState.startHeight + dy, RGB_MIN_HEIGHT, wrapH - resizeState.startTop);
        }
      }

      rgbOverlayEl.style.left = String(left) + "px";
      rgbOverlayEl.style.top = String(top) + "px";
      rgbOverlayEl.style.width = String(width) + "px";
      if (!rgbOverlayEl.classList.contains("collapsed")) {
        rgbExpandedHeight = height;
        rgbOverlayEl.style.height = String(height) + "px";
      }
      clampRgbOverlay();
    }

    function onResizeUp() {
      resizeState.active = false;
      window.removeEventListener("mousemove", onResizeMove);
      window.removeEventListener("mouseup", onResizeUp);
    }

    for (var i = 0; i < rgbResizeHandles.length; i++) {
      (function (h) {
        h.addEventListener("mousedown", function (ev) {
          if (ev.button !== 0) return;
          ev.preventDefault();
          ev.stopPropagation();
          var dir = String(h.getAttribute("data-dir") || "");
          if (!dir) return;
          if (rgbOverlayEl.classList.contains("collapsed") && (dir.indexOf("n") >= 0 || dir.indexOf("s") >= 0)) {
            return;
          }

          resizeState.active = true;
          resizeState.dir = dir;
          resizeState.startX = ev.clientX;
          resizeState.startY = ev.clientY;
          resizeState.startLeft = parseFloat(rgbOverlayEl.style.left || "0") || 0;
          resizeState.startTop = parseFloat(rgbOverlayEl.style.top || "0") || 0;
          resizeState.startWidth = rgbOverlayEl.offsetWidth;
          resizeState.startHeight = rgbOverlayEl.offsetHeight;
          window.addEventListener("mousemove", onResizeMove);
          window.addEventListener("mouseup", onResizeUp);
        });
      })(rgbResizeHandles[i]);
    }
  }

  if (zoomSlider) {
    viewCtrl.zoomScale = parseFloat(zoomSlider.value || "1");
    if (!isFinite(viewCtrl.zoomScale) || viewCtrl.zoomScale <= 0) {
      viewCtrl.zoomScale = 1.0;
    }
  }
  initRgbOverlayPosition();
  clampRgbOverlay();
  updateSliderText();
  setInterval(pollPointCloud, 300);
  setStatus("操作: 鼠标左键旋转，右键平移，滚轮缩放；滑条可叠加旋转与前后左右上下平移，缩放条可缩放点云视图");
  pollPointCloud();
})();
