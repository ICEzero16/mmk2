(function () {
  var container = document.getElementById("pcdView");
  var frameEl = document.getElementById("pcFrame");
  var countEl = document.getElementById("pcCount");
  var coordEl = document.getElementById("pcCoord");
  var statusEl = document.getElementById("pcStatus");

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

  // Use Z-up visualization so ground appears on Z=0 plane.
  THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

  var scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0a0f15);

  var camera = new THREE.PerspectiveCamera(60, 1.0, 0.01, 100.0);
  camera.position.set(1.2, -1.4, 1.0);
  camera.lookAt(0.0, 0.0, 0.5);

  var renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  container.appendChild(renderer.domElement);

  function onResize() {
    var w = container.clientWidth || 640;
    var h = container.clientHeight || 360;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
  }
  window.addEventListener("resize", onResize);
  onResize();

  var grid = new THREE.GridHelper(2.0, 20, 0x547fa8, 0x2d3f56);
  grid.rotation.x = Math.PI / 2.0;
  scene.add(grid);
  scene.add(new THREE.AxesHelper(0.35));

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

  function decodeBase64ToBytes(base64Text) {
    var bin = atob(base64Text);
    var out = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) {
      out[i] = bin.charCodeAt(i);
    }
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
        coordEl.textContent = "target: " + d.target_frame;
        setStatus("点云更新正常");
      })
      .catch(function (e) {
        setStatus("点云请求失败: " + String(e), true);
      });
  }

  function animate() {
    requestAnimationFrame(animate);
    renderer.render(scene, camera);
  }
  animate();

  setInterval(pollPointCloud, 300);
  pollPointCloud();
})();
