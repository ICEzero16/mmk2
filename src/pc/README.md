# Point Cloud Module (`src/pc`)

`pc` 负责点云构建与下采样；坐标变换（TF）由公共模块 `tf_provider` 提供。

## 架构拆分

- `pc`:
  - 深度转点云、过滤、下采样、payload 打包
- `tf_provider`:
  - 统一 TF 查询入口
  - 支持 `http` / `ros1` / `ros2`

## 接入时必须确认的信息

- RGBD 输入接口:
  - `frame_provider` 需返回 `(frame_id, rgb_bgr, depth_mm)`
- 相机内参:
  - `camera_intrinsic` 是 3x3 矩阵
- 深度单位:
  - `depth_mm` 是否为毫米；若不是，需要调整 `depth_scale`
- 坐标系定义:
  - `source_frame`（深度相机坐标系）
  - `target_frame`（发布目标坐标系）
- TF 获取方式:
  - `MMK2_TF_PROVIDER=http|ros1|ros2`

## 关键配置

### `PointCloudConfig`（`src/pc/pc_config.py`）

- 运行控制:
  - `MMK2_PC_ENABLE`, `MMK2_PC_FPS`
- 坐标系:
  - `MMK2_PC_SOURCE_FRAME`, `MMK2_PC_TARGET_FRAME`, `MMK2_PC_ENFORCE_BASE_ORIGIN`
- 深度与过滤:
  - `MMK2_PC_STRIDE`, `MMK2_PC_DEPTH_SCALE`, `MMK2_PC_Z_MIN`, `MMK2_PC_Z_MAX`
- 采样:
  - `MMK2_PC_SAMPLE_MODE`, `MMK2_PC_VOXEL_SIZE`, `MMK2_PC_FEATURE_RATIO`, `MMK2_PC_MAX_POINTS`
- raw 输出:
  - `MMK2_PC_EXPORT_RAW`, `MMK2_PC_RAW_MAX_POINTS`

### `tf_provider` 配置（跨模块共享）

- Provider 选择:
  - `MMK2_TF_PROVIDER=http|ros1|ros2`
- HTTP provider:
  - `MMK2_TF_HTTP_URL`, `MMK2_TF_HTTP_TIMEOUT`, `MMK2_TF_HTTP_CACHE_TTL`
- ROS1 provider:
  - `MMK2_TF_ROS1_TIMEOUT`, `MMK2_TF_ROS1_CACHE_TTL`, `MMK2_TF_ROS1_BUFFER_CACHE`, `MMK2_TF_ROS1_NODE_NAME`
- ROS2 provider:
  - `MMK2_TF_ROS2_TIMEOUT`, `MMK2_TF_ROS2_CACHE_TTL`, `MMK2_TF_ROS2_BUFFER_CACHE`, `MMK2_TF_ROS2_NODE_NAME`

兼容旧环境变量 `MMK2_PC_*` 的 provider 配置（平滑迁移）。

## 最小示例

```python
from pc import PointCloudConfig, PointCloudWorker

pc_cfg = PointCloudConfig.from_env()
worker = PointCloudWorker(
    frame_provider=my_frame_provider,
    camera_intrinsic=K,
    config=pc_cfg,
)
worker.start()
```

如需完全自定义 TF 查询，可直接传 `transform_provider` 给 `PointCloudWorker`。
