# Point Cloud Module (`src/pc`)

这个模块现在分成两层：

- 算法和通用运行参数：`PointCloudConfig`
- 平台相关 TF 接入：`providers/`（http / ros1 / ros2）

这样迁移到新机器人系统时，点云算法不动，只替换 provider。

## 目录结构

- `pc_config.py`
  - 统一配置 `PointCloudConfig`
  - 包含：开关、fps、frame、深度过滤、下采样参数
- `pc_worker.py`
  - 后台点云构建和发布
- `providers/wrapper.py`
  - provider wrapper（根据 `MMK2_PC_PROVIDER` 选择具体 provider）
- `providers/http_provider/provider.py`
  - HTTP provider
- `providers/ros_provider/ros1_provider.py`
  - ROS1 TF provider
- `providers/ros_provider/ros2_provider.py`
  - ROS2 TF provider

## 使用这个模块必须填写哪些

### 1) `frame_provider`

`PointCloudWorker` 必须拿到 RGBD 帧，接口如下：

- 签名：`() -> Optional[Tuple[int, np.ndarray, np.ndarray]]`
- 返回：`(frame_id, rgb_bgr, depth_mm)`

### 2) 相机内参 `camera_intrinsic`

- 3x3 矩阵 `K`
- 用于深度投影成点云

### 3) `PointCloudConfig`

以下字段是必需语义（可以用默认值）：

- 运行控制：`enabled`, `fps`
- 坐标系：`source_frame`, `target_frame`, `enforce_base_origin`
- 投影/过滤：`stride`, `depth_scale`, `z_min`, `z_max`
- 采样：`sample_mode`, `voxel_size`, `feature_ratio`, `max_points`, `export_raw`, `raw_max_points`

### 4) Provider 选择

通过环境变量选择：

- `MMK2_PC_PROVIDER=http`（默认）
- `MMK2_PC_PROVIDER=ros1`
- `MMK2_PC_PROVIDER=ros2`

当 `source_frame == target_frame` 时，wrapper 会自动退化为 `IdentityTransformProvider`（不依赖外部 TF）。

## Provider 配置（归 provider 管）

### HTTP provider

- `MMK2_PC_HTTP_TF_URL`
- `MMK2_PC_HTTP_TIMEOUT`
- `MMK2_PC_HTTP_CACHE_TTL`

兼容旧变量：`MMK2_PC_TF_URL`, `MMK2_TF_URL`, `MMK2_PC_TF_TIMEOUT`, `MMK2_PC_TF_CACHE_TTL`。

### ROS1 provider

- `MMK2_PC_ROS1_TIMEOUT`
- `MMK2_PC_ROS1_CACHE_TTL`
- `MMK2_PC_ROS1_BUFFER_CACHE`
- `MMK2_PC_ROS1_NODE_NAME`

### ROS2 provider

- `MMK2_PC_ROS2_TIMEOUT`
- `MMK2_PC_ROS2_CACHE_TTL`
- `MMK2_PC_ROS2_BUFFER_CACHE`
- `MMK2_PC_ROS2_NODE_NAME`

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

如果你要完全自定义平台接入，也可以直接传 `transform_provider`，绕过 wrapper。
