# cook_0413 演示页面

独立的做菜机器人演示 Web（不改动 `src/web_gui.py`）。

## 功能

- 首页两道菜选择，鼠标悬停显示原材料。
- 点击菜品后：
  - 后端记录当前菜品与原材料。
  - 后端启动 `src/test_auto_cook_0413.py --ingredients <食材列表>`。
  - 前端跳转到相机直播页。
- 相机直播页显示机器人实时画面（`/api/stream.mjpg`）。
- 提供任务状态、日志、停止任务按钮。

## 启动

在仓库根目录执行：

```bash
python cook_0413/app.py --host 0.0.0.0 --port 8090
```

浏览器打开：

- `http://<你的IP>:8090/`

## 说明

- 若机器人相机初始化失败，页面会自动切换为 mock 演示画面，不影响前端演示流程。
- 当前后端命令格式：
  - `python src/test_auto_cook_0413.py --ingredients potato,garlic,pepper`
- 菜品和原材料配置在 `cook_0413/app.py` 顶部 `DISHES` 中。
