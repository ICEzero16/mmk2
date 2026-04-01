# Web GUI 页面目录

- 模板目录：`src/web_gui_pages/templates/`
- 静态资源目录：`src/web_gui_pages/static/`
- 主页面：`index.html`（对应路由 `/`）
- 感知页面：`perception.html`（对应路由 `/pages/perception`）
- 扩展示例：`labs.html`（对应路由 `/pages/labs`）
- 点云前端脚本：`static/perception.js`（读取 `/api/pcd`）

后续新增页面时，直接在 `templates` 下新增 `xxx.html`，然后访问 `/pages/xxx`。
