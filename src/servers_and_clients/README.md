# servers_and_clients

`inference_server.py` 给 `bigrobot` 环境运行（含 CUDA torch），负责检测和分类推理。  
`inference_client.py` 给 `mmk2` 环境运行（机器人控制流程）并通过 HTTP 调用 server。

## 1) 在 bigrobot 启动 server

```bash
python src/servers_and_clients/inference_server.py \
  --host 127.0.0.1 \
  --port 8899 \
  --detector-model-path models/best.pt \
  --classifier-name ultralytics \
  --classifier-model-path models/best_cls.pt
```

如果使用 `siglip2`：

```bash
python src/servers_and_clients/inference_server.py \
  --host 127.0.0.1 \
  --port 8899 \
  --detector-model-path models/best.pt \
  --classifier-name siglip2 \
  --classifier-model-path models/siglip2 \
  --classifier-candidate-labels "potato,lotus root,green pepper,yellow pepper,garlic,carrot,empty bowl"
```

## 2) 在 mmk2 用 client 调用

只检查 server 和 CUDA 状态：

```bash
python src/servers_and_clients/inference_client.py --host 127.0.0.1 --port 8899
```

对图片测试推理：

```bash
python src/servers_and_clients/inference_client.py \
  --host 127.0.0.1 \
  --port 8899 \
  --image-path path/to/test.jpg \
  --mode detect_and_classify \
  --detector-class-name bowl
```

