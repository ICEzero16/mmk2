import json
from pathlib import Path


def _load_default_ultralytics_cls_config():
    cfg_path = Path(__file__).with_name("config.json")
    with cfg_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("classifier.ultralytics config.json must be a JSON object")

    return {
        "model_path": str(data.get("model_path", "yolo11n-cls.pt")),
        "conf_threshold": float(data.get("conf_threshold", 0.0)),
        "class_whitelist": data.get("class_whitelist"),
        "top_k": data.get("top_k"),
    }


DEFAULT_ULTRALYTICS_CLS_CONFIG = _load_default_ultralytics_cls_config()
