import json
from pathlib import Path


def _load_default_manual_bbox_config():
    cfg_path = Path(__file__).with_name("config.json")
    with cfg_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("detector.manual_bbox config.json must be a JSON object")

    return {
        "class_name": str(data.get("class_name", "bowl")),
        "confidence": float(data.get("confidence", 1.0)),
        "persist_selection": bool(data.get("persist_selection", True)),
        "window_name": str(data.get("window_name", "Manual BBox Selector")),
        "show_crosshair": bool(data.get("show_crosshair", True)),
        "from_center": bool(data.get("from_center", False)),
        "enable_interactive_select": bool(data.get("enable_interactive_select", True)),
        "multi_select_enabled": bool(data.get("multi_select_enabled", True)),
        "max_boxes": data.get("max_boxes"),
        "top_k": data.get("top_k"),
        "add_center": bool(data.get("add_center", True)),
    }


DEFAULT_MANUAL_BBOX_CONFIG = _load_default_manual_bbox_config()
