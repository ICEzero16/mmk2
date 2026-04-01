import json
from pathlib import Path

import cv2


_ARUCO_DICT_NAME_TO_ID = {
    name: value
    for name, value in vars(cv2.aruco).items()
    if name.startswith("DICT_") and isinstance(value, int)
}


def _resolve_aruco_dict(value):
    if isinstance(value, int):
        return value

    if value is None:
        return cv2.aruco.DICT_4X4_1000

    name = str(value).strip()
    if name in _ARUCO_DICT_NAME_TO_ID:
        return _ARUCO_DICT_NAME_TO_ID[name]

    raise ValueError(
        f"Unknown aruco_dict '{value}'. Supported names: {', '.join(sorted(_ARUCO_DICT_NAME_TO_ID.keys()))}"
    )


def _load_default_aruco_config():
    cfg_path = Path(__file__).with_name("config.json")
    with cfg_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("detector.aruco config.json must be a JSON object")

    return {
        "aruco_dict": _resolve_aruco_dict(data.get("aruco_dict", "DICT_4X4_1000")),
        "marker_size": float(data.get("marker_size", 0.04)),
    }


DEFAULT_ARUCO_CONFIG = _load_default_aruco_config()
