import json
from pathlib import Path
from typing import Any, Dict


def _load_default_siglip2_config() -> Dict[str, Any]:
    cfg_path = Path(__file__).with_name("config.json")
    with cfg_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("classifier.siglip2 config.json must be a JSON object")

    candidate_labels = data.get("candidate_labels")
    if candidate_labels is None:
        candidate_labels = []
    if not isinstance(candidate_labels, list):
        raise ValueError("classifier.siglip2 candidate_labels must be a list")

    return {
        "model_path": str(data.get("model_path", "models/siglip2")),
        "candidate_labels": [str(x) for x in candidate_labels],
        "conf_threshold": float(data.get("conf_threshold", 0.0)),
        "class_whitelist": data.get("class_whitelist"),
        "top_k": data.get("top_k"),
        "local_files_only": bool(data.get("local_files_only", True)),
    }


DEFAULT_SIGLIP2_CLS_CONFIG: Dict[str, Any] = _load_default_siglip2_config()
