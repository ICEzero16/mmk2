from .config import DEFAULT_ULTRALYTICS_CLS_CONFIG


class UltralyticsClassifierPostProcessor:
    """分类后处理：置信度筛选、类别白名单、Top-K。"""

    def __init__(self, conf_threshold=None, class_whitelist=None, top_k=None):
        if conf_threshold is None:
            conf_threshold = DEFAULT_ULTRALYTICS_CLS_CONFIG["conf_threshold"]
        if class_whitelist is None:
            class_whitelist = DEFAULT_ULTRALYTICS_CLS_CONFIG["class_whitelist"]
        if top_k is None:
            top_k = DEFAULT_ULTRALYTICS_CLS_CONFIG["top_k"]

        self.conf_threshold = float(conf_threshold)
        self.class_whitelist = set(class_whitelist) if class_whitelist else None
        self.top_k = top_k

    def process(self, predictions, **kwargs):
        items = [p for p in predictions if p.get("confidence", 0.0) >= self.conf_threshold]

        if self.class_whitelist is not None:
            items = [p for p in items if p.get("class") in self.class_whitelist]

        items.sort(key=lambda p: p.get("confidence", 0.0), reverse=True)
        if self.top_k is not None:
            items = items[: int(self.top_k)]

        return items
