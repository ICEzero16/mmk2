from .config import DEFAULT_MANUAL_BBOX_CONFIG


class ManualBBoxPostProcessor:
    """手动框后处理：可选类别筛选、置信度筛选、附加中心点。"""

    def __init__(self, conf_threshold=0.0, class_whitelist=None, top_k=None, add_center=None):
        if add_center is None:
            add_center = DEFAULT_MANUAL_BBOX_CONFIG["add_center"]
        if top_k is None:
            top_k = DEFAULT_MANUAL_BBOX_CONFIG.get("top_k")
        self.conf_threshold = float(conf_threshold)
        self.class_whitelist = set(class_whitelist) if class_whitelist else None
        self.top_k = top_k
        self.add_center = bool(add_center)

    def process(self, detections, **kwargs):
        items = [d for d in detections if float(d.get("confidence", 0.0)) >= self.conf_threshold]

        if self.class_whitelist is not None:
            items = [d for d in items if d.get("class") in self.class_whitelist]

        items.sort(key=lambda d: float(d.get("confidence", 0.0)), reverse=True)
        if self.top_k is not None:
            items = items[: int(self.top_k)]

        if self.add_center:
            for item in items:
                bbox = item.get("bbox", {})
                x1 = bbox.get("x1")
                x2 = bbox.get("x2")
                y1 = bbox.get("y1")
                y2 = bbox.get("y2")
                if None in (x1, x2, y1, y2):
                    item["center"] = {"x": None, "y": None}
                else:
                    item["center"] = {"x": int((x1 + x2) / 2), "y": int((y1 + y2) / 2)}
        return items
