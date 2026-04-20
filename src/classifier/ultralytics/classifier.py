import numpy as np

from .config import DEFAULT_ULTRALYTICS_CLS_CONFIG


class UltralyticsClassifier:
    """Ultralytics 分类器，统一输出 classify(image) 接口。"""

    def __init__(self, model_path=None):
        from ultralytics import YOLO

        if model_path is None:
            model_path = DEFAULT_ULTRALYTICS_CLS_CONFIG["model_path"]
        self.model = YOLO(model_path)

    def classify(self, image):
        result = self.model.predict(source=image, verbose=False)[0]
        probs = getattr(result, "probs", None)
        if probs is None:
            return []

        names = result.names if hasattr(result, "names") else getattr(self.model, "names", {})
        data = probs.data.detach().cpu().numpy() if hasattr(probs.data, "detach") else np.array(probs.data)
        if data.size == 0:
            return []

        order = np.argsort(-data)
        predictions = []
        for cls_id in order.tolist():
            cls_idx = int(cls_id)
            score = float(data[cls_idx])
            cls_name = str(names.get(cls_idx, cls_idx))
            predictions.append(
                {
                    "class_id": cls_idx,
                    "class": cls_name,
                    "confidence": score,
                }
            )
        return predictions

    def classify_batch(self, images):
        if not images:
            return []

        results = self.model.predict(source=images, verbose=False)
        outputs = []
        for result in results:
            probs = getattr(result, "probs", None)
            if probs is None:
                outputs.append([])
                continue

            names = result.names if hasattr(result, "names") else getattr(self.model, "names", {})
            data = probs.data.detach().cpu().numpy() if hasattr(probs.data, "detach") else np.array(probs.data)
            if data.size == 0:
                outputs.append([])
                continue

            order = np.argsort(-data)
            predictions = []
            for cls_id in order.tolist():
                cls_idx = int(cls_id)
                score = float(data[cls_idx])
                cls_name = str(names.get(cls_idx, cls_idx))
                predictions.append(
                    {
                        "class_id": cls_idx,
                        "class": cls_name,
                        "confidence": score,
                    }
                )
            outputs.append(predictions)
        return outputs
