from .aruco import ArucoDetector, ArucoPostProcessor, ArucoVisualizer
from .manual_bbox import ManualBBoxDetector, ManualBBoxPostProcessor, ManualBBoxVisualizer
from .yolo import YoloDetector, YoloPostProcessor, YoloVisualizer


class DetectorWrapper:
    """统一检测器接口包装器：detect(frame) 仅返回 detections。"""

    _REGISTRY = {
        "aruco": ArucoDetector,
        "manual_bbox": ManualBBoxDetector,
        "yolo": YoloDetector,
    }
    _POST_REGISTRY = {
        "aruco": ArucoPostProcessor,
        "manual_bbox": ManualBBoxPostProcessor,
        "yolo": YoloPostProcessor,
    }
    _VIS_REGISTRY = {
        "aruco": ArucoVisualizer,
        "manual_bbox": ManualBBoxVisualizer,
        "yolo": YoloVisualizer,
    }

    @classmethod
    def register_detector(cls, name: str, detector_cls):
        cls._REGISTRY[name.lower()] = detector_cls

    @classmethod
    def register_postprocessor(cls, name: str, postprocessor_cls):
        cls._POST_REGISTRY[name.lower()] = postprocessor_cls

    @classmethod
    def register_visualizer(cls, name: str, visualizer_cls):
        cls._VIS_REGISTRY[name.lower()] = visualizer_cls

    def __init__(self, detector, detector_name, postprocessor=None, visualizer=None):
        if not hasattr(detector, "detect"):
            raise TypeError("detector must provide a detect(...) method")
        self.detector = detector
        self.detector_name = detector_name
        self.postprocessor = postprocessor
        self.visualizer = visualizer

    @classmethod
    def create(cls, detector_name: str, post_kwargs=None, visual_kwargs=None, **kwargs):
        detector_name = detector_name.lower()
        if detector_name not in cls._REGISTRY:
            supported = ", ".join(sorted(cls._REGISTRY.keys()))
            raise ValueError(f"Unsupported detector '{detector_name}', supported: {supported}")
        post_kwargs = post_kwargs or {}
        visual_kwargs = visual_kwargs or {}
        detector = cls._REGISTRY[detector_name](**kwargs)
        post_cls = cls._POST_REGISTRY.get(detector_name)
        vis_cls = cls._VIS_REGISTRY.get(detector_name)
        post = post_cls(**post_kwargs) if post_cls is not None else None
        vis = vis_cls(**visual_kwargs) if vis_cls is not None else None
        return cls(detector, detector_name=detector_name, postprocessor=post, visualizer=vis)

    def detect(self, frame):
        return self.detector.detect(frame)

    def postprocess(self, detections, **kwargs):
        if self.postprocessor is None:
            return detections
        return self.postprocessor.process(detections, **kwargs)

    def detect_and_postprocess(self, frame, **kwargs):
        detections = self.detect(frame)
        processed = self.postprocess(detections, **kwargs)
        return processed

    def visualize(self, frame, detections, **kwargs):
        if self.visualizer is None:
            return frame.copy()
        return self.visualizer.draw(frame, detections, **kwargs)

    def run(self, frame, **kwargs):
        detections = self.detect_and_postprocess(frame, **kwargs)
        vis_frame = self.visualize(frame, detections, **kwargs)
        return vis_frame, detections


def create_detector(detector_name: str, post_kwargs=None, visual_kwargs=None, **kwargs):
    return DetectorWrapper.create(detector_name, post_kwargs=post_kwargs, visual_kwargs=visual_kwargs, **kwargs)
