from .aruco import ArucoDepthDetector, ArucoPostProcessor
from .yolo import YoloDepthDetector, YoloPostProcessor


class DetectorWrapper:
    """统一检测器接口包装器：detect(frame)。"""

    _REGISTRY = {
        "aruco": ArucoDepthDetector,
        "yolo": YoloDepthDetector,
    }
    _POST_REGISTRY = {
        "aruco": ArucoPostProcessor,
        "yolo": YoloPostProcessor,
    }

    @classmethod
    def register_detector(cls, name: str, detector_cls):
        cls._REGISTRY[name.lower()] = detector_cls

    @classmethod
    def register_postprocessor(cls, name: str, postprocessor_cls):
        cls._POST_REGISTRY[name.lower()] = postprocessor_cls

    def __init__(self, detector, detector_name, postprocessor=None):
        if not hasattr(detector, "detect"):
            raise TypeError("detector must provide a detect(...) method")
        self.detector = detector
        self.detector_name = detector_name
        self.postprocessor = postprocessor

    @classmethod
    def create(cls, detector_name: str, post_kwargs=None, **kwargs):
        detector_name = detector_name.lower()
        if detector_name not in cls._REGISTRY:
            supported = ", ".join(sorted(cls._REGISTRY.keys()))
            raise ValueError(f"Unsupported detector '{detector_name}', supported: {supported}")
        post_kwargs = post_kwargs or {}
        detector = cls._REGISTRY[detector_name](**kwargs)
        post_cls = cls._POST_REGISTRY.get(detector_name)
        post = post_cls(**post_kwargs) if post_cls is not None else None
        return cls(detector, detector_name=detector_name, postprocessor=post)

    def detect(self, frame):
        return self.detector.detect(frame)

    def postprocess(self, detections, **kwargs):
        if self.postprocessor is None:
            return detections
        return self.postprocessor.process(detections, **kwargs)

    def detect_and_postprocess(self, frame, **kwargs):
        vis_frame, detections = self.detect(frame)
        processed = self.postprocess(detections, **kwargs)
        return vis_frame, processed


def create_detector(detector_name: str, post_kwargs=None, **kwargs):
    return DetectorWrapper.create(detector_name, post_kwargs=post_kwargs, **kwargs)
