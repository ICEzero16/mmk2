from .aruco_detector import ArucoDepthDetector
from .yolo_detector import YoloDepthDetector


class DetectorWrapper:
    """统一检测器接口包装器：detect(frame, depth, K, dist)。"""

    _REGISTRY = {
        "aruco": ArucoDepthDetector,
        "yolo": YoloDepthDetector,
    }

    def __init__(self, detector):
        if not hasattr(detector, "detect"):
            raise TypeError("detector must provide a detect(...) method")
        self.detector = detector

    @classmethod
    def create(cls, detector_name: str, **kwargs):
        detector_name = detector_name.lower()
        if detector_name not in cls._REGISTRY:
            supported = ", ".join(sorted(cls._REGISTRY.keys()))
            raise ValueError(f"Unsupported detector '{detector_name}', supported: {supported}")
        return cls(cls._REGISTRY[detector_name](**kwargs))

    def detect(self, frame, img_depth, camera_intrinsic, camera_dist_coeffs):
        return self.detector.detect(frame, img_depth, camera_intrinsic, camera_dist_coeffs)


def create_detector(detector_name: str, **kwargs):
    return DetectorWrapper.create(detector_name, **kwargs)

