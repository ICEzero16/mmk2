from .ultralytics import DEFAULT_ULTRALYTICS_CLS_CONFIG, UltralyticsClassifier, UltralyticsClassifierPostProcessor
from .siglip2 import DEFAULT_SIGLIP2_CLS_CONFIG, Siglip2ZeroShotClassifier, Siglip2ClassifierPostProcessor


class ClassifierWrapper:
    """统一分类器接口包装器：classify(image) 返回分类结果。"""

    _REGISTRY = {
        "ultralytics": UltralyticsClassifier,
        "siglip2": Siglip2ZeroShotClassifier,
    }
    _POST_REGISTRY = {
        "ultralytics": UltralyticsClassifierPostProcessor,
        "siglip2": Siglip2ClassifierPostProcessor,
    }

    @classmethod
    def register_classifier(cls, name: str, classifier_cls):
        cls._REGISTRY[name.lower()] = classifier_cls

    @classmethod
    def register_postprocessor(cls, name: str, postprocessor_cls):
        cls._POST_REGISTRY[name.lower()] = postprocessor_cls

    def __init__(self, classifier, classifier_name, postprocessor=None):
        if not hasattr(classifier, "classify"):
            raise TypeError("classifier must provide a classify(...) method")
        self.classifier = classifier
        self.classifier_name = classifier_name
        self.postprocessor = postprocessor

    @classmethod
    def create(cls, classifier_name: str, post_kwargs=None, **kwargs):
        classifier_name = classifier_name.lower()
        if classifier_name not in cls._REGISTRY:
            supported = ", ".join(sorted(cls._REGISTRY.keys()))
            raise ValueError(f"Unsupported classifier '{classifier_name}', supported: {supported}")
        post_kwargs = post_kwargs or {}
        classifier = cls._REGISTRY[classifier_name](**kwargs)
        post_cls = cls._POST_REGISTRY.get(classifier_name)
        post = post_cls(**post_kwargs) if post_cls is not None else None
        return cls(classifier, classifier_name=classifier_name, postprocessor=post)

    def classify(self, image):
        return self.classifier.classify(image)

    def classify_batch(self, images):
        if hasattr(self.classifier, "classify_batch"):
            return self.classifier.classify_batch(images)
        return [self.classify(image) for image in images]

    def postprocess(self, predictions, **kwargs):
        if self.postprocessor is None:
            return predictions
        return self.postprocessor.process(predictions, **kwargs)

    def classify_and_postprocess(self, image, **kwargs):
        predictions = self.classify(image)
        processed = self.postprocess(predictions, **kwargs)
        return processed

    # Compatibility alias with detector wrapper style.
    def detect_and_postprocess(self, image, **kwargs):
        return self.classify_and_postprocess(image, **kwargs)

    def classify_batch_and_postprocess(self, images, **kwargs):
        batch_predictions = self.classify_batch(images)
        return [self.postprocess(predictions, **kwargs) for predictions in batch_predictions]


def create_classifier(classifier_name: str, post_kwargs=None, **kwargs):
    return ClassifierWrapper.create(classifier_name, post_kwargs=post_kwargs, **kwargs)


__all__ = [
    "DEFAULT_ULTRALYTICS_CLS_CONFIG",
    "DEFAULT_SIGLIP2_CLS_CONFIG",
    "ClassifierWrapper",
    "create_classifier",
]
