from dataclasses import dataclass
import os

from .base import IdentityTransformProvider, TransformProvider
from .http_provider.provider import HttpProviderConfig, HttpTransformProvider
from .ros_provider.ros1_provider import Ros1ProviderConfig, Ros1TransformProvider
from .ros_provider.ros2_provider import Ros2ProviderConfig, Ros2TransformProvider


@dataclass
class TfProviderConfig:
    provider: str = "http"

    @staticmethod
    def from_env() -> "TfProviderConfig":
        return TfProviderConfig(
            provider=os.environ.get(
                "MMK2_TF_PROVIDER",
                os.environ.get("MMK2_PC_PROVIDER", "http"),
            )
            .strip()
            .lower(),
        )


def build_tf_provider(
    tf_config: TfProviderConfig,
    source_frame: str,
    target_frame: str,
) -> TransformProvider:
    if source_frame == target_frame:
        return IdentityTransformProvider()

    provider = tf_config.provider
    if provider == "http":
        return HttpTransformProvider(HttpProviderConfig.from_env())
    if provider == "ros1":
        return Ros1TransformProvider(Ros1ProviderConfig.from_env())
    if provider == "ros2":
        return Ros2TransformProvider(Ros2ProviderConfig.from_env())

    raise ValueError(
        f"unsupported provider={provider!r}, expected one of: http, ros1, ros2 "
        "(via MMK2_TF_PROVIDER)"
    )


# Backward-compatible aliases.
ProviderWrapperConfig = TfProviderConfig
build_transform_provider = build_tf_provider
