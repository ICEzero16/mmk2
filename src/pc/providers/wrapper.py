from dataclasses import dataclass
import os

from .base import IdentityTransformProvider, TransformProvider
from .http_provider.provider import HttpProviderConfig, HttpTransformProvider
from .ros_provider.ros1_provider import Ros1ProviderConfig, Ros1TransformProvider
from .ros_provider.ros2_provider import Ros2ProviderConfig, Ros2TransformProvider


@dataclass
class ProviderWrapperConfig:
    provider: str = "http"

    @staticmethod
    def from_env() -> "ProviderWrapperConfig":
        return ProviderWrapperConfig(
            provider=os.environ.get("MMK2_PC_PROVIDER", "http").strip().lower(),
        )


def build_transform_provider(
    wrapper_config: ProviderWrapperConfig,
    source_frame: str,
    target_frame: str,
) -> TransformProvider:
    if source_frame == target_frame:
        return IdentityTransformProvider()

    provider = wrapper_config.provider
    if provider == "http":
        return HttpTransformProvider(HttpProviderConfig.from_env())
    if provider == "ros1":
        return Ros1TransformProvider(Ros1ProviderConfig.from_env())
    if provider == "ros2":
        return Ros2TransformProvider(Ros2ProviderConfig.from_env())

    raise ValueError(
        f"unsupported MMK2_PC_PROVIDER={provider!r}, expected one of: http, ros1, ros2"
    )
