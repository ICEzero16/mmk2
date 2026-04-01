"""
Deprecated compatibility shim.

Use `tf_provider` directly in new code.
"""

from tf_provider import TfProviderConfig, build_tf_provider


class ROS2Node:
    def __init__(self):
        self._provider = build_tf_provider(
            tf_config=TfProviderConfig.from_env(),
            source_frame="head_camera_link",
            target_frame="base_link",
        )

    def try_get_tf_matrix(self, source_frame, target_frame):
        return self._provider.get_transform(
            target_frame=target_frame,
            source_frame=source_frame,
        )
