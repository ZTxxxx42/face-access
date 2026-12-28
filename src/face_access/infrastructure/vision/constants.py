"""视觉推理共享常量（DESIGN 8.2 / 8.3 / 8.4）。

这些值是领域约定，不作为可调阈值暴露；可调阈值（conf/iou/质量门槛等）来自
``config.yaml``，模型规格来自 ``models/manifest.json``。
"""

from __future__ import annotations

#: ArcFace 标准对齐输出边长（像素）
ALIGNED_FACE_SIZE = 112

#: 五点关键点规范顺序：图像视角左眼、右眼、鼻尖、左嘴角、右嘴角
CANONICAL_KEYPOINT_ORDER: tuple[str, ...] = (
    "left_eye",
    "right_eye",
    "nose",
    "left_mouth",
    "right_mouth",
)

#: ArcFace 112×112 标准五点参考坐标（DESIGN 8.3 表）
ARCFACE_REFERENCE_LANDMARKS: tuple[tuple[float, float], ...] = (
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
)

#: SCRFD 多尺度输出布局标识（scores/bboxes/keypoints 各 3 个，共 9 个输出）
SCRFD_LAYOUT = "scrfd-kps9"

#: SCRFD 三个检测尺度对应的 stride（与输出名组内顺序一致）
SCRFD_STRIDES: tuple[int, ...] = (8, 16, 32)

#: SCRFD 每个 anchor 中心对应的 anchor 数量
SCRFD_NUM_ANCHORS = 2

#: SCRFD 输入归一化均值与标准差：``(x - 127.5) / 128.0``
SCRFD_INPUT_MEAN = 127.5
SCRFD_INPUT_STD = 128.0

#: 支持的检测输入归一化方式
SUPPORTED_DETECTOR_NORMALIZATIONS: frozenset[str] = frozenset({"minus127.5_div128"})

#: 支持的 ArcFace 输入归一化方式
SUPPORTED_NORMALIZATIONS: frozenset[str] = frozenset({"minus127.5_div127.5"})

#: 支持的预处理约定标识
SUPPORTED_PREPROCESS_REFS: frozenset[str] = frozenset({"arcface-112"})
