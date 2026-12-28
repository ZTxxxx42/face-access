"""视觉推理基础设施（ONNX Runtime 会话、模型清单、SCRFD 检测、ArcFace 特征、对齐）。

分层约定（DESIGN 第 2 章）：本包只依赖 ``domain`` / ``application`` 与通用
基础设施（``media``、``logging_setup``），**不导入** ``inference`` 或 ``web``；
具体推理框架（onnxruntime）只出现在本包内。编排逻辑位于
``face_access.inference``。
"""

from __future__ import annotations

from face_access.infrastructure.vision.actuator import (
    NoopAccessActuator,
    create_actuator,
)
from face_access.infrastructure.vision.arcface_embedder import (
    ArcFaceEmbedder,
    l2_normalize,
    preprocess_arcface,
)
from face_access.infrastructure.vision.constants import (
    ALIGNED_FACE_SIZE,
    ARCFACE_REFERENCE_LANDMARKS,
    CANONICAL_KEYPOINT_ORDER,
    SCRFD_INPUT_MEAN,
    SCRFD_INPUT_STD,
    SCRFD_LAYOUT,
    SCRFD_NUM_ANCHORS,
    SCRFD_STRIDES,
    SUPPORTED_DETECTOR_NORMALIZATIONS,
    SUPPORTED_NORMALIZATIONS,
    SUPPORTED_PREPROCESS_REFS,
)
from face_access.infrastructure.vision.errors import (
    EmbeddingError,
    ModelInferenceError,
    ModelLoadError,
    ModelManifestError,
    VisionError,
)
from face_access.infrastructure.vision.face_aligner import (
    FivePointFaceAligner,
    align_face,
    estimate_similarity_transform,
    validate_landmarks,
)
from face_access.infrastructure.vision.fakes import (
    FakeFaceDetector,
    FakeFaceEmbedder,
)
from face_access.infrastructure.vision.liveness import (
    NoopLivenessChecker,
    create_liveness_checker,
)
from face_access.infrastructure.vision.loader import (
    LoadedModels,
    load_vision_models,
)
from face_access.infrastructure.vision.model_manifest import (
    DetectorInputSpec,
    DetectorManifest,
    DetectorOutputSpec,
    EmbedderInputSpec,
    EmbedderManifest,
    EmbedderOutputSpec,
    ModelManifest,
    read_manifest,
    verify_manifest,
)
from face_access.infrastructure.vision.onnx_session import (
    DEFAULT_PROVIDER_PRIORITY,
    OnnxModel,
    ProviderSelection,
    create_onnx_session,
    resolve_providers,
)
from face_access.infrastructure.vision.scrfd_detector import (
    ResizeInfo,
    ScrfdFaceDetector,
    decode_scrfd,
    distance2bbox,
    distance2kps,
    nms_indices,
    preprocess_scrfd,
)

__all__ = [
    "ALIGNED_FACE_SIZE",
    "ARCFACE_REFERENCE_LANDMARKS",
    "CANONICAL_KEYPOINT_ORDER",
    "DEFAULT_PROVIDER_PRIORITY",
    "SCRFD_INPUT_MEAN",
    "SCRFD_INPUT_STD",
    "SCRFD_LAYOUT",
    "SCRFD_NUM_ANCHORS",
    "SCRFD_STRIDES",
    "SUPPORTED_DETECTOR_NORMALIZATIONS",
    "SUPPORTED_NORMALIZATIONS",
    "SUPPORTED_PREPROCESS_REFS",
    "ArcFaceEmbedder",
    "DetectorInputSpec",
    "DetectorManifest",
    "DetectorOutputSpec",
    "EmbedderInputSpec",
    "EmbedderManifest",
    "EmbedderOutputSpec",
    "EmbeddingError",
    "FakeFaceDetector",
    "FakeFaceEmbedder",
    "FivePointFaceAligner",
    "LoadedModels",
    "ModelInferenceError",
    "ModelLoadError",
    "ModelManifest",
    "ModelManifestError",
    "NoopAccessActuator",
    "NoopLivenessChecker",
    "OnnxModel",
    "ProviderSelection",
    "ResizeInfo",
    "ScrfdFaceDetector",
    "VisionError",
    "align_face",
    "create_actuator",
    "create_liveness_checker",
    "create_onnx_session",
    "decode_scrfd",
    "distance2bbox",
    "distance2kps",
    "estimate_similarity_transform",
    "l2_normalize",
    "load_vision_models",
    "nms_indices",
    "preprocess_arcface",
    "preprocess_scrfd",
    "read_manifest",
    "resolve_providers",
    "validate_landmarks",
    "verify_manifest",
]
