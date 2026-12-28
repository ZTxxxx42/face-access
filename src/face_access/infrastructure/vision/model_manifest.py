"""模型清单读取与校验（DESIGN 8.4，schema v2：SCRFD + ArcFace）。

校验时机：推理服务启动时全部通过才启动；``scripts/verify_models.py`` 可离线
复用 :func:`verify_manifest`。校验内容：
- 清单 schema（必填字段、类型、输入尺寸与配置一致、detector 输出布局
  ``scrfd-kps9`` 的 9 个输出名与维度）；
- 模型文件路径相对 ``models_dir``，禁止绝对路径与 ``..``；
- 文件存在、``size_bytes`` 一致、流式 sha256 一致；
- 可选（``verify_runtime=True``）：创建 ONNX Runtime 会话、核对输入输出名与
  形状、零填充输入试跑一次核对 9 个输出维度（允许动态分辨率下 N 随输入变化）。
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from face_access.infrastructure.logging_setup import log_event, redact_text
from face_access.infrastructure.vision.constants import (
    ALIGNED_FACE_SIZE,
    CANONICAL_KEYPOINT_ORDER,
    SCRFD_LAYOUT,
    SCRFD_NUM_ANCHORS,
    SCRFD_STRIDES,
    SUPPORTED_DETECTOR_NORMALIZATIONS,
    SUPPORTED_NORMALIZATIONS,
    SUPPORTED_PREPROCESS_REFS,
)
from face_access.infrastructure.vision.errors import ModelManifestError, VisionError
from face_access.infrastructure.vision.onnx_session import (
    AvailableProvidersFn,
    SessionFactory,
    create_onnx_session,
)

MANIFEST_SCHEMA_VERSION = 2
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_HASH_CHUNK_BYTES = 1024 * 1024
_EXAMPLE_HINT = "models/manifest.example.json"
_MODEL_WEIGHTS_HINT = "docs/MODEL_WEIGHTS.md"
_LOGGER = logging.getLogger("face_access.vision.manifest")

# SCRFD 9 输出每组的通道数（按 scores / bboxes / keypoints 顺序）
_SCRFD_CHANNELS = (1, 4, 10)


def _log(
    logger: logging.Logger | None,
    level: int,
    event: str,
    message: str = "",
    /,
    **fields: Any,
) -> None:
    log_event(logger if logger is not None else _LOGGER, level, event, message, **fields)


def _normalize_name_tuple(value: Any, label: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{label} 应为字符串序列")
    result: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{label} 每项应为非空字符串")
        result.append(item.strip())
    if len(result) != len(SCRFD_STRIDES):
        raise ValueError(f"{label} 应包含 {len(SCRFD_STRIDES)} 个输出名")
    return tuple(result)


@dataclass(frozen=True, slots=True)
class DetectorInputSpec:
    name: str
    shape: tuple[int, int, int, int]
    layout: str = "NCHW"
    color: str = "RGB"
    normalize: str = "minus127.5_div128"


@dataclass(frozen=True, slots=True)
class DetectorOutputSpec:
    """SCRFD ``scrfd-kps9`` 输出规格（3 个 stride × scores/bboxes/keypoints）。"""

    layout: str
    strides: tuple[int, ...]
    num_anchors: int
    scores: tuple[str, ...]
    bboxes: tuple[str, ...]
    keypoints: tuple[str, ...]
    keypoint_order: tuple[str, ...] = CANONICAL_KEYPOINT_ORDER

    def __post_init__(self) -> None:
        strides = tuple(self.strides)
        if strides != SCRFD_STRIDES:
            raise ValueError(
                f"SCRFD 输出 strides 必须为 {list(SCRFD_STRIDES)}（实际 {list(strides)}）"
            )
        object.__setattr__(self, "strides", strides)
        if self.layout != SCRFD_LAYOUT:
            raise ValueError(
                f"SCRFD 输出 layout 必须为 {SCRFD_LAYOUT!r}（实际 {self.layout!r}）"
            )
        if isinstance(self.num_anchors, bool) or self.num_anchors != SCRFD_NUM_ANCHORS:
            raise ValueError(
                f"SCRFD 输出 num_anchors 必须为 {SCRFD_NUM_ANCHORS}（实际 {self.num_anchors!r}）"
            )
        scores = _normalize_name_tuple(self.scores, "scores")
        bboxes = _normalize_name_tuple(self.bboxes, "bboxes")
        keypoints = _normalize_name_tuple(self.keypoints, "keypoints")
        object.__setattr__(self, "scores", scores)
        object.__setattr__(self, "bboxes", bboxes)
        object.__setattr__(self, "keypoints", keypoints)
        all_names = (*scores, *bboxes, *keypoints)
        if len(set(all_names)) != len(all_names):
            raise ValueError(f"SCRFD 输出名必须全局唯一（实际 {list(all_names)}）")
        order = tuple(self.keypoint_order)
        if len(order) != len(CANONICAL_KEYPOINT_ORDER) or set(order) != set(
            CANONICAL_KEYPOINT_ORDER
        ):
            raise ValueError(
                f"keypoint_order 必须是 {list(CANONICAL_KEYPOINT_ORDER)} 的一个排列"
            )
        object.__setattr__(self, "keypoint_order", order)

    @property
    def names(self) -> dict[str, tuple[str, ...]]:
        """三组输出名（与清单 JSON 的 ``names`` 字段对应）。"""
        return {
            "scores": self.scores,
            "bboxes": self.bboxes,
            "keypoints": self.keypoints,
        }

    @property
    def all_output_names(self) -> tuple[str, ...]:
        """9 个输出名，顺序与解码约定一致：scores[3] + bboxes[3] + keypoints[3]。"""
        return (*self.scores, *self.bboxes, *self.keypoints)

    def expected_output_shapes(self, input_h: int, input_w: int) -> dict[str, tuple[int, int]]:
        """按输入高宽派生 9 个输出名的期望二维形状（不含前导 batch 维）。

        对每个 stride ``s``：``n = (input_h // s) * (input_w // s) * num_anchors``；
        score 为 ``(n, 1)``、bbox 为 ``(n, 4)``、kps 为 ``(n, 10)``。
        返回字典按 ``scores[3] + bboxes[3] + keypoints[3]`` 顺序给出。
        """
        if (
            isinstance(input_h, bool)
            or isinstance(input_w, bool)
            or not isinstance(input_h, int)
            or not isinstance(input_w, int)
            or input_h <= 0
            or input_w <= 0
        ):
            raise ValueError(f"输入高宽必须为正整数（实际 {input_h!r}×{input_w!r}）")
        shapes: dict[str, tuple[int, int]] = {}
        groups = (
            (self.scores, _SCRFD_CHANNELS[0]),
            (self.bboxes, _SCRFD_CHANNELS[1]),
            (self.keypoints, _SCRFD_CHANNELS[2]),
        )
        for names, channels in groups:
            for stride, name in zip(self.strides, names, strict=True):
                count = (input_h // stride) * (input_w // stride) * self.num_anchors
                shapes[name] = (count, channels)
        return shapes


@dataclass(frozen=True, slots=True)
class EmbedderInputSpec:
    name: str
    shape: tuple[int, int, int, int]
    layout: str = "NCHW"
    color: str = "RGB"
    normalize: str = "minus127.5_div127.5"


@dataclass(frozen=True, slots=True)
class EmbedderOutputSpec:
    name: str
    shape: tuple[int, int]
    embedding_dim: int
    l2_normalized: bool = False


@dataclass(frozen=True, slots=True)
class DetectorManifest:
    id: str
    file: str
    sha256: str
    size_bytes: int
    input: DetectorInputSpec
    output: DetectorOutputSpec
    source_url: str = ""
    license_note: str = ""


@dataclass(frozen=True, slots=True)
class EmbedderManifest:
    id: str
    file: str
    sha256: str
    size_bytes: int
    input: EmbedderInputSpec
    output: EmbedderOutputSpec
    preprocess_ref: str = "arcface-112"
    source_url: str = ""
    license_note: str = ""


@dataclass(frozen=True, slots=True)
class ModelManifest:
    schema_version: int
    detector: DetectorManifest
    embedder: EmbedderManifest
    manifest_path: Path
    models_dir: Path

    @property
    def embedder_version(self) -> str:
        """``{manifest.id}:{sha256前12位}``（DESIGN 8.3）。"""
        return f"{self.embedder.id}:{self.embedder.sha256[:12]}"

    @property
    def detector_model_path(self) -> Path:
        return self.models_dir / self.detector.file

    @property
    def embedder_model_path(self) -> Path:
        return self.models_dir / self.embedder.file


def _fail(field: str, message: str) -> ModelManifestError:
    return ModelManifestError(f"模型清单字段 {field} 无效：{message}")


def _as_dict(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _fail(field, "应为 JSON 对象")
    return value


def _as_str(mapping: Mapping[str, Any], key: str, field: str, *, allow_empty: bool = False) -> str:
    if key not in mapping:
        raise _fail(field, f"缺少必填字段 {key}")
    value = mapping[key]
    if not isinstance(value, str):
        raise _fail(field, f"字段 {key} 应为字符串")
    text = value.strip()
    if not text and not allow_empty:
        raise _fail(field, f"字段 {key} 不能为空")
    return text


def _as_int(
    value: Any,
    field: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _fail(field, "应为整数")
    if minimum is not None and value < minimum:
        raise _fail(field, f"应不小于 {minimum}")
    if maximum is not None and value > maximum:
        raise _fail(field, f"应不大于 {maximum}")
    return value


def _as_int_list(
    value: Any,
    field: str,
    *,
    expected_len: int,
) -> tuple[int, ...]:
    if not isinstance(value, list) or len(value) != expected_len:
        raise _fail(field, f"应为长度为 {expected_len} 的整数数组")
    return tuple(
        _as_int(item, f"{field}[{idx}]", minimum=1) for idx, item in enumerate(value)
    )


def _as_str_list(value: Any, field: str, *, expected_len: int) -> tuple[str, ...]:
    if not isinstance(value, list) or len(value) != expected_len:
        raise _fail(field, f"应为长度为 {expected_len} 的字符串数组")
    names: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise _fail(f"{field}[{idx}]", "应为非空字符串")
        names.append(item.strip())
    return tuple(names)


def _validate_model_file_name(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _fail(field, "应为非空相对路径文件名")
    text = value.strip()
    if "\\" in text or ":" in text or text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise _fail(field, f"必须是相对 models_dir 的 POSIX 路径且不能含绝对路径/盘符：{text!r}")
    # 先按原始文本分段检查，避免 PurePosixPath 把 "./x" 规范化成 "x" 而绕过校验
    raw_parts = text.split("/")
    if ".." in raw_parts or "." in raw_parts:
        raise _fail(field, f"禁止绝对路径、'.' 与 '..'：{text!r}")
    posix = PurePosixPath(text)
    if posix.is_absolute() or ".." in posix.parts or "." in posix.parts or not posix.parts:
        raise _fail(field, f"禁止绝对路径、'.' 与 '..'：{text!r}")
    return posix.as_posix()


def _validate_sha256(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value.strip()):
        raise _fail(
            field,
            "必须为 64 位小写十六进制 sha256（不能保留 '<...>' 占位符）；"
            "请对权重文件计算 sha256 后填入",
        )
    return value.strip()


def _validate_size_bytes(value: Any, field: str) -> int:
    return _as_int(value, field, minimum=1)


def _parse_detector(raw: Any) -> DetectorManifest:
    data = _as_dict(raw, "models.detector")
    model_id = _as_str(data, "id", "models.detector")
    file_name = _validate_model_file_name(data.get("file"), "models.detector.file")
    sha256 = _validate_sha256(data.get("sha256"), "models.detector.sha256")
    size_bytes = _validate_size_bytes(data.get("size_bytes"), "models.detector.size_bytes")

    input_data = _as_dict(data.get("input"), "models.detector.input")
    input_name = _as_str(input_data, "name", "models.detector.input")
    shape = _as_int_list(input_data.get("shape"), "models.detector.input.shape", expected_len=4)
    batch, channels, height, width = shape
    if batch != 1 or channels != 3 or height != width:
        raise _fail(
            "models.detector.input.shape",
            f"必须为 [1, 3, S, S]（实际 {list(shape)}）",
        )
    layout = _as_str(input_data, "layout", "models.detector.input")
    if layout != "NCHW":
        raise _fail("models.detector.input.layout", f"仅支持 NCHW（实际 {layout!r}）")
    color = _as_str(input_data, "color", "models.detector.input")
    if color != "RGB":
        raise _fail("models.detector.input.color", f"仅支持 RGB（实际 {color!r}）")
    normalize = _as_str(input_data, "normalize", "models.detector.input")
    if normalize not in SUPPORTED_DETECTOR_NORMALIZATIONS:
        raise _fail(
            "models.detector.input.normalize",
            f"不支持的归一化 {normalize!r}；支持：{sorted(SUPPORTED_DETECTOR_NORMALIZATIONS)}",
        )
    input_spec = DetectorInputSpec(
        name=input_name,
        shape=(batch, channels, height, width),
        layout=layout,
        color=color,
        normalize=normalize,
    )

    output_data = _as_dict(data.get("output"), "models.detector.output")
    out_layout = _as_str(output_data, "layout", "models.detector.output")
    if out_layout != SCRFD_LAYOUT:
        raise _fail(
            "models.detector.output.layout",
            f"仅支持 {SCRFD_LAYOUT!r}（实际 {out_layout!r}）",
        )
    strides = _as_int_list(
        output_data.get("strides"),
        "models.detector.output.strides",
        expected_len=len(SCRFD_STRIDES),
    )
    if strides != SCRFD_STRIDES:
        raise _fail(
            "models.detector.output.strides",
            f"必须为 {list(SCRFD_STRIDES)}（实际 {list(strides)}）",
        )
    num_anchors = _as_int(
        output_data.get("num_anchors"),
        "models.detector.output.num_anchors",
        minimum=1,
    )
    if num_anchors != SCRFD_NUM_ANCHORS:
        raise _fail(
            "models.detector.output.num_anchors",
            f"必须为 {SCRFD_NUM_ANCHORS}（实际 {num_anchors}）",
        )
    names_data = _as_dict(output_data.get("names"), "models.detector.output.names")
    group_len = len(SCRFD_STRIDES)
    scores = _as_str_list(
        names_data.get("scores"),
        "models.detector.output.names.scores",
        expected_len=group_len,
    )
    bboxes = _as_str_list(
        names_data.get("bboxes"),
        "models.detector.output.names.bboxes",
        expected_len=group_len,
    )
    keypoints = _as_str_list(
        names_data.get("keypoints"),
        "models.detector.output.names.keypoints",
        expected_len=group_len,
    )
    all_names = (*scores, *bboxes, *keypoints)
    duplicates = sorted({name for name in all_names if all_names.count(name) > 1})
    if duplicates:
        raise _fail(
            "models.detector.output.names",
            f"9 个输出名必须全局唯一，重复：{duplicates}",
        )
    raw_order = output_data.get("keypoint_order")
    if (
        not isinstance(raw_order, list)
        or len(raw_order) != len(CANONICAL_KEYPOINT_ORDER)
        or not all(isinstance(item, str) for item in raw_order)
        or set(raw_order) != set(CANONICAL_KEYPOINT_ORDER)
    ):
        raise _fail(
            "models.detector.output.keypoint_order",
            f"必须是 {list(CANONICAL_KEYPOINT_ORDER)} 的一个排列",
        )
    output_spec = DetectorOutputSpec(
        layout=out_layout,
        strides=strides,
        num_anchors=num_anchors,
        scores=scores,
        bboxes=bboxes,
        keypoints=keypoints,
        keypoint_order=tuple(raw_order),
    )
    return DetectorManifest(
        id=model_id,
        file=file_name,
        sha256=sha256,
        size_bytes=size_bytes,
        input=input_spec,
        output=output_spec,
        source_url=str(data.get("source_url", "") or ""),
        license_note=str(data.get("license_note", "") or ""),
    )


def _parse_embedder(raw: Any) -> EmbedderManifest:
    data = _as_dict(raw, "models.embedder")
    model_id = _as_str(data, "id", "models.embedder")
    file_name = _validate_model_file_name(data.get("file"), "models.embedder.file")
    sha256 = _validate_sha256(data.get("sha256"), "models.embedder.sha256")
    size_bytes = _validate_size_bytes(data.get("size_bytes"), "models.embedder.size_bytes")

    input_data = _as_dict(data.get("input"), "models.embedder.input")
    input_name = _as_str(input_data, "name", "models.embedder.input")
    shape = _as_int_list(input_data.get("shape"), "models.embedder.input.shape", expected_len=4)
    expected_shape = (1, 3, ALIGNED_FACE_SIZE, ALIGNED_FACE_SIZE)
    if shape != expected_shape:
        raise _fail(
            "models.embedder.input.shape",
            f"ArcFace 112 预处理约定要求 {list(expected_shape)}（实际 {list(shape)}）",
        )
    layout = _as_str(input_data, "layout", "models.embedder.input")
    if layout != "NCHW":
        raise _fail("models.embedder.input.layout", f"仅支持 NCHW（实际 {layout!r}）")
    color = _as_str(input_data, "color", "models.embedder.input")
    if color != "RGB":
        raise _fail("models.embedder.input.color", f"仅支持 RGB（实际 {color!r}）")
    normalize = _as_str(input_data, "normalize", "models.embedder.input")
    if normalize not in SUPPORTED_NORMALIZATIONS:
        raise _fail(
            "models.embedder.input.normalize",
            f"不支持的归一化 {normalize!r}；支持：{sorted(SUPPORTED_NORMALIZATIONS)}",
        )
    input_spec = EmbedderInputSpec(
        name=input_name,
        shape=(1, 3, ALIGNED_FACE_SIZE, ALIGNED_FACE_SIZE),
        layout=layout,
        color=color,
        normalize=normalize,
    )

    output_data = _as_dict(data.get("output"), "models.embedder.output")
    output_name = _as_str(output_data, "name", "models.embedder.output")
    out_shape = _as_int_list(
        output_data.get("shape"), "models.embedder.output.shape", expected_len=2
    )
    if out_shape[0] != 1:
        raise _fail(
            "models.embedder.output.shape",
            f"batch 维必须为 1（实际 {list(out_shape)}）",
        )
    embedding_dim = _as_int(
        output_data.get("embedding_dim"),
        "models.embedder.output.embedding_dim",
        minimum=1,
    )
    if embedding_dim != out_shape[1]:
        raise _fail(
            "models.embedder.output.embedding_dim",
            f"与输出形状 {list(out_shape)} 不一致",
        )
    raw_l2 = output_data.get("l2_normalized", False)
    if not isinstance(raw_l2, bool):
        raise _fail("models.embedder.output.l2_normalized", "应为布尔值")
    output_spec = EmbedderOutputSpec(
        name=output_name,
        shape=(out_shape[0], out_shape[1]),
        embedding_dim=embedding_dim,
        l2_normalized=raw_l2,
    )

    preprocess_ref = _as_str(data, "preprocess_ref", "models.embedder")
    if preprocess_ref not in SUPPORTED_PREPROCESS_REFS:
        raise _fail(
            "models.embedder.preprocess_ref",
            f"不支持的预处理约定 {preprocess_ref!r}；支持：{sorted(SUPPORTED_PREPROCESS_REFS)}",
        )
    return EmbedderManifest(
        id=model_id,
        file=file_name,
        sha256=sha256,
        size_bytes=size_bytes,
        input=input_spec,
        output=output_spec,
        preprocess_ref=preprocess_ref,
        source_url=str(data.get("source_url", "") or ""),
        license_note=str(data.get("license_note", "") or ""),
    )


def _check_schema_version(schema_version: Any) -> None:
    if not isinstance(schema_version, bool) and schema_version == MANIFEST_SCHEMA_VERSION:
        return
    if not isinstance(schema_version, bool) and schema_version == 1:
        raise _fail(
            "schema_version",
            "检测到旧版 v1 模型清单（YOLO 检测器），当前仅支持 schema_version=2"
            f"（SCRFD + ArcFace）；请按 {_MODEL_WEIGHTS_HINT} 重新生成/更新 "
            f"models/manifest.json（可参考 {_EXAMPLE_HINT}）",
        )
    raise _fail(
        "schema_version",
        f"仅支持 {MANIFEST_SCHEMA_VERSION}（实际 {schema_version!r}）；"
        f"请按 {_MODEL_WEIGHTS_HINT} 重新生成/更新模型清单",
    )


def read_manifest(manifest_path: str | Path) -> ModelManifest:
    """读取并校验清单 schema（不访问权重文件）。"""
    path = Path(manifest_path)
    if not path.exists():
        raise ModelManifestError(
            f"未找到模型清单：{path}。请参考 {_EXAMPLE_HINT} 复制为 models/manifest.json，"
            "并填入实际权重文件名、sha256 与尺寸。"
        )
    if not path.is_file():
        raise ModelManifestError(f"模型清单路径不是文件：{path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise ModelManifestError(f"模型清单不是合法 UTF-8 文本：{path}") from exc
    except json.JSONDecodeError as exc:
        raise ModelManifestError(
            f"模型清单 JSON 解析失败：{path} 第 {exc.lineno} 行第 {exc.colno} 列：{exc.msg}"
        ) from exc
    except OSError as exc:
        raise ModelManifestError(f"读取模型清单失败：{path}：{redact_text(str(exc))}") from exc

    data = _as_dict(raw, "根节点")
    schema_version = data.get("schema_version")
    _check_schema_version(schema_version)
    models = _as_dict(data.get("models"), "models")
    if "detector" not in models:
        raise _fail("models", "缺少 detector 配置")
    if "embedder" not in models:
        raise _fail("models", "缺少 embedder 配置")
    detector = _parse_detector(models["detector"])
    embedder = _parse_embedder(models["embedder"])
    return ModelManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        detector=detector,
        embedder=embedder,
        manifest_path=path,
        models_dir=path.parent,
    )


def _hash_file(path: Path, *, logger: logging.Logger | None, label: str, total_bytes: int) -> str:
    digest = hashlib.sha256()
    hashed = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
            hashed += len(chunk)
            percent = round(hashed * 100.0 / total_bytes, 1) if total_bytes > 0 else 100.0
            _log(
                logger,
                logging.DEBUG,
                "manifest_hash_progress",
                f"正在校验 {label} 模型文件：{percent}%",
                model_kind=label,
                bytes_hashed=hashed,
                total_bytes=total_bytes,
                percent=percent,
            )
    return digest.hexdigest()


def _verify_model_file(
    kind: str,
    model: DetectorManifest | EmbedderManifest,
    models_dir: Path,
    logger: logging.Logger | None,
) -> list[str]:
    errors: list[str] = []
    path = models_dir / model.file
    if not path.exists():
        errors.append(
            f"{kind} 模型文件不存在：{path}（manifest.file={model.file}）；"
            f"请将权重放到 models_dir 下并核对 {_EXAMPLE_HINT}"
        )
        return errors
    if not path.is_file():
        errors.append(f"{kind} 模型路径不是普通文件：{path}")
        return errors
    try:
        actual_size = path.stat().st_size
    except OSError as exc:
        errors.append(f"{kind} 模型文件无法读取：{path}：{redact_text(str(exc))}")
        return errors
    if actual_size != model.size_bytes:
        errors.append(
            f"{kind} 模型文件大小不一致：manifest.size_bytes={model.size_bytes}，"
            f"实际 {actual_size}（{path.name}）"
        )
    try:
        actual_sha = _hash_file(
            path,
            logger=logger,
            label=kind,
            total_bytes=max(actual_size, model.size_bytes),
        )
    except OSError as exc:
        errors.append(f"{kind} 模型文件校验读取失败：{path}：{redact_text(str(exc))}")
        return errors
    if actual_sha != model.sha256:
        errors.append(
            f"{kind} 模型文件 sha256 不一致：manifest.sha256={model.sha256}，"
            f"实际 {actual_sha}（{path.name}）；请确认权重版本并更新 manifest"
        )
    return errors


def _runtime_verify_detector(onnx_model: Any, model: DetectorManifest) -> list[str]:
    """校验 SCRFD detector 会话签名并零输入试跑，返回错误列表。"""
    kind = "detector"
    errors: list[str] = []
    if not onnx_model.input_names:
        errors.append(f"{kind} 会话未暴露输入元数据")
    elif model.input.name not in onnx_model.input_names:
        errors.append(
            f"{kind} 输入名不一致：manifest.input.name={model.input.name!r}，"
            f"模型输入={list(onnx_model.input_names)}"
        )
    else:
        index = onnx_model.input_names.index(model.input.name)
        declared = onnx_model.input_shapes[index] if index < len(onnx_model.input_shapes) else ()
        if len(declared) != len(model.input.shape):
            errors.append(
                f"{kind} 输入形状不一致：manifest={list(model.input.shape)}，"
                f"模型声明={list(declared)}（要求 rank {len(model.input.shape)}）"
            )
        else:
            for dim_actual, dim_expected in zip(declared, model.input.shape, strict=True):
                # 动态符号维（str/None）允许，仅比对具体整数维
                if isinstance(dim_actual, int) and dim_actual != dim_expected:
                    errors.append(
                        f"{kind} 输入形状不一致：manifest={list(model.input.shape)}，"
                        f"模型声明={list(declared)}"
                    )
                    break

    if not onnx_model.output_names:
        errors.append(f"{kind} 会话未暴露输出元数据")
        return errors
    expected_names = list(model.output.all_output_names)
    expected_name_set = set(expected_names)
    actual_names = list(onnx_model.output_names)
    if set(actual_names) != expected_name_set:
        errors.append(
            f"{kind} 输出名不一致：manifest={sorted(expected_name_set)}，模型输出={actual_names}"
        )
        return errors

    channel_by_name: dict[str, int] = {}
    for names, channels in (
        (model.output.scores, _SCRFD_CHANNELS[0]),
        (model.output.bboxes, _SCRFD_CHANNELS[1]),
        (model.output.keypoints, _SCRFD_CHANNELS[2]),
    ):
        for name in names:
            channel_by_name[name] = channels

    for name in expected_names:
        index = actual_names.index(name)
        declared_out: tuple[Any, ...] = (
            onnx_model.output_shapes[index] if index < len(onnx_model.output_shapes) else ()
        )
        if len(declared_out) not in (2, 3):
            errors.append(
                f"{kind} 输出形状不一致：输出 {name} 应为 rank 2 或 3，"
                f"模型声明={list(declared_out)}"
            )
            continue
        if len(declared_out) == 3 and declared_out[0] != 1:
            errors.append(
                f"{kind} 输出形状不一致：输出 {name} 为 3 维时首维必须为 1，"
                f"模型声明={list(declared_out)}"
            )
            continue
        expected_channels = channel_by_name[name]
        if declared_out[-1] != expected_channels:
            errors.append(
                f"{kind} 输出形状不一致：输出 {name} 末维应为 {expected_channels}，"
                f"模型声明={list(declared_out)}"
            )

    try:
        blob = np.zeros(model.input.shape, dtype=np.float32)
        outputs = onnx_model.run({model.input.name: blob})
    except VisionError as exc:
        errors.append(f"{kind} 零输入试跑失败：{exc}")
        return errors

    expected_shapes = model.output.expected_output_shapes(
        model.input.shape[2], model.input.shape[3]
    )
    for name in expected_names:
        index = actual_names.index(name)
        if index >= len(outputs):
            errors.append(
                f"{kind} 试跑输出数量不足：期望输出索引 {index}（{name}），实际 {len(outputs)} 个"
            )
            return errors
        actual_shape = tuple(np.asarray(outputs[index]).shape)
        expected_shape = expected_shapes[name]
        accepted = (expected_shape, (1, expected_shape[0], expected_shape[1]))
        if actual_shape not in accepted:
            errors.append(
                f"{kind} 输出维度与 manifest 不一致：输出 {name} 期望 "
                f"{list(expected_shape)}（或 [1, {expected_shape[0]}, {expected_shape[1]}]），"
                f"实际 {list(actual_shape)}"
            )
    return errors


def _runtime_verify_embedder(onnx_model: Any, model: EmbedderManifest) -> list[str]:
    """校验 ArcFace embedder 会话签名并零输入试跑（保持原逻辑）。"""
    kind = "embedder"
    errors: list[str] = []
    if not onnx_model.input_names:
        errors.append(f"{kind} 会话未暴露输入元数据")
    elif model.input.name not in onnx_model.input_names:
        errors.append(
            f"{kind} 输入名不一致：manifest.input.name={model.input.name!r}，"
            f"模型输入={list(onnx_model.input_names)}"
        )
    else:
        index = onnx_model.input_names.index(model.input.name)
        declared = onnx_model.input_shapes[index] if index < len(onnx_model.input_shapes) else ()
        for dim_actual, dim_expected in zip(declared, model.input.shape, strict=False):
            if isinstance(dim_actual, int) and dim_actual != dim_expected:
                errors.append(
                    f"{kind} 输入形状不一致：manifest={list(model.input.shape)}，"
                    f"模型声明={list(declared)}"
                )
                break
    if not onnx_model.output_names:
        errors.append(f"{kind} 会话未暴露输出元数据")
        return errors
    if model.output.name not in onnx_model.output_names:
        errors.append(
            f"{kind} 输出名不一致：manifest.output.name={model.output.name!r}，"
            f"模型输出={list(onnx_model.output_names)}"
        )
        return errors
    output_index = onnx_model.output_names.index(model.output.name)
    if output_index < len(onnx_model.output_shapes):
        declared_out = onnx_model.output_shapes[output_index]
        for dim_actual, dim_expected in zip(declared_out, model.output.shape, strict=False):
            if isinstance(dim_actual, int) and dim_actual != dim_expected:
                errors.append(
                    f"{kind} 输出形状不一致：manifest={list(model.output.shape)}，"
                    f"模型声明={list(declared_out)}"
                )
                break
    try:
        blob = np.zeros(model.input.shape, dtype=np.float32)
        outputs = onnx_model.run({model.input.name: blob})
    except VisionError as exc:
        errors.append(f"{kind} 零输入试跑失败：{exc}")
        return errors
    if output_index >= len(outputs):
        errors.append(
            f"{kind} 试跑输出数量不足：期望输出索引 {output_index}，实际 {len(outputs)} 个"
        )
        return errors
    actual_shape = tuple(np.asarray(outputs[output_index]).shape)
    if actual_shape != tuple(model.output.shape):
        errors.append(
            f"{kind} 输出维度与 manifest 不一致：期望 {list(model.output.shape)}，"
            f"实际 {list(actual_shape)}"
        )
    return errors


def _runtime_verify_model(
    kind: str,
    model: DetectorManifest | EmbedderManifest,
    model_path: Path,
    *,
    providers_priority: Sequence[str] | None,
    session_factory: SessionFactory | None,
    available_providers_fn: AvailableProvidersFn | None,
    intra_op_threads: int,
    inter_op_threads: int,
    logger: logging.Logger | None,
) -> list[str]:
    try:
        onnx_model = create_onnx_session(
            model_path,
            providers_priority,
            intra_op_threads=intra_op_threads,
            inter_op_threads=inter_op_threads,
            session_factory=session_factory,
            available_providers_fn=available_providers_fn,
            logger=logger,
            model_id=model.id,
            sha256_prefix=model.sha256[:12],
        )
    except VisionError as exc:
        return [f"{kind} 无法创建 ONNX Runtime 会话：{exc}"]
    if isinstance(model, DetectorManifest):
        return _runtime_verify_detector(onnx_model, model)
    return _runtime_verify_embedder(onnx_model, model)


def verify_manifest(
    manifest_path: str | Path,
    *,
    models_dir: str | Path | None = None,
    expected_detector_input_size: int | None = None,
    expected_embedder_input_size: int | None = None,
    verify_runtime: bool = False,
    providers_priority: Sequence[str] | None = None,
    session_factory: SessionFactory | None = None,
    available_providers_fn: AvailableProvidersFn | None = None,
    intra_op_threads: int = 0,
    inter_op_threads: int = 0,
    logger: logging.Logger | None = None,
) -> ModelManifest:
    """完整校验模型清单与权重文件，失败抛中文 :class:`ModelManifestError`。

    返回的 ``ModelManifest`` 中 ``models_dir`` 已解析为实际模型目录。
    """
    manifest = read_manifest(manifest_path)
    effective_models_dir = Path(models_dir) if models_dir is not None else manifest.models_dir
    manifest = replace(manifest, models_dir=effective_models_dir)

    errors: list[str] = []
    if (
        expected_detector_input_size is not None
        and manifest.detector.input.shape[2] != expected_detector_input_size
    ):
        errors.append(
            f"detector 输入尺寸不一致：manifest={manifest.detector.input.shape[2]}，"
            f"配置 models.detector.input_size={expected_detector_input_size}"
        )
    if (
        expected_embedder_input_size is not None
        and manifest.embedder.input.shape[2] != expected_embedder_input_size
    ):
        errors.append(
            f"embedder 输入尺寸不一致：manifest={manifest.embedder.input.shape[2]}，"
            f"配置 models.embedder.input_size={expected_embedder_input_size}"
        )

    errors.extend(
        _verify_model_file("detector", manifest.detector, effective_models_dir, logger)
    )
    errors.extend(
        _verify_model_file("embedder", manifest.embedder, effective_models_dir, logger)
    )
    if errors:
        raise ModelManifestError("模型清单校验失败：\n- " + "\n- ".join(errors))

    runtime_verified = False
    if verify_runtime:
        runtime_errors: list[str] = []
        runtime_errors.extend(
            _runtime_verify_model(
                "detector",
                manifest.detector,
                manifest.detector_model_path,
                providers_priority=providers_priority,
                session_factory=session_factory,
                available_providers_fn=available_providers_fn,
                intra_op_threads=intra_op_threads,
                inter_op_threads=inter_op_threads,
                logger=logger,
            )
        )
        runtime_errors.extend(
            _runtime_verify_model(
                "embedder",
                manifest.embedder,
                manifest.embedder_model_path,
                providers_priority=providers_priority,
                session_factory=session_factory,
                available_providers_fn=available_providers_fn,
                intra_op_threads=intra_op_threads,
                inter_op_threads=inter_op_threads,
                logger=logger,
            )
        )
        if runtime_errors:
            raise ModelManifestError("模型运行时校验失败：\n- " + "\n- ".join(runtime_errors))
        runtime_verified = True

    _log(
        logger,
        logging.INFO,
        "manifest_verified",
        "模型清单校验通过",
        detector_id=manifest.detector.id,
        detector_sha256_prefix=manifest.detector.sha256[:12],
        detector_size_bytes=manifest.detector.size_bytes,
        embedder_id=manifest.embedder.id,
        embedder_sha256_prefix=manifest.embedder.sha256[:12],
        embedder_size_bytes=manifest.embedder.size_bytes,
        embedder_version=manifest.embedder_version,
        models_dir=str(effective_models_dir),
        runtime_verified=runtime_verified,
    )
    return manifest


__all__ = [
    "MANIFEST_SCHEMA_VERSION",
    "DetectorInputSpec",
    "DetectorManifest",
    "DetectorOutputSpec",
    "EmbedderInputSpec",
    "EmbedderManifest",
    "EmbedderOutputSpec",
    "ModelManifest",
    "read_manifest",
    "verify_manifest",
]
