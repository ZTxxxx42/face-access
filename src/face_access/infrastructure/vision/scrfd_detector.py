"""SCRFD 人脸检测器（DESIGN 8.2）。

实现对齐 InsightFace ``model_zoo/scrfd.py``（buffalo_sc ``det_500m.onnx``）：

- 预处理：等比缩放并左上角放置到 ``input_size×input_size`` 全 0 画布（右下
  零填充，非灰边、非拉伸），BGR→RGB，``(x - 127.5) / 128.0``，float32 NCHW；
  记录 ``det_scale = new_h / h`` 用于坐标反映射。
- 解码：模型输出 9 个张量（scores/bboxes/keypoints 各 3 个，对应 stride
  8/16/32，每个位置 2 个 anchor）；输出允许 ``[N, C]`` 或 ``[1, N, C]``。
  bbox/keypoints 为相对 anchor 中心的距离（乘 stride 还原到输入尺度），
  叠加 anchor 中心后按 ``det_scale`` 反映射回原图（不裁剪）。
- 阈值：``scores >= conf_threshold``（分数直接作为置信度）；按分数降序稳定
  排序后做贪心 NMS（IoU 阈值默认 0.4，与 InsightFace ``nms_thresh=0.4``
  一致；框面积与交集均按 InsightFace 官方含端点约定
  ``(x2 - x1 + 1) * (y2 - y1 + 1)`` 计算），最多保留 ``max_detections`` 个。
- 关键点：SCRFD 原始顺序即 ArcFace 规范顺序（左眼、右眼、鼻尖、左嘴角、
  右嘴角，图像视角）；仍按 ``keypoint_order`` 重排到规范顺序。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from face_access.application.ports import FaceDetection
from face_access.infrastructure.vision.constants import (
    CANONICAL_KEYPOINT_ORDER,
    SCRFD_INPUT_MEAN,
    SCRFD_INPUT_STD,
    SCRFD_NUM_ANCHORS,
    SCRFD_STRIDES,
)
from face_access.infrastructure.vision.errors import ModelInferenceError
from face_access.infrastructure.vision.onnx_session import OnnxModel

_KEYPOINT_COUNT = 5
_SCORE_CHANNELS = 1
_BBOX_CHANNELS = 4
_KEYPOINT_CHANNELS = 10
_OUTPUT_GROUP_SIZE = len(SCRFD_STRIDES)


@dataclass(frozen=True, slots=True)
class ResizeInfo:
    """SCRFD 预处理变换参数，用于把模型输入坐标反映射回原图。"""

    scale: float
    new_width: int
    new_height: int
    input_width: int
    input_height: int
    orig_width: int
    orig_height: int


def _validate_image(image: Any, *, context: str) -> tuple[int, int]:
    if not isinstance(image, np.ndarray):
        raise ModelInferenceError(f"{context}：输入图像必须是 numpy ndarray")
    if image.dtype != np.uint8:
        raise ModelInferenceError(f"{context}：输入图像 dtype 必须为 uint8（实际 {image.dtype}）")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ModelInferenceError(
            f"{context}：输入图像必须为 H×W×3 三通道 BGR（实际形状 {image.shape}）"
        )
    height, width = int(image.shape[0]), int(image.shape[1])
    if height <= 0 or width <= 0:
        raise ModelInferenceError(f"{context}：输入图像尺寸不能为 0（实际 {width}×{height}）")
    return height, width


def preprocess_scrfd(image: np.ndarray, input_size: int) -> tuple[np.ndarray, ResizeInfo]:
    """SCRFD 预处理：等比缩放 + 右下零填充 + ``(x-127.5)/128`` 归一化。

    返回 ``(float32 (1,3,S,S), ResizeInfo)``。输入为 BGR uint8 H×W×3。
    """
    if isinstance(input_size, bool) or not isinstance(input_size, int) or input_size <= 0:
        raise ValueError("input_size 必须为正整数")
    height, width = _validate_image(image, context="SCRFD 预处理")
    input_h = input_size
    input_w = input_size
    im_ratio = height / width
    model_ratio = input_h / input_w
    if im_ratio > model_ratio:
        new_h = input_h
        new_w = max(1, int(new_h / im_ratio))
    else:
        new_w = input_w
        new_h = max(1, int(new_w * im_ratio))
    det_scale = new_h / height
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((input_h, input_w, 3), dtype=np.uint8)
    canvas[:new_h, :new_w] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32)
    tensor = (rgb - SCRFD_INPUT_MEAN) / SCRFD_INPUT_STD
    chw = np.transpose(tensor, (2, 0, 1))
    blob = np.ascontiguousarray(chw[np.newaxis, ...], dtype=np.float32)
    info = ResizeInfo(
        scale=det_scale,
        new_width=new_w,
        new_height=new_h,
        input_width=input_w,
        input_height=input_h,
        orig_width=width,
        orig_height=height,
    )
    return blob, info


def distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """把相对 anchor 中心的距离解码为 xyxy 边界框。

    ``points`` 形状 ``(N, 2)``，``distance`` 形状 ``(N, 4)``（``dx1, dy1,
    dx2, dy2``）；返回 ``(N, 4)`` float32。
    """
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim == 1:
        pts = pts.reshape(-1, 2)
    elif pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"distance2bbox 关键点形状必须为 (N, 2)（实际 {pts.shape}）")
    dist = np.asarray(distance, dtype=np.float32)
    if dist.ndim == 1:
        dist = dist.reshape(-1, 4)
    elif dist.ndim != 2 or dist.shape[1] != 4:
        raise ValueError(f"distance2bbox 距离张量形状必须为 (N, 4)（实际 {dist.shape}）")
    if pts.shape[0] != dist.shape[0]:
        raise ValueError(
            f"distance2bbox 输入数量不一致：points={pts.shape[0]}，distance={dist.shape[0]}"
        )
    x1 = pts[:, 0] - dist[:, 0]
    y1 = pts[:, 1] - dist[:, 1]
    x2 = pts[:, 0] + dist[:, 2]
    y2 = pts[:, 1] + dist[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32)


def distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """把相对 anchor 中心的 10 通道距离解码为 5 个关键点。

    ``points`` 形状 ``(N, 2)``，``distance`` 形状 ``(N, 10)``；返回
    ``(N, 5, 2)`` float32。
    """
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim == 1:
        pts = pts.reshape(-1, 2)
    elif pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"distance2kps 关键点形状必须为 (N, 2)（实际 {pts.shape}）")
    dist = np.asarray(distance, dtype=np.float32)
    if dist.ndim == 1:
        dist = dist.reshape(-1, _KEYPOINT_CHANNELS)
    elif dist.ndim != 2 or dist.shape[1] != _KEYPOINT_CHANNELS:
        raise ValueError(
            f"distance2kps 距离张量形状必须为 (N, 10)（实际 {dist.shape}）"
        )
    if pts.shape[0] != dist.shape[0]:
        raise ValueError(
            f"distance2kps 输入数量不一致：points={pts.shape[0]}，distance={dist.shape[0]}"
        )
    preds: list[np.ndarray] = []
    for i in range(0, _KEYPOINT_CHANNELS, 2):
        preds.append(pts[:, 0] + dist[:, i])
        preds.append(pts[:, 1] + dist[:, i + 1])
    if not preds:
        return np.zeros((pts.shape[0], _KEYPOINT_COUNT, 2), dtype=np.float32)
    return np.stack(preds, axis=1).reshape(-1, _KEYPOINT_COUNT, 2).astype(np.float32)


def nms_indices(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """贪心 NMS，返回保留框索引（按分数降序，int64）。

    框面积与交集均与 InsightFace 官方 ``nms`` 一致，采用含端点像素的公式：
    ``area = (x2 - x1 + 1) * (y2 - y1 + 1)``，
    ``inter = max(xx2 - xx1 + 1, 0) * max(yy2 - yy1 + 1, 0)``（面积再用
    ``np.maximum(..., 0)`` 保证非负）；IoU ``= 交集 / (面积之和 - 交集)``，
    ``IoU <= iou_threshold`` 的框保留。
    """
    boxes_arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores_arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    count = boxes_arr.shape[0]
    if count == 0 or scores_arr.shape[0] != count:
        return np.zeros((0,), dtype=np.int64)
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold 必须在 0..1 之间")
    x1 = boxes_arr[:, 0]
    y1 = boxes_arr[:, 1]
    x2 = boxes_arr[:, 2]
    y2 = boxes_arr[:, 3]
    areas = np.maximum((x2 - x1 + 1.0) * (y2 - y1 + 1.0), 0.0)
    order = np.argsort(-scores_arr, kind="stable")
    keep: list[int] = []
    while order.size > 0:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[current], x1[rest])
        yy1 = np.maximum(y1[current], y1[rest])
        xx2 = np.minimum(x2[current], x2[rest])
        yy2 = np.minimum(y2[current], y2[rest])
        inter = np.maximum(xx2 - xx1 + 1.0, 0.0) * np.maximum(yy2 - yy1 + 1.0, 0.0)
        union = areas[current] + areas[rest] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            iou_vals = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou_vals <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def _anchor_centers(height: int, width: int, stride: int, num_anchors: int) -> np.ndarray:
    """按 InsightFace 规则生成 anchor 中心（每个中心交错重复 ``num_anchors`` 次）。"""
    # np.mgrid[:height, :width] 为 [y_grid, x_grid]，[::-1] 即 [x_grid, y_grid]
    grid: Any = np.mgrid[:height, :width]
    centers = np.stack([grid[1], grid[0]], axis=-1).astype(np.float32) * stride
    centers = centers.reshape(-1, 2)
    if num_anchors != 1:
        centers = np.stack([centers] * num_anchors, axis=1).reshape(-1, 2)
    return centers


def _extract_2d(
    raw: Any,
    *,
    expected_rows: int,
    expected_cols: int,
    stride: int,
    label: str,
) -> np.ndarray:
    """把单个输出规范为 ``(N, C)`` float32，校验 N 与通道数。"""
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(
                f"SCRFD {label} 输出 batch 维必须为 1（stride={stride}，实际 {arr.shape}）"
            )
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(
            f"SCRFD {label} 输出形状非法：期望 2 或 3 维，实际 {arr.shape}（stride={stride}）"
        )
    if arr.shape[1] != expected_cols:
        raise ValueError(
            f"SCRFD {label} 输出通道数不一致：期望 {expected_cols}，"
            f"实际 {arr.shape}（stride={stride}）"
        )
    if arr.shape[0] != expected_rows:
        raise ValueError(
            f"SCRFD {label} 输出位置数不一致：期望 {expected_rows}，"
            f"实际 {arr.shape[0]}（stride={stride}）"
        )
    return np.ascontiguousarray(arr, dtype=np.float32)


def _validate_keypoint_order(keypoint_order: Sequence[str]) -> tuple[str, ...]:
    order = tuple(keypoint_order)
    if len(order) != _KEYPOINT_COUNT or set(order) != set(CANONICAL_KEYPOINT_ORDER):
        raise ValueError(
            f"关键点顺序非法：需要 {list(CANONICAL_KEYPOINT_ORDER)} 的排列，实际 {list(order)}"
        )
    return order


def decode_scrfd(
    outputs: Sequence[Any],
    info: ResizeInfo,
    *,
    conf_threshold: float = 0.5,
    nms_iou: float = 0.4,
    max_detections: int | None = 20,
    keypoint_order: Sequence[str] = CANONICAL_KEYPOINT_ORDER,
    source: str = "scrfd",
) -> list[FaceDetection]:
    """解码 SCRFD 的 9 个原始输出为原图坐标系下的 :class:`FaceDetection` 列表。

    ``outputs`` 顺序为 ``scores[3] + bboxes[3] + keypoints[3]``，各组内按
    ``SCRFD_STRIDES``（8、16、32）排列。
    """
    if not 0.0 <= conf_threshold <= 1.0:
        raise ValueError("conf_threshold 必须在 0..1 之间")
    if not 0.0 <= nms_iou <= 1.0:
        raise ValueError("nms_iou 必须在 0..1 之间")
    if not np.isfinite(info.scale) or info.scale <= 0:
        raise ValueError(f"ResizeInfo.scale 必须为正数（实际 {info.scale!r}）")
    order_names = _validate_keypoint_order(keypoint_order)
    raw_index_by_name = {name: idx for idx, name in enumerate(order_names)}
    canonical_indices = [raw_index_by_name[name] for name in CANONICAL_KEYPOINT_ORDER]

    raw_list = list(outputs)
    expected_count = _OUTPUT_GROUP_SIZE * 3
    if len(raw_list) != expected_count:
        raise ValueError(
            f"SCRFD 需要 {expected_count} 个原始输出（scores+bboxes+keypoints 各 3 个），"
            f"实际 {len(raw_list)} 个"
        )
    score_raw = raw_list[0:_OUTPUT_GROUP_SIZE]
    bbox_raw = raw_list[_OUTPUT_GROUP_SIZE : _OUTPUT_GROUP_SIZE * 2]
    kps_raw = raw_list[_OUTPUT_GROUP_SIZE * 2 : _OUTPUT_GROUP_SIZE * 3]

    input_h = int(info.input_height)
    input_w = int(info.input_width)
    if input_h <= 0 or input_w <= 0:
        raise ValueError(f"ResizeInfo 输入尺寸必须为正数（实际 {input_w}×{input_h}）")

    scores_parts: list[np.ndarray] = []
    boxes_parts: list[np.ndarray] = []
    kps_parts: list[np.ndarray] = []
    for stride, raw_score, raw_bbox, raw_kps in zip(
        SCRFD_STRIDES, score_raw, bbox_raw, kps_raw, strict=True
    ):
        height = input_h // stride
        width = input_w // stride
        expected_rows = height * width * SCRFD_NUM_ANCHORS
        scores_2d = _extract_2d(
            raw_score,
            expected_rows=expected_rows,
            expected_cols=_SCORE_CHANNELS,
            stride=stride,
            label="scores",
        )
        bboxes_2d = _extract_2d(
            raw_bbox,
            expected_rows=expected_rows,
            expected_cols=_BBOX_CHANNELS,
            stride=stride,
            label="bboxes",
        )
        kps_2d = _extract_2d(
            raw_kps,
            expected_rows=expected_rows,
            expected_cols=_KEYPOINT_CHANNELS,
            stride=stride,
            label="keypoints",
        )
        scores_1d = scores_2d.reshape(-1)
        pos = np.where(scores_1d >= conf_threshold)[0]
        if pos.size == 0:
            continue
        centers = _anchor_centers(height, width, stride, SCRFD_NUM_ANCHORS)
        bbox_preds = bboxes_2d * np.float32(stride)
        kps_preds = kps_2d * np.float32(stride)
        boxes = distance2bbox(centers, bbox_preds)
        keypoints = distance2kps(centers, kps_preds)
        scores_parts.append(scores_1d[pos])
        boxes_parts.append(boxes[pos])
        kps_parts.append(keypoints[pos])

    if not scores_parts:
        return []
    all_scores = np.concatenate(scores_parts)
    all_boxes = np.concatenate(boxes_parts) / np.float32(info.scale)
    all_kps = np.concatenate(kps_parts) / np.float32(info.scale)

    sort_order = np.argsort(-all_scores, kind="stable")
    all_scores = all_scores[sort_order]
    all_boxes = all_boxes[sort_order]
    all_kps = all_kps[sort_order]

    kept = nms_indices(all_boxes, all_scores, nms_iou)
    if max_detections is not None and max_detections > 0:
        kept = kept[:max_detections]

    detections: list[FaceDetection] = []
    for index in kept:
        idx = int(index)
        x1, y1, x2, y2 = (float(value) for value in all_boxes[idx])
        reordered_kps = all_kps[idx][canonical_indices]
        landmarks = tuple(
            (float(point[0]), float(point[1])) for point in reordered_kps
        )
        detections.append(
            FaceDetection(
                bbox=(x1, y1, x2, y2),
                score=float(all_scores[idx]),
                landmarks=landmarks,
                source=source,
            )
        )
    return detections


class ScrfdFaceDetector:
    """ONNX Runtime SCRFD 人脸检测器，实现 ``FaceDetector`` 协议。"""

    def __init__(
        self,
        model: OnnxModel,
        *,
        input_size: int = 640,
        conf_threshold: float = 0.5,
        nms_iou: float = 0.4,
        max_detections: int = 20,
        source: str = "scrfd",
        input_name: str | None = None,
        score_outputs: Sequence[str] = ("443", "468", "493"),
        bbox_outputs: Sequence[str] = ("446", "471", "496"),
        keypoint_outputs: Sequence[str] = ("449", "474", "499"),
        keypoint_order: Sequence[str] = CANONICAL_KEYPOINT_ORDER,
        logger: logging.Logger | None = None,
    ) -> None:
        if isinstance(input_size, bool) or not isinstance(input_size, int) or input_size <= 0:
            raise ValueError("input_size 必须为正整数")
        if input_size > 4096:
            raise ValueError("input_size 不能大于 4096")
        if not 0.0 <= conf_threshold <= 1.0:
            raise ValueError("conf_threshold 必须在 0..1 之间")
        if not 0.0 <= nms_iou <= 1.0:
            raise ValueError("nms_iou 必须在 0..1 之间")
        order = _validate_keypoint_order(keypoint_order)

        available_outputs = tuple(model.output_names)
        output_index_by_name = {name: idx for idx, name in enumerate(available_outputs)}
        groups = {
            "scores": tuple(score_outputs),
            "bboxes": tuple(bbox_outputs),
            "keypoints": tuple(keypoint_outputs),
        }
        all_names: list[str] = []
        for group_name, names in groups.items():
            if len(names) != _OUTPUT_GROUP_SIZE:
                raise ValueError(
                    f"{group_name} 输出名必须恰好 {_OUTPUT_GROUP_SIZE} 个（按 stride "
                    f"{list(SCRFD_STRIDES)} 顺序），实际 {list(names)}"
                )
            for name in names:
                if not isinstance(name, str) or not name.strip():
                    raise ValueError(f"{group_name} 输出名不能为空")
                if name not in available_outputs:
                    raise ValueError(
                        f"{group_name} 输出名 {name!r} 不在模型输出中："
                        f"模型输出={list(available_outputs)}"
                    )
            all_names.extend(names)
        if len(set(all_names)) != len(all_names):
            raise ValueError(
                "scores/bboxes/keypoints 三组共 9 个输出名必须互不重复，"
                f"实际 {all_names}"
            )

        if input_name is not None:
            if input_name not in model.input_names:
                raise ValueError(
                    f"输入名 {input_name!r} 不在模型输入中：模型输入={list(model.input_names)}"
                )
            resolved_input_name: str | None = input_name
        elif model.input_names:
            resolved_input_name = model.input_names[0]
        else:
            resolved_input_name = None

        self._model = model
        self._input_size = int(input_size)
        self._conf_threshold = float(conf_threshold)
        self._nms_iou = float(nms_iou)
        self._max_detections = None if max_detections is None else int(max_detections)
        self._source = source
        self._input_name = resolved_input_name
        self._keypoint_order = order
        self._output_indices: tuple[int, ...] = tuple(
            output_index_by_name[name] for name in all_names
        )
        self._logger = logger

    @property
    def input_size(self) -> int:
        return self._input_size

    @property
    def providers(self) -> tuple[str, ...]:
        return self._model.providers

    @property
    def model(self) -> OnnxModel:
        return self._model

    @property
    def input_name(self) -> str | None:
        return self._input_name

    @property
    def output_names(self) -> tuple[str, ...]:
        """按 ``scores[3] + bboxes[3] + keypoints[3]`` 顺序返回的输出名。"""
        names = tuple(self._model.output_names[idx] for idx in self._output_indices)
        return names

    def detect(self, image: Any) -> list[FaceDetection]:
        _validate_image(image, context="SCRFD 人脸检测")
        if self._input_name is None:
            raise ModelInferenceError("检测会话缺少输入名，无法执行推理")
        blob, info = preprocess_scrfd(image, self._input_size)
        outputs = self._model.run({self._input_name: blob})
        ordered: list[Any] = []
        for output_index in self._output_indices:
            if output_index < 0 or output_index >= len(outputs):
                raise ModelInferenceError(
                    f"检测模型输出数量不足：期望索引 {output_index}，实际 {len(outputs)} 个"
                )
            ordered.append(outputs[output_index])
        return decode_scrfd(
            ordered,
            info,
            conf_threshold=self._conf_threshold,
            nms_iou=self._nms_iou,
            max_detections=self._max_detections,
            keypoint_order=self._keypoint_order,
            source=self._source,
        )

    def warmup(self, repeats: int = 3) -> None:
        """零输入预热推理（DESIGN 9.4）。"""
        if repeats < 0:
            raise ValueError("repeats 不能为负数")
        if self._input_name is None:
            raise ModelInferenceError("检测会话缺少输入名，无法预热")
        blob = np.zeros((1, 3, self._input_size, self._input_size), dtype=np.float32)
        for _ in range(repeats):
            self._model.run({self._input_name: blob})


__all__ = [
    "ResizeInfo",
    "ScrfdFaceDetector",
    "decode_scrfd",
    "distance2bbox",
    "distance2kps",
    "nms_indices",
    "preprocess_scrfd",
]
