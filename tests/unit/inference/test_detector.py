"""SCRFD 人脸检测器（预处理 / anchor / 解码 / NMS / OnnxModel 封装）单元测试。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from face_access.application.ports import FaceDetection
from face_access.infrastructure.vision.errors import ModelInferenceError
from face_access.infrastructure.vision.onnx_session import OnnxModel
from face_access.infrastructure.vision.scrfd_detector import (
    ResizeInfo,
    ScrfdFaceDetector,
    decode_scrfd,
    distance2bbox,
    distance2kps,
    nms_indices,
    preprocess_scrfd,
)

SCORE_NAMES = ("443", "468", "493")
BBOX_NAMES = ("446", "471", "496")
KEYPOINT_NAMES = ("449", "474", "499")
OUTPUT_NAMES = (*SCORE_NAMES, *BBOX_NAMES, *KEYPOINT_NAMES)
STRIDES = (8, 16, 32)
NUM_ANCHORS = 2


class RecordingSession:
    """记录 run 调用并返回固定输出的 ONNX 会话替身。"""

    def __init__(self, outputs: Any, *, error: BaseException | None = None) -> None:
        self.outputs = outputs
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def run(self, output_names: Any, feeds: dict[str, Any]) -> Any:
        self.calls.append(dict(feeds))
        if self.error is not None:
            raise self.error
        return self.outputs


def rows_for(stride: int, input_width: int = 640, input_height: int = 640) -> int:
    return (input_height // stride) * (input_width // stride) * NUM_ANCHORS


def empty_outputs(input_width: int = 640, input_height: int = 640) -> list[np.ndarray]:
    """按 scores[3] + bboxes[3] + keypoints[3] 顺序构造全 0 的 9 个 SCRFD 输出。"""
    scores: list[np.ndarray] = []
    bboxes: list[np.ndarray] = []
    keypoints: list[np.ndarray] = []
    for stride in STRIDES:
        rows = rows_for(stride, input_width, input_height)
        scores.append(np.zeros((rows, 1), dtype=np.float32))
        bboxes.append(np.zeros((rows, 4), dtype=np.float32))
        keypoints.append(np.zeros((rows, 10), dtype=np.float32))
    return [*scores, *bboxes, *keypoints]


def output_shapes(
    input_width: int = 640, input_height: int = 640
) -> tuple[tuple[int, int], ...]:
    shapes: list[tuple[int, int]] = []
    for stride in STRIDES:
        shapes.append((rows_for(stride, input_width, input_height), 1))
    for stride in STRIDES:
        shapes.append((rows_for(stride, input_width, input_height), 4))
    for stride in STRIDES:
        shapes.append((rows_for(stride, input_width, input_height), 10))
    return tuple(shapes)


def put_detection(
    outputs: list[np.ndarray],
    stride_index: int,
    anchor_index: int,
    *,
    score: float,
    bbox: tuple[float, float, float, float] = (0.5, 0.25, 1.0, 0.75),
    kps: tuple[float, ...] | None = None,
) -> None:
    """在指定 stride 的指定 anchor 位置写入一条检测（距离以 stride 为单位）。"""
    outputs[stride_index][anchor_index, 0] = score
    outputs[3 + stride_index][anchor_index, :] = bbox
    if kps is not None:
        outputs[6 + stride_index][anchor_index, :] = kps


def anchor_index_for(
    row: int,
    col: int,
    stride: int,
    *,
    anchor: int = 0,
    input_width: int = 640,
) -> int:
    """返回 (row, col) 中心、第 anchor 个 anchor 在对应 stride 输出中的下标。"""
    width_tiles = input_width // stride
    return ((row * width_tiles) + col) * NUM_ANCHORS + anchor


def assert_points_close(actual: Any, expected: Any, *, atol: float = 1e-4) -> None:
    assert actual is not None
    got = np.asarray(actual, dtype=np.float64).reshape(-1, 2)
    want = np.asarray(expected, dtype=np.float64).reshape(-1, 2)
    np.testing.assert_allclose(got, want, atol=atol)


def make_info(
    *,
    scale: float = 1.0,
    input_width: int = 640,
    input_height: int = 640,
    new_width: int | None = None,
    new_height: int | None = None,
    orig_width: int | None = None,
    orig_height: int | None = None,
) -> ResizeInfo:
    return ResizeInfo(
        scale=scale,
        new_width=input_width if new_width is None else new_width,
        new_height=input_height if new_height is None else new_height,
        input_width=input_width,
        input_height=input_height,
        orig_width=input_width if orig_width is None else orig_width,
        orig_height=input_height if orig_height is None else orig_height,
    )


def make_model(
    outputs: Any = None,
    *,
    input_names: tuple[str, ...] = ("input.1",),
    output_names: tuple[str, ...] = OUTPUT_NAMES,
    input_width: int = 640,
    input_height: int = 640,
    error: BaseException | None = None,
) -> tuple[OnnxModel, RecordingSession]:
    session = RecordingSession(outputs, error=error)
    model = OnnxModel(
        session,
        providers=("CPUExecutionProvider",),
        model_path=Path("models/det_500m.onnx"),
        input_names=input_names,
        output_names=output_names,
        input_shapes=((1, 3, input_height, input_width),),
        output_shapes=output_shapes(input_width, input_height),
    )
    return model, session


def zero_image(height: int = 640, width: int = 640) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


# --------------------------------------------------------------------------- preprocess_scrfd


class TestPreprocessScrfd:
    def test_square_image_bgr_to_rgb_and_normalizes(self) -> None:
        # BGR 常数图：B=10, G=20, R=30
        image = np.full((640, 640, 3), (10, 20, 30), dtype=np.uint8)
        blob, info = preprocess_scrfd(image, 640)

        assert blob.shape == (1, 3, 640, 640)
        assert blob.dtype == np.float32
        assert bool(blob.flags["C_CONTIGUOUS"])
        assert isinstance(info, ResizeInfo)
        assert info.scale == pytest.approx(1.0)
        assert (info.new_width, info.new_height) == (640, 640)
        assert (info.input_width, info.input_height) == (640, 640)
        assert (info.orig_width, info.orig_height) == (640, 640)
        # RGB 顺序：R 在通道 0，B 在通道 2；归一化 (x - 127.5) / 128
        expected_rgb = [
            (30 - 127.5) / 128.0,
            (20 - 127.5) / 128.0,
            (10 - 127.5) / 128.0,
        ]
        for channel, value in enumerate(expected_rgb):
            np.testing.assert_allclose(blob[0, channel], value, atol=1e-6)

    def test_landscape_image_resized_and_zero_padded_bottom(self) -> None:
        image = np.full((720, 1280, 3), (10, 20, 30), dtype=np.uint8)
        blob, info = preprocess_scrfd(image, 640)

        assert blob.shape == (1, 3, 640, 640)
        assert info.scale == pytest.approx(0.5)
        assert (info.new_width, info.new_height) == (640, 360)
        assert (info.input_width, info.input_height) == (640, 640)
        assert (info.orig_width, info.orig_height) == (1280, 720)
        # 顶部 360 行是等比缩放后的图像（左上角放置）
        np.testing.assert_allclose(blob[0, 0, :360, :], (30 - 127.5) / 128.0, atol=1e-6)
        np.testing.assert_allclose(blob[0, 1, :360, :], (20 - 127.5) / 128.0, atol=1e-6)
        np.testing.assert_allclose(blob[0, 2, :360, :], (10 - 127.5) / 128.0, atol=1e-6)
        # 底部 280 行为零填充（像素值 0 → (0 - 127.5) / 128，不是 114 灰边）
        pad_expected = (0.0 - 127.5) / 128.0
        np.testing.assert_allclose(blob[0, :, 360:, :], pad_expected, atol=1e-6)

    def test_portrait_image_resized_and_zero_padded_right(self) -> None:
        image = np.full((1280, 720, 3), (10, 20, 30), dtype=np.uint8)
        blob, info = preprocess_scrfd(image, 640)

        assert blob.shape == (1, 3, 640, 640)
        assert info.scale == pytest.approx(0.5)
        assert (info.new_width, info.new_height) == (360, 640)
        assert (info.input_width, info.input_height) == (640, 640)
        assert (info.orig_width, info.orig_height) == (720, 1280)
        # 左侧 360 列是图像，右侧 280 列为零填充
        np.testing.assert_allclose(blob[0, 0, :, :360], (30 - 127.5) / 128.0, atol=1e-6)
        np.testing.assert_allclose(
            blob[0, :, :, 360:], (0.0 - 127.5) / 128.0, atol=1e-6
        )

    @pytest.mark.parametrize(
        ("shape", "input_size", "expected_new", "expected_scale"),
        [
            ((720, 1280, 3), 640, (640, 360), 0.5),
            ((1280, 720, 3), 640, (360, 640), 0.5),
            ((320, 320, 3), 640, (640, 640), 2.0),
            ((100, 200, 3), 320, (320, 160), 1.6),
            ((200, 100, 3), 320, (160, 320), 1.6),
            ((480, 640, 3), 640, (640, 480), 1.0),
        ],
    )
    def test_resize_dimensions_and_scale(
        self,
        shape: tuple[int, int, int],
        input_size: int,
        expected_new: tuple[int, int],
        expected_scale: float,
    ) -> None:
        blob, info = preprocess_scrfd(np.zeros(shape, dtype=np.uint8), input_size)

        assert blob.shape == (1, 3, input_size, input_size)
        assert (info.new_width, info.new_height) == expected_new
        assert info.scale == pytest.approx(expected_scale)
        assert (info.orig_height, info.orig_width) == (shape[0], shape[1])
        assert (info.input_height, info.input_width) == (input_size, input_size)

    @pytest.mark.parametrize(
        ("bad_image", "pattern"),
        [
            (None, "ndarray"),
            ("bad", "ndarray"),
            (np.zeros((10, 10, 3), dtype=np.float32), "uint8"),
            (np.zeros((10, 10), dtype=np.uint8), "H×W×3"),
            (np.zeros((10, 10, 4), dtype=np.uint8), "H×W×3"),
            (np.zeros((0, 10, 3), dtype=np.uint8), "不能为 0"),
        ],
    )
    def test_invalid_image_rejected(self, bad_image: Any, pattern: str) -> None:
        with pytest.raises(ModelInferenceError, match=pattern):
            preprocess_scrfd(bad_image, 64)

    @pytest.mark.parametrize("bad_size", [0, -1, True, 1.5, "640"])
    def test_invalid_input_size_rejected(self, bad_size: Any) -> None:
        with pytest.raises(ValueError, match="input_size"):
            preprocess_scrfd(zero_image(32, 32), bad_size)


# --------------------------------------------------------------------------- distance2bbox / kps


class TestDistance2Bbox:
    def test_decodes_xyxy_from_anchor_center(self) -> None:
        points = np.array([[10.0, 20.0], [100.0, 50.0]], dtype=np.float32)
        dist = np.array(
            [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32
        )
        boxes = distance2bbox(points, dist)

        assert boxes.shape == (2, 4)
        assert boxes.dtype == np.float32
        np.testing.assert_allclose(boxes, [[9, 18, 13, 24], [95, 44, 107, 58]])

    def test_accepts_1d_single_row(self) -> None:
        boxes = distance2bbox(
            np.array([10.0, 20.0], dtype=np.float32),
            np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
        )
        assert boxes.shape == (1, 4)
        np.testing.assert_allclose(boxes, [[9.0, 18.0, 13.0, 24.0]])

    @pytest.mark.parametrize(
        ("points", "dist", "pattern"),
        [
            (np.zeros((2, 3)), np.zeros((2, 4)), "关键点形状"),
            (np.zeros((2, 2)), np.zeros((2, 5)), "距离张量形状"),
            (np.zeros((2, 2)), np.zeros((3, 4)), "输入数量不一致"),
        ],
    )
    def test_invalid_shapes_rejected(
        self, points: np.ndarray, dist: np.ndarray, pattern: str
    ) -> None:
        with pytest.raises(ValueError, match=pattern):
            distance2bbox(points, dist)


class TestDistance2Kps:
    def test_decodes_five_points(self) -> None:
        points = np.array([[10.0, 20.0]], dtype=np.float32)
        dist = np.array(
            [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]], dtype=np.float32
        )
        kps = distance2kps(points, dist)

        assert kps.shape == (1, 5, 2)
        assert kps.dtype == np.float32
        np.testing.assert_allclose(
            kps[0],
            [[11, 22], [13, 24], [15, 26], [17, 28], [19, 30]],
        )

    def test_decodes_multiple_anchors(self) -> None:
        points = np.array([[0.0, 0.0], [16.0, 8.0]], dtype=np.float32)
        dist = np.zeros((2, 10), dtype=np.float32)
        dist[1] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        kps = distance2kps(points, dist)

        assert kps.shape == (2, 5, 2)
        np.testing.assert_allclose(kps[0], np.zeros((5, 2)))
        np.testing.assert_allclose(
            kps[1],
            [[17, 10], [19, 12], [21, 14], [23, 16], [25, 18]],
        )

    def test_accepts_1d_single_row(self) -> None:
        kps = distance2kps(
            np.array([10.0, 20.0], dtype=np.float32),
            np.arange(1, 11, dtype=np.float32),
        )
        assert kps.shape == (1, 5, 2)
        assert kps[0, 0].tolist() == [11.0, 22.0]
        assert kps[0, 4].tolist() == [19.0, 30.0]

    @pytest.mark.parametrize(
        ("points", "dist", "pattern"),
        [
            (np.zeros((2, 3)), np.zeros((2, 10)), "关键点形状"),
            (np.zeros((2, 2)), np.zeros((2, 8)), "距离张量形状"),
            (np.zeros((2, 2)), np.zeros((3, 10)), "输入数量不一致"),
        ],
    )
    def test_invalid_shapes_rejected(
        self, points: np.ndarray, dist: np.ndarray, pattern: str
    ) -> None:
        with pytest.raises(ValueError, match=pattern):
            distance2kps(points, dist)


# --------------------------------------------------------------------------- nms_indices


def insightface_nms_reference(
    boxes: np.ndarray, scores: np.ndarray, thresh: float
) -> list[int]:
    """InsightFace 官方 ``model_zoo/scrfd.py::nms`` 的 NumPy 参考实现（含端点 +1 口径）。

    仅用于对拍；``scores`` 需互不相同，以规避官方实现非稳定 ``argsort`` 在并列
    分数上的顺序差异。
    """
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep


class TestNmsIndices:
    def test_empty_input(self) -> None:
        result = nms_indices(np.zeros((0, 4)), np.zeros((0,)), 0.4)
        assert result.shape == (0,)
        assert result.dtype == np.int64

    def test_mismatched_lengths_return_empty(self) -> None:
        result = nms_indices(np.zeros((2, 4)), np.zeros((3,)), 0.4)
        assert result.shape == (0,)

    def test_suppresses_overlap_above_threshold(self) -> None:
        boxes = np.array([[0, 0, 2, 1], [0, 0, 1, 1]], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)
        # 含端点 +1 口径：面积 A = 3×2 = 6，面积 B = 2×2 = 4，
        # 交集 = 2×2 = 4，IoU = 4 / (6 + 4 - 4) = 2/3 ≈ 0.6667
        assert nms_indices(boxes, scores, 0.4).tolist() == [0]
        assert nms_indices(boxes, scores, 0.6).tolist() == [0]
        assert nms_indices(boxes, scores, 0.67).tolist() == [0, 1]

    def test_iou_equal_to_threshold_is_kept(self) -> None:
        # 含端点 +1 口径：A = [0,0,3,1] 面积 4×2 = 8，B = [1,0,4,1] 面积 4×2 = 8；
        # 交集 = [1,3]×[0,1] = 3×2 = 6；IoU = 6 / (8 + 8 - 6) = 0.6
        # （无 +1 口径下交集宽度为 2，IoU = 2 / (3 + 3 - 2) = 0.5）
        boxes = np.array([[0, 0, 3, 1], [1, 0, 4, 1]], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)

        # IoU 恰等于阈值（<= 保留）
        assert nms_indices(boxes, scores, 0.6).tolist() == [0, 1]
        # 阈值略低于 IoU（0.59 < 0.6）即抑制
        assert nms_indices(boxes, scores, 0.59).tolist() == [0]
        # 0.5 阈值下抑制也印证 +1 口径：旧无 +1 口径算得 0.5 会保留
        assert nms_indices(boxes, scores, 0.5).tolist() == [0]

    def test_exact_half_iou_boundary(self) -> None:
        # A = [0,0,1,1] 面积 2×2 = 4；B = [0,0,3,1] 面积 4×2 = 8；
        # 交集 = [0,1]×[0,1] = 2×2 = 4；IoU = 4 / (4 + 8 - 4) = 0.5
        boxes = np.array([[0, 0, 1, 1], [0, 0, 3, 1]], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)

        assert nms_indices(boxes, scores, 0.5).tolist() == [0, 1]
        assert nms_indices(boxes, scores, 0.49).tolist() == [0]

    def test_edge_contact_counts_as_intersection(self) -> None:
        # 仅共享一列像素（含端点约定）：A = [0,0,1,1] 面积 4，B = [1,0,2,1] 面积 4，
        # 交集 = [1,1]×[0,1] = 1×2 = 2，IoU = 2 / (4 + 4 - 2) = 1/3 ≈ 0.3333
        # （无 +1 口径下交集体积为 0，任意阈值都会保留）
        boxes = np.array([[0, 0, 1, 1], [1, 0, 2, 1]], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)

        assert nms_indices(boxes, scores, 0.4).tolist() == [0, 1]
        assert nms_indices(boxes, scores, 0.3).tolist() == [0]

    def test_corner_contact_counts_as_intersection(self) -> None:
        # 仅共享一个角点像素：A = [0,0,1,1] 面积 4，B = [1,1,2,2] 面积 4，
        # 交集 = 1×1 = 1，IoU = 1 / (4 + 4 - 1) = 1/7 ≈ 0.1429
        boxes = np.array([[0, 0, 1, 1], [1, 1, 2, 2]], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)

        assert nms_indices(boxes, scores, 0.15).tolist() == [0, 1]
        assert nms_indices(boxes, scores, 0.14).tolist() == [0]
        # 无 +1 口径下交集为 0，即使阈值 0 也会保留
        assert nms_indices(boxes, scores, 0.0).tolist() == [0]

    def test_point_box_has_unit_area_under_inclusive_convention(self) -> None:
        # 单像素点框 [5,5,5,5] 面积为 (5-5+1)×(5-5+1) = 1，两个同位置点框 IoU = 1
        boxes = np.array([[5, 5, 5, 5], [5, 5, 5, 5]], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)

        assert nms_indices(boxes, scores, 0.4).tolist() == [0]
        assert nms_indices(boxes, scores, 1.0).tolist() == [0, 1]

    def test_output_sorted_by_score_desc(self) -> None:
        boxes = np.array(
            [[0, 0, 1, 1], [10, 10, 11, 11], [20, 20, 21, 21]], dtype=np.float32
        )
        scores = np.array([0.6, 0.9, 0.7], dtype=np.float32)
        assert nms_indices(boxes, scores, 0.4).tolist() == [1, 2, 0]

    def test_equal_scores_preserve_input_order(self) -> None:
        boxes = np.array(
            [[0, 0, 1, 1], [10, 10, 11, 11], [20, 20, 21, 21]], dtype=np.float32
        )
        scores = np.array([0.8, 0.8, 0.8], dtype=np.float32)
        assert nms_indices(boxes, scores, 0.4).tolist() == [0, 1, 2]

    def test_zero_area_boxes_not_suppressed(self) -> None:
        # 含端点 +1 口径下宽或高退化为 0（x2 = x1 - 1 或 y2 = y1 - 1）时面积为 0；
        # 并集为 0 时 IoU 记 0.0，不能产生 NaN
        boxes = np.array(
            [[5, 5, 4, 6], [5, 5, 4, 6], [10, 10, 11, 9]], dtype=np.float32
        )
        scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        assert nms_indices(boxes, scores, 0.4).tolist() == [0, 1, 2]

    def test_iou_threshold_validation(self) -> None:
        boxes = np.zeros((1, 4))
        scores = np.zeros((1,))
        with pytest.raises(ValueError, match="iou_threshold"):
            nms_indices(boxes, scores, 1.5)
        with pytest.raises(ValueError, match="iou_threshold"):
            nms_indices(boxes, scores, -0.1)

    @pytest.mark.parametrize("threshold", [0.0, 0.15, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0])
    def test_matches_insightface_reference_nms(self, threshold: float) -> None:
        # 分数互不相同，避开官方非稳定 argsort 在并列分数上的顺序差异
        boxes = np.array(
            [
                [0, 0, 3, 1],
                [1, 0, 4, 1],
                [0, 0, 1, 1],
                [1, 1, 2, 2],
                [0, 0, 20, 20],
                [10, 10, 30, 30],
                [50, 50, 60, 60],
                [50, 50, 60, 60],
                [200, 200, 210, 210],
            ],
            dtype=np.float64,
        )
        scores = np.array(
            [0.95, 0.9, 0.88, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6], dtype=np.float64
        )

        expected = insightface_nms_reference(boxes, scores, threshold)
        actual = nms_indices(boxes, scores, threshold).tolist()
        assert actual == expected


# --------------------------------------------------------------------------- decode_scrfd


class TestDecodeScrfd:
    def test_empty_outputs_return_no_detections(self) -> None:
        assert decode_scrfd(empty_outputs(), make_info()) == []

    @pytest.mark.parametrize(
        ("stride_index", "stride", "row", "col", "anchor", "expected_center"),
        [
            (0, 8, 0, 0, 0, (0.0, 0.0)),
            (0, 8, 0, 0, 1, (0.0, 0.0)),
            (0, 8, 0, 1, 0, (8.0, 0.0)),
            (0, 8, 0, 1, 1, (8.0, 0.0)),
            (0, 8, 1, 0, 0, (0.0, 8.0)),
            (0, 8, 1, 0, 1, (0.0, 8.0)),
            (0, 8, 2, 3, 1, (24.0, 16.0)),
            (0, 8, 12, 7, 1, (56.0, 96.0)),
            (0, 8, 79, 79, 1, (632.0, 632.0)),
            (1, 16, 0, 0, 0, (0.0, 0.0)),
            (1, 16, 0, 1, 0, (16.0, 0.0)),
            (1, 16, 5, 4, 1, (64.0, 80.0)),
            (2, 32, 0, 1, 1, (32.0, 0.0)),
            (2, 32, 2, 3, 0, (96.0, 64.0)),
        ],
    )
    def test_anchor_order_matches_insightface(
        self,
        stride_index: int,
        stride: int,
        row: int,
        col: int,
        anchor: int,
        expected_center: tuple[float, float],
    ) -> None:
        outputs = empty_outputs()
        index = anchor_index_for(row, col, stride, anchor=anchor)
        put_detection(outputs, stride_index, index, score=0.9)

        detections = decode_scrfd(outputs, make_info())

        assert len(detections) == 1
        cx, cy = expected_center
        # 默认 bbox 距离 (0.5, 0.25, 1.0, 0.75) 以 stride 为单位
        assert detections[0].bbox == pytest.approx(
            (cx - 0.5 * stride, cy - 0.25 * stride, cx + 1.0 * stride, cy + 0.75 * stride)
        )

    def test_rectangular_input_uses_width_and_height_independently(self) -> None:
        outputs = empty_outputs(input_width=320, input_height=640)
        index = anchor_index_for(3, 2, 8, anchor=1, input_width=320)
        put_detection(outputs, 0, index, score=0.9)
        info = make_info(input_width=320, input_height=640)

        detections = decode_scrfd(outputs, info)

        assert len(detections) == 1
        # 中心 = (col*stride, row*stride) = (16, 24)
        assert detections[0].bbox == pytest.approx((12.0, 22.0, 24.0, 30.0))

    def test_decodes_box_and_landmarks_from_anchor(self) -> None:
        outputs = empty_outputs()
        index = anchor_index_for(2, 3, 8, anchor=1)
        put_detection(
            outputs,
            0,
            index,
            score=0.87,
            bbox=(0.5, 0.25, 1.0, 0.75),
            kps=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0),
        )

        detections = decode_scrfd(outputs, make_info())

        assert len(detections) == 1
        det = detections[0]
        assert isinstance(det, FaceDetection)
        # 中心 (24, 16)；距离乘 stride 8
        assert det.bbox == pytest.approx((20.0, 14.0, 32.0, 22.0))
        assert det.score == pytest.approx(0.87)
        assert det.source == "scrfd"
        assert isinstance(det.bbox, tuple)
        assert all(isinstance(value, float) for value in det.bbox)
        assert det.landmarks is not None
        assert_points_close(
            det.landmarks,
            ((32, 32), (48, 48), (64, 64), (80, 80), (96, 96)),
        )
        assert all(
            isinstance(point[0], float) and isinstance(point[1], float)
            for point in det.landmarks
        )

    def test_merges_three_strides_sorted_by_score_desc(self) -> None:
        outputs = empty_outputs()
        # stride 8: 中心 (80, 80)，score 0.6
        put_detection(
            outputs,
            0,
            anchor_index_for(10, 10, 8),
            score=0.6,
            bbox=(1.0, 1.0, 2.0, 2.0),
            kps=(0.0,) * 10,
        )
        # stride 16: 中心 (160, 160)，score 0.9
        put_detection(
            outputs,
            1,
            anchor_index_for(10, 10, 16),
            score=0.9,
            bbox=(1.0, 1.0, 2.0, 2.0),
            kps=(0.0,) * 10,
        )
        # stride 32: 中心 (320, 320)，score 0.75
        put_detection(
            outputs,
            2,
            anchor_index_for(10, 10, 32),
            score=0.75,
            bbox=(1.0, 1.0, 2.0, 2.0),
            kps=(0.0,) * 10,
        )

        detections = decode_scrfd(outputs, make_info())

        assert [round(det.score, 4) for det in detections] == [0.9, 0.75, 0.6]
        assert detections[0].bbox == pytest.approx((144.0, 144.0, 192.0, 192.0))
        assert detections[1].bbox == pytest.approx((288.0, 288.0, 384.0, 384.0))
        assert detections[2].bbox == pytest.approx((72.0, 72.0, 96.0, 96.0))
        assert_points_close(detections[0].landmarks, [(160.0, 160.0)] * 5)
        assert_points_close(detections[1].landmarks, [(320.0, 320.0)] * 5)
        assert_points_close(detections[2].landmarks, [(80.0, 80.0)] * 5)

    def test_does_not_clip_boxes_to_image_bounds(self) -> None:
        outputs = empty_outputs()
        put_detection(
            outputs, 0, 0, score=0.9, bbox=(1.0, 1.0, 2.0, 2.0), kps=(0.0,) * 10
        )
        info = make_info(orig_width=100, orig_height=100)

        detections = decode_scrfd(outputs, info)

        assert len(detections) == 1
        assert detections[0].bbox == pytest.approx((-8.0, -8.0, 16.0, 16.0))

    def test_threshold_is_inclusive(self) -> None:
        outputs = empty_outputs()
        put_detection(outputs, 0, anchor_index_for(20, 20, 8), score=0.5)
        put_detection(outputs, 0, anchor_index_for(20, 50, 8), score=0.49)

        detections = decode_scrfd(outputs, make_info(), conf_threshold=0.5)

        assert len(detections) == 1
        assert detections[0].score == pytest.approx(0.5)

    def test_default_conf_threshold_is_half(self) -> None:
        outputs = empty_outputs()
        put_detection(outputs, 0, 0, score=0.49)
        assert decode_scrfd(outputs, make_info()) == []

        outputs = empty_outputs()
        put_detection(outputs, 0, 0, score=0.5)
        assert len(decode_scrfd(outputs, make_info())) == 1

    def test_nms_suppresses_overlapping_lower_score_by_default(self) -> None:
        outputs = empty_outputs()
        # 中心 (80, 80) 与 (88, 80)，框为 (64,64,96,96) 与 (72,64,104,96)；
        # 含端点 +1 口径：面积 = 33×33 = 1089，交集 = 25×33 = 825，
        # IoU = 825 / (1089 + 1089 - 825) = 825 / 1353 ≈ 0.60976
        put_detection(
            outputs, 0, anchor_index_for(10, 10, 8), score=0.8, bbox=(2.0, 2.0, 2.0, 2.0)
        )
        put_detection(
            outputs, 0, anchor_index_for(10, 11, 8), score=0.9, bbox=(2.0, 2.0, 2.0, 2.0)
        )

        detections = decode_scrfd(outputs, make_info())

        assert len(detections) == 1
        assert detections[0].score == pytest.approx(0.9)
        assert detections[0].bbox == pytest.approx((72.0, 64.0, 104.0, 96.0))

        # 0.6 < 0.60976 → 抑制（无 +1 口径算得 0.6 会被保留）
        assert len(decode_scrfd(outputs, make_info(), nms_iou=0.6)) == 1
        # 0.61 >= 0.60976 → 两个框都保留
        both = decode_scrfd(outputs, make_info(), nms_iou=0.61)
        assert [round(det.score, 4) for det in both] == [0.9, 0.8]

    def test_duplicate_anchor_pair_suppressed_by_nms(self) -> None:
        outputs = empty_outputs()
        # 同一中心的两个 anchor 产生完全相同的框（IoU = 1）
        put_detection(outputs, 0, 0, score=0.8)
        put_detection(outputs, 0, 1, score=0.7)

        detections = decode_scrfd(outputs, make_info())

        assert len(detections) == 1
        assert detections[0].score == pytest.approx(0.8)

    def test_max_detections_limits_after_nms(self) -> None:
        outputs = empty_outputs()
        for col, score in ((10, 0.7), (30, 0.9), (50, 0.8)):
            put_detection(outputs, 0, anchor_index_for(10, col, 8), score=score)
        info = make_info()

        assert len(decode_scrfd(outputs, info, max_detections=20)) == 3
        limited = decode_scrfd(outputs, info, max_detections=2)
        assert [round(det.score, 4) for det in limited] == [0.9, 0.8]
        assert len(decode_scrfd(outputs, info, max_detections=1)) == 1
        # <=0 或 None 表示不限制
        assert len(decode_scrfd(outputs, info, max_detections=0)) == 3
        assert len(decode_scrfd(outputs, info, max_detections=None)) == 3
        assert len(decode_scrfd(outputs, info, max_detections=-1)) == 3

    def test_maps_boxes_and_landmarks_dividing_by_scale(self) -> None:
        outputs = empty_outputs()
        put_detection(
            outputs,
            0,
            anchor_index_for(10, 10, 8),
            score=0.9,
            bbox=(0.5, 0.25, 1.0, 0.75),
            kps=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0),
        )
        info = make_info(
            scale=0.5, new_width=640, new_height=360, orig_width=1280, orig_height=720
        )

        detections = decode_scrfd(outputs, info)

        assert len(detections) == 1
        det = detections[0]
        # 输入坐标 (76, 78, 88, 86) 除以 det_scale=0.5
        assert det.bbox == pytest.approx((152.0, 156.0, 176.0, 172.0))
        assert_points_close(
            det.landmarks,
            ((176, 192), (208, 224), (240, 256), (272, 288), (304, 320)),
        )

    def test_upscaled_image_coordinates_halved(self) -> None:
        outputs = empty_outputs()
        put_detection(outputs, 0, 0, score=0.9)
        info = make_info(scale=2.0, orig_width=320, orig_height=320)

        detections = decode_scrfd(outputs, info)

        assert len(detections) == 1
        assert detections[0].bbox == pytest.approx((-2.0, -1.0, 4.0, 3.0))
        assert_points_close(detections[0].landmarks, [(0.0, 0.0)] * 5)

    def test_landmarks_follow_canonical_order_by_default(self) -> None:
        outputs = empty_outputs()
        put_detection(
            outputs,
            0,
            0,
            score=0.9,
            kps=(1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0),
        )

        detections = decode_scrfd(outputs, make_info())

        assert_points_close(
            detections[0].landmarks,
            [(8, 8), (16, 16), (24, 24), (32, 32), (40, 40)],
        )

    def test_landmarks_reordered_according_to_keypoint_order(self) -> None:
        outputs = empty_outputs()
        # 原始通道顺序：nose, left_eye, right_eye, left_mouth, right_mouth
        put_detection(
            outputs,
            0,
            0,
            score=0.9,
            kps=(0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0),
        )
        order = ("nose", "left_eye", "right_eye", "left_mouth", "right_mouth")

        detections = decode_scrfd(outputs, make_info(), keypoint_order=order)

        # 输出规范顺序：left_eye, right_eye, nose, left_mouth, right_mouth
        assert_points_close(
            detections[0].landmarks,
            [(8, 8), (16, 16), (0, 0), (24, 24), (32, 32)],
        )

    @pytest.mark.parametrize(
        "bad_order",
        [
            ("left_eye", "right_eye", "nose", "left_mouth"),
            ("left_eye", "right_eye", "nose", "left_mouth", "right_mouth", "extra"),
            ("left_eye", "right_eye", "nose", "left_mouth", "left_mouth"),
            ("left_eye", "right_eye", "mouth", "left_mouth", "right_mouth"),
        ],
    )
    def test_invalid_keypoint_order_rejected(self, bad_order: tuple[str, ...]) -> None:
        with pytest.raises(ValueError, match="关键点顺序非法"):
            decode_scrfd(empty_outputs(), make_info(), keypoint_order=bad_order)

    def test_accepts_leading_batch_dimension(self) -> None:
        two_d = empty_outputs()
        put_detection(
            two_d,
            0,
            anchor_index_for(2, 3, 8, anchor=1),
            score=0.9,
            bbox=(0.5, 0.25, 1.0, 0.75),
            kps=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0),
        )
        three_d = [array[np.newaxis, ...] for array in two_d]

        det_2d = decode_scrfd(two_d, make_info())
        det_3d = decode_scrfd(three_d, make_info())

        assert len(det_2d) == len(det_3d) == 1
        assert det_3d[0].bbox == pytest.approx(det_2d[0].bbox)
        assert det_3d[0].score == pytest.approx(det_2d[0].score)
        assert_points_close(det_3d[0].landmarks, det_2d[0].landmarks)

    def test_custom_source_propagated(self) -> None:
        outputs = empty_outputs()
        put_detection(outputs, 0, 0, score=0.9)
        detections = decode_scrfd(outputs, make_info(), source="rtsp")
        assert detections[0].source == "rtsp"

    def test_rejects_wrong_output_count(self) -> None:
        outputs = empty_outputs()
        with pytest.raises(ValueError, match="需要 9 个原始输出"):
            decode_scrfd(outputs[:8], make_info())
        with pytest.raises(ValueError, match="需要 9 个原始输出"):
            decode_scrfd([*outputs, outputs[0]], make_info())

    def test_rejects_batch_dimension_not_one(self) -> None:
        outputs = empty_outputs()
        outputs[0] = np.zeros((2, 12800, 1), dtype=np.float32)
        with pytest.raises(ValueError, match="batch 维必须为 1"):
            decode_scrfd(outputs, make_info())

    @pytest.mark.parametrize(
        ("group_index", "raw_array", "pattern"),
        [
            (0, np.zeros((12799, 1), dtype=np.float32), "位置数不一致"),
            (1, np.zeros((3201, 1), dtype=np.float32), "位置数不一致"),
            (2, np.zeros((801, 1), dtype=np.float32), "位置数不一致"),
            (3, np.zeros((12800, 5), dtype=np.float32), "通道数不一致"),
            (4, np.zeros((3200, 3), dtype=np.float32), "通道数不一致"),
            (5, np.zeros((800, 8), dtype=np.float32), "通道数不一致"),
            (6, np.zeros((12800, 8), dtype=np.float32), "通道数不一致"),
            (7, np.zeros((3200, 12), dtype=np.float32), "通道数不一致"),
            (8, np.zeros((800, 2), dtype=np.float32), "通道数不一致"),
        ],
    )
    def test_rejects_position_or_channel_mismatch(
        self, group_index: int, raw_array: np.ndarray, pattern: str
    ) -> None:
        outputs = empty_outputs()
        outputs[group_index] = raw_array
        with pytest.raises(ValueError, match=pattern):
            decode_scrfd(outputs, make_info())

    @pytest.mark.parametrize(
        "bad_array",
        [
            np.zeros((12800,), dtype=np.float32),
            np.zeros((1, 1, 12800, 1), dtype=np.float32),
        ],
    )
    def test_rejects_invalid_rank(self, bad_array: np.ndarray) -> None:
        outputs = empty_outputs()
        outputs[0] = bad_array
        with pytest.raises(ValueError, match="形状非法"):
            decode_scrfd(outputs, make_info())

    @pytest.mark.parametrize("scale", [0.0, -0.5, float("nan")])
    def test_rejects_invalid_scale(self, scale: float) -> None:
        with pytest.raises(ValueError, match="scale"):
            decode_scrfd(empty_outputs(), make_info(scale=scale))

    @pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan")])
    def test_rejects_invalid_conf_threshold(self, bad: float) -> None:
        with pytest.raises(ValueError, match="conf_threshold"):
            decode_scrfd(empty_outputs(), make_info(), conf_threshold=bad)

    @pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan")])
    def test_rejects_invalid_nms_iou(self, bad: float) -> None:
        with pytest.raises(ValueError, match="nms_iou"):
            decode_scrfd(empty_outputs(), make_info(), nms_iou=bad)


# --------------------------------------------------------------------------- ScrfdFaceDetector


class TestScrfdFaceDetector:
    def test_defaults_and_name_derivation(self) -> None:
        model, _ = make_model(empty_outputs())
        detector = ScrfdFaceDetector(model)

        assert detector.input_size == 640
        assert detector.providers == ("CPUExecutionProvider",)
        assert detector.model is model
        assert detector.input_name == "input.1"
        assert detector.output_names == OUTPUT_NAMES

    def test_input_name_derived_from_first_model_input(self) -> None:
        model, _ = make_model(empty_outputs(), input_names=("foo", "bar"))
        assert ScrfdFaceDetector(model).input_name == "foo"

    def test_explicit_input_name_must_exist(self) -> None:
        model, _ = make_model(empty_outputs(), input_names=("input.1",))
        detector = ScrfdFaceDetector(model, input_name="input.1")
        assert detector.input_name == "input.1"
        with pytest.raises(ValueError, match="输入名"):
            ScrfdFaceDetector(model, input_name="missing")

    def test_empty_model_input_names_leaves_input_name_none(self) -> None:
        model, _ = make_model(empty_outputs(), input_names=())
        assert ScrfdFaceDetector(model).input_name is None

    def test_accepts_manifest_output_names(self) -> None:
        names = (
            "score_8",
            "score_16",
            "score_32",
            "bbox_8",
            "bbox_16",
            "bbox_32",
            "kps_8",
            "kps_16",
            "kps_32",
        )
        outputs = empty_outputs()
        put_detection(outputs, 0, anchor_index_for(2, 3, 8, anchor=1), score=0.9)
        model, _ = make_model(outputs, output_names=names)

        detector = ScrfdFaceDetector(
            model,
            score_outputs=("score_8", "score_16", "score_32"),
            bbox_outputs=("bbox_8", "bbox_16", "bbox_32"),
            keypoint_outputs=("kps_8", "kps_16", "kps_32"),
        )

        assert detector.output_names == names
        detections = detector.detect(zero_image())
        assert len(detections) == 1
        assert detections[0].source == "scrfd"
        assert detections[0].bbox == pytest.approx((20.0, 14.0, 32.0, 22.0))

    def test_detect_runs_model_and_decodes(self) -> None:
        outputs = empty_outputs()
        put_detection(
            outputs,
            0,
            anchor_index_for(2, 3, 8, anchor=1),
            score=0.87,
            bbox=(0.5, 0.25, 1.0, 0.75),
            kps=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0),
        )
        model, session = make_model(outputs)
        detector = ScrfdFaceDetector(model)
        image = np.full((640, 640, 3), (10, 20, 30), dtype=np.uint8)

        detections = detector.detect(image)

        assert len(session.calls) == 1
        assert set(session.calls[0]) == {"input.1"}
        blob = session.calls[0]["input.1"]
        assert blob.shape == (1, 3, 640, 640)
        assert blob.dtype == np.float32
        assert blob[0, 0, 0, 0] == pytest.approx((30 - 127.5) / 128.0, abs=1e-6)
        assert blob[0, 1, 0, 0] == pytest.approx((20 - 127.5) / 128.0, abs=1e-6)
        assert blob[0, 2, 0, 0] == pytest.approx((10 - 127.5) / 128.0, abs=1e-6)
        assert len(detections) == 1
        det = detections[0]
        assert isinstance(det, FaceDetection)
        assert det.source == "scrfd"
        assert det.bbox == pytest.approx((20.0, 14.0, 32.0, 22.0))
        assert det.score == pytest.approx(0.87)
        assert det.landmarks is not None
        assert_points_close(
            det.landmarks,
            ((32, 32), (48, 48), (64, 64), (80, 80), (96, 96)),
        )

    def test_detect_maps_coordinates_with_resize_scale(self) -> None:
        outputs = empty_outputs()
        put_detection(outputs, 0, anchor_index_for(2, 3, 8, anchor=1), score=0.9)
        model, session = make_model(outputs)
        detector = ScrfdFaceDetector(model)

        detections = detector.detect(zero_image(height=720, width=1280))

        blob = session.calls[0]["input.1"]
        assert blob.shape == (1, 3, 640, 640)
        assert len(detections) == 1
        # 输入坐标 (20, 14, 32, 22) / det_scale 0.5 → 原图坐标 ×2
        assert detections[0].bbox == pytest.approx((40.0, 28.0, 64.0, 44.0))

    def test_detect_applies_thresholds_and_max_detections(self) -> None:
        outputs = empty_outputs()
        for col, score in ((10, 0.75), (30, 0.95), (50, 0.85)):
            put_detection(outputs, 0, anchor_index_for(10, col, 8), score=score)
        model, _ = make_model(outputs)

        filtered = ScrfdFaceDetector(model, conf_threshold=0.8, max_detections=5)
        detections = filtered.detect(zero_image())
        assert [round(det.score, 4) for det in detections] == [0.95, 0.85]

        limited = ScrfdFaceDetector(model, conf_threshold=0.8, max_detections=1)
        detections = limited.detect(zero_image())
        assert len(detections) == 1
        assert detections[0].score == pytest.approx(0.95)

    def test_default_max_detections_is_twenty(self) -> None:
        outputs = empty_outputs()
        count = 0
        for row in (10, 14, 18, 22):
            for col in (2, 6, 10, 14, 18, 22, 26):
                count += 1
                put_detection(
                    outputs, 0, anchor_index_for(row, col, 8), score=0.6 + count * 0.01
                )
        assert count == 28
        model, _ = make_model(outputs)

        detections = ScrfdFaceDetector(model).detect(zero_image())
        assert len(detections) == 20
        scores = [det.score for det in detections]
        assert scores == sorted(scores, reverse=True)

        unlimited = ScrfdFaceDetector(model, max_detections=None).detect(zero_image())
        assert len(unlimited) == 28

    def test_detect_maps_outputs_by_name_not_graph_order(self) -> None:
        canonical = empty_outputs()
        put_detection(
            canonical,
            0,
            anchor_index_for(2, 3, 8, anchor=1),
            score=0.9,
            bbox=(0.5, 0.25, 1.0, 0.75),
            kps=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0),
        )
        put_detection(
            canonical,
            2,
            anchor_index_for(10, 10, 32),
            score=0.95,
            bbox=(1.0, 1.0, 2.0, 2.0),
            kps=(0.0,) * 10,
        )
        # 模型图输出顺序打乱：会话按图顺序返回，detector 需按名字取索引
        order = (5, 0, 8, 3, 6, 1, 7, 4, 2)
        shuffled_names = tuple(OUTPUT_NAMES[i] for i in order)
        shuffled_outputs = [canonical[i] for i in order]
        model, _ = make_model(shuffled_outputs, output_names=shuffled_names)

        detections = ScrfdFaceDetector(model).detect(zero_image())

        assert [round(det.score, 4) for det in detections] == [0.95, 0.9]
        assert detections[0].bbox == pytest.approx((288.0, 288.0, 384.0, 384.0))
        assert detections[1].bbox == pytest.approx((20.0, 14.0, 32.0, 22.0))
        assert_points_close(
            detections[1].landmarks,
            ((32, 32), (48, 48), (64, 64), (80, 80), (96, 96)),
        )

    def test_detector_uses_configured_keypoint_order(self) -> None:
        outputs = empty_outputs()
        put_detection(
            outputs,
            0,
            0,
            score=0.9,
            kps=(0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0),
        )
        model, _ = make_model(outputs)
        order = ("nose", "left_eye", "right_eye", "left_mouth", "right_mouth")

        detections = ScrfdFaceDetector(model, keypoint_order=order).detect(zero_image())

        assert_points_close(
            detections[0].landmarks,
            [(8, 8), (16, 16), (0, 0), (24, 24), (32, 32)],
        )

    def test_custom_source(self) -> None:
        outputs = empty_outputs()
        put_detection(outputs, 0, 0, score=0.9)
        model, _ = make_model(outputs)

        detections = ScrfdFaceDetector(model, source="rtsp").detect(zero_image())

        assert detections[0].source == "rtsp"

    @pytest.mark.parametrize(
        "bad_image",
        [
            None,
            "not-an-image",
            np.zeros((10, 10, 3), dtype=np.float32),
            np.zeros((10, 10), dtype=np.uint8),
            np.zeros((10, 10, 4), dtype=np.uint8),
            np.zeros((0, 10, 3), dtype=np.uint8),
        ],
    )
    def test_detect_rejects_invalid_image_without_running_model(
        self, bad_image: Any
    ) -> None:
        model, session = make_model(empty_outputs())
        detector = ScrfdFaceDetector(model)

        with pytest.raises(ModelInferenceError):
            detector.detect(bad_image)

        assert session.calls == []

    def test_detect_requires_input_name(self) -> None:
        model, session = make_model(empty_outputs(), input_names=())
        detector = ScrfdFaceDetector(model)

        with pytest.raises(ModelInferenceError, match="缺少输入名"):
            detector.detect(zero_image())

        assert session.calls == []

    def test_detect_reports_insufficient_outputs(self) -> None:
        model, _ = make_model(empty_outputs()[:8])
        detector = ScrfdFaceDetector(model)

        with pytest.raises(ModelInferenceError, match="输出数量不足"):
            detector.detect(zero_image())

    def test_detect_wraps_session_error(self) -> None:
        model, _ = make_model(empty_outputs(), error=RuntimeError("boom"))
        detector = ScrfdFaceDetector(model)

        with pytest.raises(ModelInferenceError, match="模型推理失败"):
            detector.detect(zero_image())

    @pytest.mark.parametrize("bad_size", [0, -1, True, 1.5, 4097])
    def test_invalid_input_size_rejected(self, bad_size: Any) -> None:
        model, _ = make_model(empty_outputs())
        with pytest.raises(ValueError, match="input_size"):
            ScrfdFaceDetector(model, input_size=bad_size)

    @pytest.mark.parametrize("bad_conf", [-0.01, 1.01, float("nan")])
    def test_invalid_conf_threshold_rejected(self, bad_conf: float) -> None:
        model, _ = make_model(empty_outputs())
        with pytest.raises(ValueError, match="conf_threshold"):
            ScrfdFaceDetector(model, conf_threshold=bad_conf)

    @pytest.mark.parametrize("bad_iou", [-0.01, 1.01, float("nan")])
    def test_invalid_nms_iou_rejected(self, bad_iou: float) -> None:
        model, _ = make_model(empty_outputs())
        with pytest.raises(ValueError, match="nms_iou"):
            ScrfdFaceDetector(model, nms_iou=bad_iou)

    def test_threshold_boundaries_accepted(self) -> None:
        model, _ = make_model(empty_outputs())
        detector = ScrfdFaceDetector(
            model, input_size=32, conf_threshold=0.0, nms_iou=1.0
        )
        assert detector.input_size == 32

    @pytest.mark.parametrize(
        ("kwargs", "pattern"),
        [
            ({"score_outputs": ("443", "468")}, "scores"),
            ({"bbox_outputs": ("446", "471", "496", "extra")}, "bboxes"),
            ({"keypoint_outputs": ("449", "474")}, "keypoints"),
        ],
    )
    def test_output_name_group_must_have_three_names(
        self, kwargs: dict[str, Any], pattern: str
    ) -> None:
        model, _ = make_model(empty_outputs())
        with pytest.raises(ValueError, match=pattern):
            ScrfdFaceDetector(model, **kwargs)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"score_outputs": ("443", "468", "999")},
            {"bbox_outputs": ("446", "471", "496x")},
            {"keypoint_outputs": ("449", "474", "nope")},
        ],
    )
    def test_output_name_must_exist_in_model(self, kwargs: dict[str, Any]) -> None:
        model, _ = make_model(empty_outputs())
        with pytest.raises(ValueError, match="不在模型输出"):
            ScrfdFaceDetector(model, **kwargs)

    def test_blank_output_name_rejected(self) -> None:
        model, _ = make_model(empty_outputs())
        with pytest.raises(ValueError, match="不能为空"):
            ScrfdFaceDetector(model, score_outputs=("443", "468", " "))

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"keypoint_outputs": ("443", "474", "499")},
            {"score_outputs": ("443", "443", "493")},
        ],
    )
    def test_duplicate_output_names_rejected(self, kwargs: dict[str, Any]) -> None:
        model, _ = make_model(empty_outputs())
        with pytest.raises(ValueError, match="互不重复"):
            ScrfdFaceDetector(model, **kwargs)

    @pytest.mark.parametrize(
        "bad_order",
        [
            ("left_eye", "right_eye", "nose", "left_mouth"),
            ("left_eye", "right_eye", "nose", "left_mouth", "left_mouth"),
            ("left_eye", "right_eye", "mouth", "left_mouth", "right_mouth"),
        ],
    )
    def test_invalid_keypoint_order_rejected(self, bad_order: tuple[str, ...]) -> None:
        model, _ = make_model(empty_outputs())
        with pytest.raises(ValueError, match="关键点顺序非法"):
            ScrfdFaceDetector(model, keypoint_order=bad_order)

    def test_warmup_runs_zero_blob_repeats_times(self) -> None:
        model, session = make_model(empty_outputs())
        detector = ScrfdFaceDetector(model, input_size=320)

        detector.warmup()

        assert len(session.calls) == 3
        for feeds in session.calls:
            assert set(feeds) == {"input.1"}
            blob = feeds["input.1"]
            assert blob.shape == (1, 3, 320, 320)
            assert blob.dtype == np.float32
            assert np.count_nonzero(blob) == 0

    def test_warmup_custom_and_zero_repeats(self) -> None:
        model, session = make_model(empty_outputs())
        detector = ScrfdFaceDetector(model)

        detector.warmup(repeats=2)
        assert len(session.calls) == 2

        detector.warmup(repeats=0)
        assert len(session.calls) == 2

    def test_warmup_negative_repeats_rejected(self) -> None:
        model, _ = make_model(empty_outputs())
        detector = ScrfdFaceDetector(model)
        with pytest.raises(ValueError, match="repeats"):
            detector.warmup(repeats=-1)

    def test_warmup_requires_input_name(self) -> None:
        model, session = make_model(empty_outputs(), input_names=())
        detector = ScrfdFaceDetector(model)
        with pytest.raises(ModelInferenceError, match="缺少输入名"):
            detector.warmup()
        assert session.calls == []

    def test_warmup_propagates_inference_error(self) -> None:
        model, _ = make_model(empty_outputs(), error=RuntimeError("boom"))
        detector = ScrfdFaceDetector(model)
        with pytest.raises(ModelInferenceError, match="模型推理失败"):
            detector.warmup(repeats=1)
