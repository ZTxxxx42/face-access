"""模型清单读取与校验（schema v2 / 文件校验 / 运行时校验）单元测试。

覆盖 SCRFD ``scrfd-kps9`` 清单：detector 输入（NCHW/RGB/minus127.5_div128）、
9 个输出名（scores/bboxes/keypoints 各 3 个）、strides、num_anchors、
keypoint_order、``expected_output_shapes``、旧版 v1 清单拒绝，以及
``verify_runtime`` 多输出签名核对与零输入试跑规则。
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from face_access.infrastructure.vision.errors import ModelManifestError
from face_access.infrastructure.vision.model_manifest import (
    DetectorInputSpec,
    DetectorOutputSpec,
    read_manifest,
    verify_manifest,
)

DETECTOR_BYTES = b"DETECTOR-WEIGHTS-V2"
EMBEDDER_BYTES = b"EMBEDDER-WEIGHTS-V2"
CPU = "CPUExecutionProvider"

DETECTOR_FILE = "det_500m.onnx"
EMBEDDER_FILE = "embedder.onnx"
DETECTOR_INPUT_NAME = "input.1"

DETECTOR_OUTPUT_NAMES = ("443", "468", "493", "446", "471", "496", "449", "474", "499")
SCORE_NAMES = ("443", "468", "493")
BBOX_NAMES = ("446", "471", "496")
KPS_NAMES = ("449", "474", "499")
STRIDES = (8, 16, 32)
CHANNELS = (1, 4, 10)
KEYPOINT_ORDER = (
    "left_eye",
    "right_eye",
    "nose",
    "left_mouth",
    "right_mouth",
)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def valid_manifest_data(
    *,
    detector_bytes: bytes = DETECTOR_BYTES,
    embedder_bytes: bytes = EMBEDDER_BYTES,
) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "models": {
            "detector": {
                "id": "scrfd-500m-640",
                "file": DETECTOR_FILE,
                "sha256": sha256_hex(detector_bytes),
                "size_bytes": len(detector_bytes),
                "input": {
                    "name": DETECTOR_INPUT_NAME,
                    "shape": [1, 3, 640, 640],
                    "layout": "NCHW",
                    "color": "RGB",
                    "normalize": "minus127.5_div128",
                },
                "output": {
                    "layout": "scrfd-kps9",
                    "strides": list(STRIDES),
                    "num_anchors": 2,
                    "names": {
                        "scores": list(SCORE_NAMES),
                        "bboxes": list(BBOX_NAMES),
                        "keypoints": list(KPS_NAMES),
                    },
                    "keypoint_order": list(KEYPOINT_ORDER),
                },
            },
            "embedder": {
                "id": "arcface-r50",
                "file": EMBEDDER_FILE,
                "sha256": sha256_hex(embedder_bytes),
                "size_bytes": len(embedder_bytes),
                "input": {
                    "name": "input",
                    "shape": [1, 3, 112, 112],
                    "layout": "NCHW",
                    "color": "RGB",
                    "normalize": "minus127.5_div127.5",
                },
                "output": {
                    "name": "output",
                    "shape": [1, 512],
                    "embedding_dim": 512,
                    "l2_normalized": False,
                },
                "preprocess_ref": "arcface-112",
            },
        },
    }


def write_manifest(directory: Path, data: Any, *, name: str = "manifest.json") -> Path:
    path = directory / name
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


@pytest.fixture
def models_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "models"
    directory.mkdir()
    (directory / DETECTOR_FILE).write_bytes(DETECTOR_BYTES)
    (directory / EMBEDDER_FILE).write_bytes(EMBEDDER_BYTES)
    return directory


@pytest.fixture
def manifest_path(models_dir: Path) -> Path:
    return write_manifest(models_dir, valid_manifest_data())


def expected_shapes(
    *, input_size: int = 640, overrides: dict[str, tuple[Any, ...]] | None = None
) -> tuple[tuple[Any, ...], ...]:
    """按输入边长派生 9 个输出声明形状（可选按输出名覆盖单个形状）。"""
    shapes: list[tuple[Any, ...]] = []
    for index, name in enumerate(DETECTOR_OUTPUT_NAMES):
        group, pos = divmod(index, 3)
        stride = STRIDES[pos]
        count = (input_size // stride) * (input_size // stride) * 2
        shape: tuple[Any, ...] = (count, CHANNELS[group])
        if overrides and name in overrides:
            shape = overrides[name]
        shapes.append(shape)
    return tuple(shapes)


def expected_run_result(
    *,
    input_size: int = 640,
    leading_batch: bool = False,
    overrides: dict[str, tuple[int, ...]] | None = None,
) -> list[np.ndarray]:
    """构造与 9 个输出名对应的零填充试跑结果（可选按输出名覆盖单个形状）。"""
    results: list[np.ndarray] = []
    for name, shape in zip(
        DETECTOR_OUTPUT_NAMES, expected_shapes(input_size=input_size), strict=True
    ):
        actual_shape: tuple[int, ...] = (1, *shape) if leading_batch else shape
        if overrides and name in overrides:
            actual_shape = overrides[name]
        results.append(np.zeros(actual_shape, dtype=np.float32))
    return results


# --------------------------------------------------------------------------- read_manifest


class TestReadManifest:
    def test_reads_valid_manifest(self, manifest_path: Path, models_dir: Path) -> None:
        manifest = read_manifest(manifest_path)
        assert manifest.schema_version == 2
        assert manifest.manifest_path == manifest_path
        assert manifest.models_dir == models_dir

        det = manifest.detector
        assert det.id == "scrfd-500m-640"
        assert det.file == DETECTOR_FILE
        assert det.sha256 == sha256_hex(DETECTOR_BYTES)
        assert det.size_bytes == len(DETECTOR_BYTES)
        assert det.input.name == DETECTOR_INPUT_NAME
        assert det.input.shape == (1, 3, 640, 640)
        assert det.input.layout == "NCHW"
        assert det.input.color == "RGB"
        assert det.input.normalize == "minus127.5_div128"
        assert det.output.layout == "scrfd-kps9"
        assert det.output.strides == (8, 16, 32)
        assert det.output.num_anchors == 2
        assert det.output.scores == SCORE_NAMES
        assert det.output.bboxes == BBOX_NAMES
        assert det.output.keypoints == KPS_NAMES
        assert det.output.names == {
            "scores": SCORE_NAMES,
            "bboxes": BBOX_NAMES,
            "keypoints": KPS_NAMES,
        }
        assert det.output.all_output_names == DETECTOR_OUTPUT_NAMES
        assert det.output.keypoint_order == KEYPOINT_ORDER
        assert det.source_url == ""
        assert det.license_note == ""

        emb = manifest.embedder
        assert emb.id == "arcface-r50"
        assert emb.input.shape == (1, 3, 112, 112)
        assert emb.input.normalize == "minus127.5_div127.5"
        assert emb.output.shape == (1, 512)
        assert emb.output.embedding_dim == 512
        assert emb.output.l2_normalized is False
        assert emb.preprocess_ref == "arcface-112"
        assert manifest.embedder_version == f"arcface-r50:{sha256_hex(EMBEDDER_BYTES)[:12]}"
        assert manifest.detector_model_path == models_dir / DETECTOR_FILE
        assert manifest.embedder_model_path == models_dir / EMBEDDER_FILE

    def test_missing_file_mentions_example(
        self, tmp_path: Path, models_dir: Path
    ) -> None:
        with pytest.raises(ModelManifestError) as exc_info:
            read_manifest(models_dir / "nope.json")
        assert "models/manifest.example.json" in str(exc_info.value)

    def test_directory_path_rejected(self, models_dir: Path) -> None:
        with pytest.raises(ModelManifestError, match="不是文件"):
            read_manifest(models_dir)

    def test_bad_json_reports_line_and_column(self, models_dir: Path) -> None:
        path = write_manifest(models_dir, '{\n  "schema_version": ,\n}')
        with pytest.raises(ModelManifestError) as exc_info:
            read_manifest(path)
        text = str(exc_info.value)
        assert "第 2 行" in text
        assert "列" in text

    def test_non_utf8_rejected(self, models_dir: Path) -> None:
        path = models_dir / "bad.json"
        path.write_bytes(b"\xff\xfe\x00\x00")
        with pytest.raises(ModelManifestError, match="UTF-8"):
            read_manifest(path)

    def test_root_must_be_object(self, models_dir: Path) -> None:
        path = write_manifest(models_dir, [1, 2, 3])
        with pytest.raises(ModelManifestError, match="根节点"):
            read_manifest(path)

    @pytest.mark.parametrize("version", [3, 0, True, "2", None])
    def test_schema_version_invalid(self, models_dir: Path, version: Any) -> None:
        data = valid_manifest_data()
        data["schema_version"] = version
        path = write_manifest(models_dir, data)
        with pytest.raises(ModelManifestError, match="schema_version"):
            read_manifest(path)

    def test_legacy_v1_manifest_rejected(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["schema_version"] = 1
        path = write_manifest(models_dir, data)
        with pytest.raises(ModelManifestError) as exc_info:
            read_manifest(path)
        text = str(exc_info.value)
        assert "旧版 v1" in text
        assert "schema_version=2" in text
        assert "docs/MODEL_WEIGHTS.md" in text
        assert "models/manifest.example.json" in text

    def test_v2_with_legacy_output_fields_rejected(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["output"] = {
            "name": "output0",
            "shape": [1, 8400, 20],
            "layout": "old-layout",
            "keypoint_order": list(KEYPOINT_ORDER),
        }
        with pytest.raises(ModelManifestError, match="models.detector.output"):
            read_manifest(write_manifest(models_dir, data))

    def test_models_section_required(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        del data["models"]
        with pytest.raises(ModelManifestError, match="字段 models 无效"):
            read_manifest(write_manifest(models_dir, data))

    def test_detector_and_embedder_required(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        del data["models"]["detector"]
        with pytest.raises(ModelManifestError, match="缺少 detector"):
            read_manifest(write_manifest(models_dir, data))

        data = valid_manifest_data()
        del data["models"]["embedder"]
        with pytest.raises(ModelManifestError, match="缺少 embedder"):
            read_manifest(write_manifest(models_dir, data))

    def test_source_and_license_optional_fields(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["source_url"] = "https://example.invalid/det"
        data["models"]["detector"]["license_note"] = "MIT"
        manifest = read_manifest(write_manifest(models_dir, data))
        assert manifest.detector.source_url == "https://example.invalid/det"
        assert manifest.detector.license_note == "MIT"

    @pytest.mark.parametrize(
        "file_name",
        ["../x.onnx", "/abs/x.onnx", "C:/x.onnx", "dir\\x.onnx", "./x.onnx", "", "  ", 123],
    )
    def test_model_file_name_rejected(self, models_dir: Path, file_name: Any) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["file"] = file_name
        with pytest.raises(ModelManifestError, match="models.detector.file"):
            read_manifest(write_manifest(models_dir, data))

    def test_model_file_name_normalizes_posix(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["file"] = "sub/det_500m.onnx"
        manifest = read_manifest(write_manifest(models_dir, data))
        assert manifest.detector.file == "sub/det_500m.onnx"

    @pytest.mark.parametrize(
        "sha",
        ["abc", "A" * 64, "<fill-sha256>", "g" * 64, "0" * 63, 123],
    )
    def test_sha256_rejected(self, models_dir: Path, sha: Any) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["sha256"] = sha
        with pytest.raises(ModelManifestError, match="models.detector.sha256"):
            read_manifest(write_manifest(models_dir, data))

    @pytest.mark.parametrize("size", [0, -1, True, "12", None])
    def test_size_bytes_rejected(self, models_dir: Path, size: Any) -> None:
        data = valid_manifest_data()
        data["models"]["embedder"]["size_bytes"] = size
        with pytest.raises(ModelManifestError, match="models.embedder.size_bytes"):
            read_manifest(write_manifest(models_dir, data))

    def test_required_string_fields_rejected(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["id"] = "   "
        with pytest.raises(ModelManifestError, match="models.detector"):
            read_manifest(write_manifest(models_dir, data))

        data = valid_manifest_data()
        del data["models"]["detector"]["input"]["name"]
        with pytest.raises(ModelManifestError, match="models.detector.input"):
            read_manifest(write_manifest(models_dir, data))

    @pytest.mark.parametrize(
        "shape",
        [
            [2, 3, 640, 640],
            [1, 3, 640, 480],
            [1, 3, 640, 480, 1],
            [1, 4, 640, 640],
            [1, 3, 640],
            "640",
        ],
    )
    def test_detector_input_shape_rejected(self, models_dir: Path, shape: Any) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["input"]["shape"] = shape
        with pytest.raises(ModelManifestError, match="models.detector.input.shape"):
            read_manifest(write_manifest(models_dir, data))

    @pytest.mark.parametrize("key", ["layout", "color", "normalize"])
    def test_detector_input_required_fields(self, models_dir: Path, key: str) -> None:
        data = valid_manifest_data()
        del data["models"]["detector"]["input"][key]
        with pytest.raises(ModelManifestError, match="models.detector.input"):
            read_manifest(write_manifest(models_dir, data))

    @pytest.mark.parametrize(
        ("key", "value", "field"),
        [
            ("layout", "NHWC", "layout"),
            ("color", "BGR", "color"),
            ("normalize", "0-255", "normalize"),
            ("normalize", "minus127.5_div127.5", "normalize"),
        ],
    )
    def test_detector_input_fields_rejected(
        self, models_dir: Path, key: str, value: Any, field: str
    ) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["input"][key] = value
        with pytest.raises(ModelManifestError, match=f"models.detector.input.{field}"):
            read_manifest(write_manifest(models_dir, data))

    def test_detector_input_spec_defaults(self) -> None:
        spec = DetectorInputSpec("input.1", (1, 3, 640, 640))
        assert spec.layout == "NCHW"
        assert spec.color == "RGB"
        assert spec.normalize == "minus127.5_div128"

    def test_detector_output_layout_rejected(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["output"]["layout"] = "unknown-layout"
        with pytest.raises(ModelManifestError) as exc_info:
            read_manifest(write_manifest(models_dir, data))
        text = str(exc_info.value)
        assert "models.detector.output.layout" in text
        assert "scrfd-kps9" in text

    @pytest.mark.parametrize(
        "strides",
        [
            [8, 16],
            [8, 16, 32, 64],
            [8, 16, 64],
            [16, 8, 32],
            [8, 16, 0],
            [8, 16, True],
            [8, 16, 32.0],
            "8,16,32",
            None,
        ],
    )
    def test_detector_output_strides_rejected(
        self, models_dir: Path, strides: Any
    ) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["output"]["strides"] = strides
        with pytest.raises(ModelManifestError, match="models.detector.output.strides"):
            read_manifest(write_manifest(models_dir, data))

    @pytest.mark.parametrize("anchors", [1, 4, 0, True, 2.0, "2", None])
    def test_detector_output_num_anchors_rejected(
        self, models_dir: Path, anchors: Any
    ) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["output"]["num_anchors"] = anchors
        with pytest.raises(ModelManifestError, match="models.detector.output.num_anchors"):
            read_manifest(write_manifest(models_dir, data))

    def test_detector_output_names_required(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        del data["models"]["detector"]["output"]["names"]
        with pytest.raises(ModelManifestError, match="models.detector.output.names"):
            read_manifest(write_manifest(models_dir, data))

    @pytest.mark.parametrize("group", ["scores", "bboxes", "keypoints"])
    def test_detector_output_name_group_required(
        self, models_dir: Path, group: str
    ) -> None:
        data = valid_manifest_data()
        del data["models"]["detector"]["output"]["names"][group]
        with pytest.raises(
            ModelManifestError, match=f"models.detector.output.names.{group}"
        ):
            read_manifest(write_manifest(models_dir, data))

    @pytest.mark.parametrize(
        ("group", "value"),
        [
            ("scores", ["443", "468"]),
            ("scores", ["443", "468", "493", "500"]),
            ("bboxes", ["446", "471", " "]),
            ("bboxes", ["446", "471", 496]),
            ("keypoints", "449,474,499"),
            ("keypoints", None),
            ("scores", {"8": "443"}),
        ],
    )
    def test_detector_output_name_group_validated(
        self, models_dir: Path, group: str, value: Any
    ) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["output"]["names"][group] = value
        with pytest.raises(
            ModelManifestError, match=f"models.detector.output.names.{group}"
        ):
            read_manifest(write_manifest(models_dir, data))

    @pytest.mark.parametrize(
        ("group", "value", "duplicate"),
        [
            ("keypoints", ["443", "471", "499"], "443"),
            ("scores", ["443", "443", "493"], "443"),
        ],
    )
    def test_detector_output_names_must_be_unique(
        self, models_dir: Path, group: str, value: list[str], duplicate: str
    ) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["output"]["names"][group] = value
        with pytest.raises(ModelManifestError) as exc_info:
            read_manifest(write_manifest(models_dir, data))
        text = str(exc_info.value)
        assert "models.detector.output.names" in text
        assert "全局唯一" in text
        assert duplicate in text

    def test_custom_output_names_accepted(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["output"]["names"] = {
            "scores": ["score_8", "score_16", "score_32"],
            "bboxes": ["bbox_8", "bbox_16", "bbox_32"],
            "keypoints": ["kps_8", "kps_16", "kps_32"],
        }
        manifest = read_manifest(write_manifest(models_dir, data))
        output = manifest.detector.output
        assert output.all_output_names == (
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
        assert output.expected_output_shapes(640, 640)["kps_32"] == (800, 10)

    @pytest.mark.parametrize(
        "order",
        [
            None,
            ["left_eye", "right_eye", "nose", "left_mouth"],
            ["left_eye", "right_eye", "nose", "left_mouth", "left_mouth"],
            ["left_eye", "right_eye", "nose", "left_mouth", "right_mouth", "extra"],
            ["a", "b", "c", "d", "e"],
            "left_eye,right_eye,nose,left_mouth,right_mouth",
            ["left_eye", "right_eye", "nose", "left_mouth", 1],
        ],
    )
    def test_keypoint_order_rejected(self, models_dir: Path, order: Any) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["output"]["keypoint_order"] = order
        with pytest.raises(ModelManifestError, match="keypoint_order"):
            read_manifest(write_manifest(models_dir, data))

    def test_custom_keypoint_order_accepted(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        order = ["right_eye", "left_eye", "nose", "left_mouth", "right_mouth"]
        data["models"]["detector"]["output"]["keypoint_order"] = order
        manifest = read_manifest(write_manifest(models_dir, data))
        assert manifest.detector.output.keypoint_order == tuple(order)

    @pytest.mark.parametrize(
        "shape", [[1, 3, 224, 224], [2, 3, 112, 112], [1, 3, 112, 96], [1, 3, 112]]
    )
    def test_embedder_input_shape_rejected(self, models_dir: Path, shape: Any) -> None:
        data = valid_manifest_data()
        data["models"]["embedder"]["input"]["shape"] = shape
        with pytest.raises(ModelManifestError, match="models.embedder.input.shape"):
            read_manifest(write_manifest(models_dir, data))

    @pytest.mark.parametrize(
        ("key", "value", "field"),
        [
            ("layout", "NHWC", "layout"),
            ("color", "BGR", "color"),
            ("normalize", "imagenet", "normalize"),
        ],
    )
    def test_embedder_input_fields_rejected(
        self, models_dir: Path, key: str, value: Any, field: str
    ) -> None:
        data = valid_manifest_data()
        data["models"]["embedder"]["input"][key] = value
        with pytest.raises(ModelManifestError, match=f"models.embedder.input.{field}"):
            read_manifest(write_manifest(models_dir, data))

    def test_embedder_output_shape_and_dim_mismatch(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["embedder"]["output"]["embedding_dim"] = 256
        with pytest.raises(ModelManifestError, match="embedding_dim"):
            read_manifest(write_manifest(models_dir, data))

    def test_embedder_output_batch_validation(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["embedder"]["output"]["shape"] = [2, 512]
        with pytest.raises(ModelManifestError, match="batch 维必须为 1"):
            read_manifest(write_manifest(models_dir, data))

    def test_embedder_l2_normalized_must_be_bool(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["embedder"]["output"]["l2_normalized"] = "yes"
        with pytest.raises(ModelManifestError, match="l2_normalized"):
            read_manifest(write_manifest(models_dir, data))

    def test_embedder_preprocess_ref_unsupported(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["embedder"]["preprocess_ref"] = "arcface-128"
        with pytest.raises(ModelManifestError, match="preprocess_ref"):
            read_manifest(write_manifest(models_dir, data))


# --------------------------------------------------------------------------- DetectorOutputSpec


class TestDetectorOutputSpec:
    def _valid_kwargs(self) -> dict[str, Any]:
        return {
            "layout": "scrfd-kps9",
            "strides": STRIDES,
            "num_anchors": 2,
            "scores": SCORE_NAMES,
            "bboxes": BBOX_NAMES,
            "keypoints": KPS_NAMES,
        }

    def test_derived_properties_and_expected_shapes(self) -> None:
        spec = DetectorOutputSpec(**self._valid_kwargs())
        assert spec.keypoint_order == KEYPOINT_ORDER
        assert spec.names == {
            "scores": SCORE_NAMES,
            "bboxes": BBOX_NAMES,
            "keypoints": KPS_NAMES,
        }
        assert spec.all_output_names == DETECTOR_OUTPUT_NAMES
        shapes = spec.expected_output_shapes(640, 640)
        assert shapes == {
            "443": (12800, 1),
            "468": (3200, 1),
            "493": (800, 1),
            "446": (12800, 4),
            "471": (3200, 4),
            "496": (800, 4),
            "449": (12800, 10),
            "474": (3200, 10),
            "499": (800, 10),
        }
        assert list(shapes) == list(DETECTOR_OUTPUT_NAMES)

    def test_expected_output_shapes_for_rectangular_input(self) -> None:
        spec = DetectorOutputSpec(**self._valid_kwargs())
        shapes = spec.expected_output_shapes(480, 320)
        assert shapes["443"] == (4800, 1)
        assert shapes["471"] == (1200, 4)
        assert shapes["499"] == (300, 10)

    @pytest.mark.parametrize(("height", "width"), [(0, 640), (640, -1), (True, 640), (640, 640.0)])
    def test_expected_output_shapes_rejects_invalid_dimensions(
        self, height: Any, width: Any
    ) -> None:
        spec = DetectorOutputSpec(**self._valid_kwargs())
        with pytest.raises(ValueError, match="输入高宽必须为正整数"):
            spec.expected_output_shapes(height, width)

    def test_rejects_unknown_layout(self) -> None:
        kwargs = self._valid_kwargs()
        kwargs["layout"] = "unknown"
        with pytest.raises(ValueError, match="layout"):
            DetectorOutputSpec(**kwargs)

    @pytest.mark.parametrize("strides", [(8, 16), (8, 16, 64), (16, 8, 32)])
    def test_rejects_invalid_strides(self, strides: tuple[int, ...]) -> None:
        kwargs = self._valid_kwargs()
        kwargs["strides"] = strides
        with pytest.raises(ValueError, match="strides"):
            DetectorOutputSpec(**kwargs)

    @pytest.mark.parametrize("anchors", [1, 4, True])
    def test_rejects_invalid_num_anchors(self, anchors: Any) -> None:
        kwargs = self._valid_kwargs()
        kwargs["num_anchors"] = anchors
        with pytest.raises(ValueError, match="num_anchors"):
            DetectorOutputSpec(**kwargs)

    @pytest.mark.parametrize(
        ("key", "value", "match"),
        [
            ("scores", ("443", "468"), "scores 应包含 3 个输出名"),
            ("bboxes", ("446", "471", " "), "bboxes 每项应为非空字符串"),
            ("keypoints", "449,474,499", "keypoints 应为字符串序列"),
            ("keypoints", ("443", "474", "499"), "全局唯一"),
        ],
    )
    def test_rejects_invalid_output_names(
        self, key: str, value: Any, match: str
    ) -> None:
        kwargs = self._valid_kwargs()
        kwargs[key] = value
        with pytest.raises(ValueError, match=match):
            DetectorOutputSpec(**kwargs)

    @pytest.mark.parametrize(
        "order",
        [
            ("left_eye", "right_eye", "nose", "left_mouth"),
            ("left_eye", "right_eye", "nose", "left_mouth", "left_mouth"),
            ("a", "b", "c", "d", "e"),
        ],
    )
    def test_rejects_invalid_keypoint_order(self, order: tuple[str, ...]) -> None:
        kwargs = self._valid_kwargs()
        kwargs["keypoint_order"] = order
        with pytest.raises(ValueError, match="keypoint_order"):
            DetectorOutputSpec(**kwargs)


# --------------------------------------------------------------------------- verify_manifest


class _Node:
    def __init__(self, name: str, shape: list[Any]) -> None:
        self.name = name
        self.shape = shape


class FakeRuntimeSession:
    """最小 ONNX Runtime 会话替身，支持多输入/多输出元数据与自定义试跑结果。"""

    def __init__(
        self,
        *,
        input_names: tuple[str, ...],
        input_shapes: tuple[tuple[Any, ...], ...],
        output_names: tuple[str, ...],
        output_shapes: tuple[tuple[Any, ...], ...],
        run_result: Any = None,
        run_error: BaseException | None = None,
        inputs: list[Any] | None = None,
        outputs: list[Any] | None = None,
    ) -> None:
        self._input_names = input_names
        self._input_shapes = input_shapes
        self._output_names = output_names
        self._output_shapes = output_shapes
        self._run_result = run_result
        self._run_error = run_error
        self._inputs = inputs
        self._outputs = outputs
        self.run_calls: list[dict[str, Any]] = []

    def get_inputs(self) -> list[Any]:
        if self._inputs is not None:
            return self._inputs
        return [
            _Node(name, list(shape))
            for name, shape in zip(self._input_names, self._input_shapes, strict=True)
        ]

    def get_outputs(self) -> list[Any]:
        if self._outputs is not None:
            return self._outputs
        return [
            _Node(name, list(shape))
            for name, shape in zip(self._output_names, self._output_shapes, strict=True)
        ]

    def run(self, output_names: Any, feeds: dict[str, Any]) -> Any:
        self.run_calls.append(dict(feeds))
        if self._run_error is not None:
            raise self._run_error
        if self._run_result is not None:
            return self._run_result
        return expected_run_result()


def detector_session(**overrides: Any) -> FakeRuntimeSession:
    params: dict[str, Any] = {
        "input_names": (DETECTOR_INPUT_NAME,),
        "input_shapes": ((1, 3, 640, 640),),
        "output_names": DETECTOR_OUTPUT_NAMES,
        "output_shapes": expected_shapes(),
        "run_result": expected_run_result(),
    }
    params.update(overrides)
    return FakeRuntimeSession(**params)


def embedder_session(**overrides: Any) -> FakeRuntimeSession:
    params: dict[str, Any] = {
        "input_names": ("input",),
        "input_shapes": ((1, 3, 112, 112),),
        "output_names": ("output",),
        "output_shapes": ((1, 512),),
        "run_result": [np.zeros((1, 512), dtype=np.float32)],
    }
    params.update(overrides)
    return FakeRuntimeSession(**params)


class TestVerifyManifestFiles:
    def test_valid_manifest_passes(self, manifest_path: Path, models_dir: Path) -> None:
        manifest = verify_manifest(
            manifest_path,
            expected_detector_input_size=640,
            expected_embedder_input_size=112,
            available_providers_fn=lambda: [CPU],
        )
        assert manifest.detector_model_path == models_dir / DETECTOR_FILE
        assert manifest.models_dir == models_dir

    def test_valid_manifest_logs_event(
        self, manifest_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO):
            verify_manifest(manifest_path)
        records = [
            r for r in caplog.records if getattr(r, "event", None) == "manifest_verified"
        ]
        assert len(records) == 1
        record = records[0]
        assert record.levelno == logging.INFO
        assert record.runtime_verified is False  # type: ignore[attr-defined]
        assert record.embedder_version.startswith("arcface-r50:")  # type: ignore[attr-defined]
        assert record.detector_id == "scrfd-500m-640"  # type: ignore[attr-defined]

    def test_models_dir_override(self, manifest_path: Path, tmp_path: Path) -> None:
        other = tmp_path / "other-models"
        other.mkdir()
        (other / DETECTOR_FILE).write_bytes(DETECTOR_BYTES)
        (other / EMBEDDER_FILE).write_bytes(EMBEDDER_BYTES)
        manifest = verify_manifest(manifest_path, models_dir=other)
        assert manifest.models_dir == other
        assert manifest.detector_model_path == other / DETECTOR_FILE

    def test_missing_model_files(self, tmp_path: Path, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["file"] = "missing-det.onnx"
        data["models"]["embedder"]["file"] = "missing-emb.onnx"
        path = write_manifest(models_dir, data)
        with pytest.raises(ModelManifestError) as exc_info:
            verify_manifest(path)
        text = str(exc_info.value)
        assert text.startswith("模型清单校验失败：\n- ")
        assert "detector 模型文件不存在" in text
        assert "embedder 模型文件不存在" in text

    def test_size_mismatch(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["size_bytes"] = len(DETECTOR_BYTES) + 1
        path = write_manifest(models_dir, data)
        with pytest.raises(ModelManifestError, match="detector 模型文件大小不一致"):
            verify_manifest(path)

    def test_sha_mismatch(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["embedder"]["sha256"] = "0" * 64
        path = write_manifest(models_dir, data)
        with pytest.raises(ModelManifestError, match="embedder 模型文件 sha256 不一致"):
            verify_manifest(path)

    def test_expected_input_sizes_mismatch_aggregated(
        self, manifest_path: Path
    ) -> None:
        with pytest.raises(ModelManifestError) as exc_info:
            verify_manifest(
                manifest_path,
                expected_detector_input_size=320,
                expected_embedder_input_size=224,
            )
        text = str(exc_info.value)
        assert "detector 输入尺寸不一致" in text
        assert "embedder 输入尺寸不一致" in text

    def test_model_path_not_regular_file(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["file"] = "subdir"
        sub = models_dir / "subdir"
        sub.mkdir()
        with pytest.raises(ModelManifestError, match="不是普通文件"):
            verify_manifest(write_manifest(models_dir, data))


class TestVerifyManifestRuntime:
    def test_runtime_verify_success(
        self, manifest_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        det = detector_session()
        emb = embedder_session()
        calls: list[str] = []

        def factory(
            path: str, sess_options: Any, providers: Any, options: Any
        ) -> FakeRuntimeSession:
            calls.append(Path(path).name)
            return det if Path(path).name == DETECTOR_FILE else emb

        with caplog.at_level(logging.INFO):
            verify_manifest(
                manifest_path,
                verify_runtime=True,
                session_factory=factory,
                available_providers_fn=lambda: [CPU],
            )
        assert calls == [DETECTOR_FILE, EMBEDDER_FILE]
        assert len(det.run_calls) == 1
        assert set(det.run_calls[0]) == {DETECTOR_INPUT_NAME}
        blob = det.run_calls[0][DETECTOR_INPUT_NAME]
        assert blob.shape == (1, 3, 640, 640)
        assert blob.dtype == np.float32
        assert np.all(blob == 0)
        assert len(emb.run_calls) == 1
        assert emb.run_calls[0]["input"].shape == (1, 3, 112, 112)
        records = [
            r for r in caplog.records if getattr(r, "event", None) == "manifest_verified"
        ]
        assert len(records) == 1
        assert records[0].runtime_verified is True  # type: ignore[attr-defined]

    def _verify_runtime(
        self, manifest_path: Path, det_session: FakeRuntimeSession, emb_session: Any = None
    ) -> None:
        emb = emb_session if emb_session is not None else embedder_session()

        def factory(path: str, *args: Any) -> Any:
            return det_session if Path(path).name == DETECTOR_FILE else emb

        verify_manifest(
            manifest_path,
            verify_runtime=True,
            session_factory=factory,
            available_providers_fn=lambda: [CPU],
        )

    def test_runtime_input_name_mismatch(self, manifest_path: Path) -> None:
        session = detector_session(input_names=("other",))
        with pytest.raises(ModelManifestError) as exc_info:
            self._verify_runtime(manifest_path, session)
        text = str(exc_info.value)
        assert text.startswith("模型运行时校验失败：\n- ")
        assert "detector 输入名不一致" in text

    def test_runtime_input_rank_mismatch(self, manifest_path: Path) -> None:
        session = detector_session(input_shapes=((1, 3, 640),))
        with pytest.raises(ModelManifestError, match="detector 输入形状不一致"):
            self._verify_runtime(manifest_path, session)

    def test_runtime_input_shape_mismatch(self, manifest_path: Path) -> None:
        session = detector_session(input_shapes=((1, 3, 320, 320),))
        with pytest.raises(ModelManifestError, match="detector 输入形状不一致"):
            self._verify_runtime(manifest_path, session)

    def test_runtime_input_dynamic_dimensions_allowed(self, manifest_path: Path) -> None:
        session = detector_session(input_shapes=(("batch", 3, 640, 640),))
        self._verify_runtime(manifest_path, session)
        assert len(session.run_calls) == 1

    @pytest.mark.parametrize("case", ["missing", "extra", "renamed"])
    def test_runtime_output_name_mismatch(self, manifest_path: Path, case: str) -> None:
        shapes = list(expected_shapes())
        if case == "missing":
            output_names = DETECTOR_OUTPUT_NAMES[:-1]
            output_shapes = tuple(shapes[:-1])
        elif case == "extra":
            output_names = (*DETECTOR_OUTPUT_NAMES, "extra")
            output_shapes = (*shapes, (1, 1))
        else:
            output_names = ("other", *DETECTOR_OUTPUT_NAMES[1:])
            output_shapes = tuple(shapes)
        session = detector_session(output_names=output_names, output_shapes=output_shapes)
        with pytest.raises(ModelManifestError, match="detector 输出名不一致"):
            self._verify_runtime(manifest_path, session)
        assert session.run_calls == []

    @pytest.mark.parametrize(
        ("name", "shape"),
        [
            ("443", (12800,)),
            ("446", (1, 1, 12800, 4)),
        ],
    )
    def test_runtime_output_rank_invalid(
        self, manifest_path: Path, name: str, shape: tuple[int, ...]
    ) -> None:
        session = detector_session(output_shapes=expected_shapes(overrides={name: shape}))
        with pytest.raises(ModelManifestError) as exc_info:
            self._verify_runtime(manifest_path, session)
        text = str(exc_info.value)
        assert "detector 输出形状不一致" in text
        assert name in text

    def test_runtime_output_batch_dim_must_be_one(self, manifest_path: Path) -> None:
        session = detector_session(
            output_shapes=expected_shapes(overrides={"493": (2, 800, 1)})
        )
        with pytest.raises(ModelManifestError) as exc_info:
            self._verify_runtime(manifest_path, session)
        text = str(exc_info.value)
        assert "detector 输出形状不一致" in text
        assert "首维必须为 1" in text

    @pytest.mark.parametrize(
        ("name", "shape", "expected_channel"),
        [
            ("443", (12800, 4), 1),
            ("496", (800, 5), 4),
            ("449", (12800, 8), 10),
        ],
    )
    def test_runtime_output_last_channel_mismatch(
        self,
        manifest_path: Path,
        name: str,
        shape: tuple[int, ...],
        expected_channel: int,
    ) -> None:
        session = detector_session(output_shapes=expected_shapes(overrides={name: shape}))
        with pytest.raises(ModelManifestError) as exc_info:
            self._verify_runtime(manifest_path, session)
        text = str(exc_info.value)
        assert "detector 输出形状不一致" in text
        assert f"输出 {name} 末维应为 {expected_channel}" in text

    def test_runtime_accepts_leading_batch_dimension(self, manifest_path: Path) -> None:
        output_shapes = tuple((1, *shape) for shape in expected_shapes())
        session = detector_session(
            output_shapes=output_shapes,
            run_result=expected_run_result(leading_batch=True),
        )
        self._verify_runtime(manifest_path, session)
        assert len(session.run_calls) == 1

    def test_runtime_allows_dynamic_symbolic_dims(self, manifest_path: Path) -> None:
        session = detector_session(
            output_shapes=expected_shapes(
                overrides={"443": ("N", 1), "446": ("N", 4), "449": ("N", 10)}
            )
        )
        self._verify_runtime(manifest_path, session)
        assert len(session.run_calls) == 1

    @pytest.mark.parametrize(
        ("name", "shape"),
        [
            ("443", (12799, 1)),
            ("499", (800, 4)),
            ("446", (1, 100, 4)),
        ],
    )
    def test_runtime_actual_output_shape_mismatch(
        self, manifest_path: Path, name: str, shape: tuple[int, ...]
    ) -> None:
        session = detector_session(
            run_result=expected_run_result(overrides={name: shape})
        )
        with pytest.raises(ModelManifestError) as exc_info:
            self._verify_runtime(manifest_path, session)
        text = str(exc_info.value)
        assert "detector 输出维度与 manifest 不一致" in text
        assert f"输出 {name} 期望" in text

    def test_runtime_actual_output_batch_size_must_be_one(
        self, manifest_path: Path
    ) -> None:
        session = detector_session(
            run_result=expected_run_result(overrides={"443": (2, 12800, 1)})
        )
        with pytest.raises(ModelManifestError, match="detector 输出维度与 manifest 不一致"):
            self._verify_runtime(manifest_path, session)

    def test_runtime_accepts_shuffled_output_order(self, manifest_path: Path) -> None:
        order = (5, 0, 8, 3, 6, 1, 7, 4, 2)
        canonical_shapes = expected_shapes()
        canonical_outputs = expected_run_result()
        session = detector_session(
            output_names=tuple(DETECTOR_OUTPUT_NAMES[index] for index in order),
            output_shapes=tuple(canonical_shapes[index] for index in order),
            run_result=[canonical_outputs[index] for index in order],
        )
        self._verify_runtime(manifest_path, session)
        assert len(session.run_calls) == 1

    @pytest.mark.parametrize(
        ("count", "expected_name", "expected_index"),
        [(0, "443", 0), (8, "499", 8)],
    )
    def test_runtime_output_count_too_small(
        self,
        manifest_path: Path,
        count: int,
        expected_name: str,
        expected_index: int,
    ) -> None:
        session = detector_session(run_result=expected_run_result()[:count])
        with pytest.raises(ModelManifestError) as exc_info:
            self._verify_runtime(manifest_path, session)
        text = str(exc_info.value)
        assert "detector 试跑输出数量不足" in text
        assert f"期望输出索引 {expected_index}（{expected_name}）" in text
        assert f"实际 {count} 个" in text

    def test_runtime_run_failure(self, manifest_path: Path) -> None:
        session = detector_session(run_error=RuntimeError("bad input"))
        with pytest.raises(ModelManifestError, match="detector 零输入试跑失败"):
            self._verify_runtime(manifest_path, session)

    def test_runtime_session_creation_failure_aggregates_both(
        self, manifest_path: Path
    ) -> None:
        def factory(*args: Any) -> Any:
            raise RuntimeError("cannot create")

        with pytest.raises(ModelManifestError) as exc_info:
            verify_manifest(
                manifest_path,
                verify_runtime=True,
                session_factory=factory,
                available_providers_fn=lambda: [CPU],
            )
        text = str(exc_info.value)
        assert "detector 无法创建 ONNX Runtime 会话" in text
        assert "embedder 无法创建 ONNX Runtime 会话" in text

    def test_runtime_missing_io_metadata(self, manifest_path: Path) -> None:
        session = detector_session(inputs=[], outputs=[])
        with pytest.raises(ModelManifestError) as exc_info:
            self._verify_runtime(manifest_path, session)
        text = str(exc_info.value)
        assert "detector 会话未暴露输入元数据" in text
        assert "detector 会话未暴露输出元数据" in text

    def test_runtime_embedder_checked_independently(self, manifest_path: Path) -> None:
        bad_emb = embedder_session(output_shapes=((1, 256),))
        with pytest.raises(ModelManifestError, match="embedder 输出形状不一致"):
            self._verify_runtime(manifest_path, detector_session(), bad_emb)

    def test_runtime_uses_manifest_output_names(
        self, models_dir: Path
    ) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["output"]["names"] = {
            "scores": ["score_8", "score_16", "score_32"],
            "bboxes": ["bbox_8", "bbox_16", "bbox_32"],
            "keypoints": ["kps_8", "kps_16", "kps_32"],
        }
        manifest_path = write_manifest(models_dir, data)
        custom_names = (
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
        session = detector_session(
            output_names=custom_names,
            output_shapes=expected_shapes(),
            run_result=expected_run_result(),
        )
        self._verify_runtime(manifest_path, session)
        assert len(session.run_calls) == 1
