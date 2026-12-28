# 检测模型由 YOLO 切换为 InsightFace SCRFD，与 ArcFace 同套官方组合

状态：生效（2026-12-28）。本条目修订 [ADR-0002](0002-detection-and-recognition-separated.md) 中“检测使用 YOLO 人脸权重（yolov8n-face / yolo11n-face）”的选型与“否决 InsightFace 一体化方案”的表述，并触发 [ADR-0006](0006-model-weights-license.md) 的权重许可说明更新；ADR-0002 确立的“**人脸检测与身份识别分离**”原则继续有效。

## Context

- 原设计（ADR-0002 / ADR-0006）：人脸检测使用 YOLO 人脸权重（yolov8n-face / yolo11n-face），需在开发机用 `ultralytics` 自行导出 ONNX（`export` 依赖组，含 PyTorch / Ultralytics，AGPL-3.0），社区权重来源与许可不统一，且与项目仓库的 MIT 声明存在潜在冲突。
- 身份识别已使用 InsightFace 官方 ArcFace `w600k_mbf.onnx`；同一官方发行包 `buffalo_sc.zip` 提供配套训练的 SCRFD 检测权重 `det_500m.onnx`（约 2.4 MB），二者构成 InsightFace 官方组合，来源、版本与预处理口径可追溯。
- 工程约束不变：全部模型 ONNX、运行时只依赖 ONNX Runtime（ADR-0001）；端口 `FaceDetector.detect(image) -> Sequence[FaceDetection]`、五点关键点、对齐、质量门控、ByteTrack 跟踪、开放集比对与通行决策流程（ADR-0002 / ADR-0005）均不改动。

## Decision

1. **检测模型改为 InsightFace SCRFD `det_500m.onnx`**：来自 `buffalo_sc.zip`（`https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip`），本地 `models/det_500m.onnx`，size `2524817`，sha256 `5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a`；与特征模型 `w600k_mbf.onnx` 组成官方配套的 SCRFD + ArcFace 组合。删除 YOLO 检测器实现（`yolo_face_detector.py`）及 ultralytics 导出工具链与 `export` 依赖组，新增 `src/face_access/infrastructure/vision/scrfd_detector.py`（`ScrfdFaceDetector`）。
2. **保留“检测与识别分离”原则**：检测端口仍只产出 `FaceDetection(bbox, score, landmarks 五点, source="scrfd")`；对齐、质量校验、ArcFace 特征提取、开放集比对、跟踪与通行决策仍由本项目应用层编排与可测试端口实现，不引入 InsightFace 运行时库作为黑盒流水线（ADR-0002 的核心结论不变，仅更换检测后端与权重来源）。
3. **项目与仓库名改为 `face-access`**（`pyproject.toml` 项目名、描述改为 SCRFD + ArcFace，去掉 yolo keyword）；GitHub 仓库已由 `ZTxxxx42/yolo-face-access` 更名为 `ZTxxxx42/face-access`（`https://github.com/ZTxxxx42/face-access`），旧 URL 由 GitHub 自动重定向，文档中的仓库引用统一更新为新名称。
4. **模型清单升级为 schema v2**，检测器预处理、九输出解码与默认参数按下述规格固化（`normative`：以 `.handoff/scrfd-refactor-contract.md` 与实现为准，本文记录决策与不变式）。

### 模型清单 schema v2（`models/manifest*.json`）

顶层仍为 `{"schema_version": 2, "models": {"detector": {...}, "embedder": {...}}}`；`embedder` 字段不变。

- **版本号**：`schema_version` 由 `1` 升为 `2`。旧 v1（`yolov8-face-kpt20` 布局）清单在加载时被明确拒绝（`ValueError` / 清晰中文错误），提示按 `docs/MODEL_WEIGHTS.md` 重新生成。
- **detector 输入规格**：`{"name": "input.1", "shape": [1, 3, 640, 640], "layout": "NCHW", "color": "RGB", "normalize": "minus127.5_div128"}`；移除 v1 的 `scale` 与 `letterbox_pad_value`。ORT 对 `det_500m.onnx` 的声明为动态 H/W（`[1, 3, '?', '?']`），清单以 `input_size` 正方形尺寸声明，推理按配置尺寸动态使用输入。
- **detector 输出规格**：`layout: "scrfd-kps9"`，`strides: [8, 16, 32]`，`num_anchors: 2`，`names` 含 `scores` / `bboxes` / `keypoints` 各 3 个输出名（实测默认名：scores `443/468/493`、bboxes `446/471/496`、keypoints `449/474/499`；全部 2 维、无 batch 维），`keypoint_order` 为 5 个规范名排列（`["left_eye", "right_eye", "nose", "left_mouth", "right_mouth"]`，即图像视角顺序）。
- **校验规则**：输入 `shape` 4 维、batch=1、channels=3、H==W>0，`layout` 仅 `NCHW`，`color` 仅 `RGB`，`normalize` 仅 `minus127.5_div128`；输出 `layout` 仅 `scrfd-kps9`、`strides == (8, 16, 32)`、`num_anchors == 2`、三组各 3 个非空且全局唯一的输出名、`keypoint_order` 为 5 个规范名排列。派生期望形状：对每个 stride `s`，`n = (input_h // s) * (input_w // s) * num_anchors`，score `(n, 1)`、bbox `(n, 4)`、keypoint `(n, 10)`（640×640 时分别为 12800 / 3200 / 800）。
- **运行时校验（`verify_models.py --runtime`）**：detector 输入名匹配、rank 4、batch=1 / channels=3（动态符号维允许）；9 个输出名集合与 ORT 声明的输出名集合完全一致；每个输出 rank 2 或 3（3 维首维必须为 1）、最后一维分别为 1 / 4 / 10；**不比对 N**（ORT 元数据声明的 N 是 640 输入下的固定值，动态分辨率时实际 N 随输入变化）。
- **零输入试跑**：用 `[1, 3, input_h, input_w]` 零输入实际运行，校验 9 个输出实际形状等于派生期望形状（允许前导 batch=1 的 3 维形式）。
- **入库模板 `models/manifest.example.json`** 仅放占位值（`sha256: "<待填写>"`、`size_bytes: 0`、输出名占位 `score_8/score_16/score_32` 等、`source_url` / `license_note` 占位）；真实 `models/manifest.json` 不入库。

### 检测推理规格（对齐 InsightFace `model_zoo/scrfd.py` master）

- **预处理** `preprocess_scrfd(image, input_size)`：输入 uint8、H×W×3、非零尺寸；等比缩放 + 零填充（**不是** v1 的 114 灰边 letterbox，也不拉伸）：`im_ratio = h / w`、`model_ratio = input_h / input_w`，`im_ratio > model_ratio` 时 `new_h = input_h`、`new_w = max(1, int(new_h / im_ratio))`，否则 `new_w = input_w`、`new_h = max(1, int(new_w * im_ratio))`；`det_scale = new_h / h`；`cv2.resize` 后放入 `input_h×input_w×3` 全 0 uint8 画布左上角（右下为 0 填充）；BGR→RGB，`(x - 127.5) / 128.0`，float32，NCHW，加 batch → `[1, 3, H, W]`；返回 `(blob, ResizeInfo)`（含 `scale`、`new_width`、`new_height`、`input_width`、`input_height`、`orig_width`、`orig_height`）。
- **解码** `decode_scrfd`：3 个 stride `(8, 16, 32)`、每个 stride `num_anchors = 2`；9 个输出允许 `[N, C]` 或 `[1, N, C]`，校验 `N == (input_h // stride) * (input_w // stride) * num_anchors` 且 `C` 分别为 1 / 4 / 10，不符抛 `ValueError`；anchor 中心与 InsightFace 一致（`np.mgrid[:height, :width][::-1]` 行主序 × stride，每个中心交错重复 2 次）；`bbox_preds = raw * stride`，`distance2bbox`：`x1 = ax - d0, y1 = ay - d1, x2 = ax + d2, y2 = ay + d3`；`kps_preds = raw * stride`（10 通道 = 5 点 x,y），`distance2kps`：`px = ax + d[:, i], py = ay + d[:, i+1]`（`i` 取 0,2,4,6,8），reshape `(-1, 5, 2)`；分数阈值 `scores >= conf_threshold`（score 直接作为置信度，无 objectness / 类别 sigmoid），合并 3 个 stride；bbox 与 kps 均除以 `det_scale` 还原原图坐标，不额外裁剪；`np.argsort(-scores, kind="stable")` 稳定降序后贪心 NMS（复用 `nms_indices`，IoU 阈值 `nms_iou`；框面积与交集均按 InsightFace 官方含端点口径 `(x2-x1+1)*(y2-y1+1)` 计算，`IoU <= iou_threshold` 保留），NMS 后按分数取前 `max_detections`。
- **默认参数**：`input_size = 640`、`conf_threshold = 0.5`、`nms_iou = 0.4`（与 InsightFace `nms_thresh = 0.4` 一致；原 YOLO 默认 `0.45` 已改）、`max_detections = 20`。`nms_indices` 的框面积与交集计算对齐 InsightFace 官方含端点口径 `(x2-x1+1)*(y2-y1+1)`，`IoU <= iou_threshold` 保留。`DetectorConfig` 字段不变。
- **输出到领域**：`FaceDetection(bbox=(x1, y1, x2, y2), score, landmarks=((x, y) × 5)，按 keypoint_order，source="scrfd")`，坐标均为原图像素；`FakeFaceDetector` 默认 `source` 同步为 `"scrfd"`。
- **检测器构造**：`ScrfdFaceDetector(model, *, input_size=640, conf_threshold=0.5, nms_iou=0.4, max_detections=20, source="scrfd", input_name=None, score_outputs=("443","468","493"), bbox_outputs=("446","471","496"), keypoint_outputs=("449","474","499"), keypoint_order=CANONICAL_KEYPOINT_ORDER, logger=None)`；构造时校验三组输出名各 3 个且全局唯一、均在 `model.output_names` 中，`keypoint_order` 为 5 个规范名排列，`input_name` 默认取 `model.input_names[0]` 或显式存在；`OnnxModel.run(feeds)` 返回全部输出（按模型图顺序），detector 依 `model.output_names` 建立名字→下标映射取 9 个输出；`warmup(repeats=3)` 用零输入 blob 调用 `model.run`。

## Compatibility

- **旧 v1（YOLO）清单**：必须按 `docs/MODEL_WEIGHTS.md` 重新生成 `models/manifest.json`（schema v2，指向 `det_500m.onnx`）；未更新时推理服务启动校验即拒绝，不带着错误清单运行。
- **数据库与底库**：无数据库迁移；`embedder_version = "{embedder.id}:{sha256[:12]}"` 只取决于特征模型，`w600k_mbf.onnx` 及其清单字段不变，因此**已注册的人脸模板无需重新注册**，底库直接可用。
- **健康检查与日志元数据**：`models.detector` 的 `id` 变为 `scrfd-500m-640`（示例清单），`source` 变为 `"scrfd"`；接口形态不变。
- **配置**：`DetectorConfig` 字段不变；已有 `config.yaml` 若显式写了 `nms_iou: 0.45` 仍可运行，建议改为 `0.4` 以与官方一致。
- **依赖与命名**：移除 `export` 依赖组（torch / ultralytics 不再需要）；`pyproject.toml` 项目名改为 `face-access`，`uv.lock` 保持一致；运行时依赖仍只含 ONNX Runtime 等（ADR-0001）。
- **评测与文档**：离线评测复用同一运行时检测链路，数据结构不变；`docs/EVALUATION.md` 已在 SCRFD + ArcFace 下完成重测（2026-12-28：LFW `runtime` 准确率 0.9574 / EER 0.0058，开放集 `runtime` Rank-1 0.9989，GPU benchmark 合计 16.72 ms/张），检测器切换前（YOLO）的数值保留为历史记录并明确标注；`docs/MODEL_WEIGHTS.md` 的权重清单与实测数据已同步更新。SCRFD + GPU 端到端功能验证已由 2026-12-28 实测补充（USB 摄像头 + file 源合成视频，覆盖 multipart 上传注册与除 `liveness_failed` 外全部原因码，见 `docs/EVALUATION.md` 5.5 节）；真机 RTSP/IPC 摄像头、真实 Linux 目标机与域内样本阈值校准仍由 issue #13 跟踪。

## Considered Options

- **保留 YOLO 人脸权重（yolov8n-face / yolo11n-face）**：检测能力可用，但需维护 ultralytics 导出工具链与 `export` 依赖（PyTorch，AGPL-3.0），社区权重来源/许可不统一，且与 ArcFace 特征模型不是同一训练体系；AGPL 与仓库 MIT 声明的潜在冲突持续存在。否决。
- **改用 InsightFace 一体化运行时（buffalo_sc 完整 pipeline）**：最省事，但流水线成为黑盒，无法保留本项目独立的质量门控、ByteTrack 跟踪、通行决策与可测试端口（ADR-0002 原结论仍成立）。否决；仅借用其官方权重，按公开的 SCRFD 推理规范自行实现预处理/解码。
- **改用其他开源人脸检测模型（RetinaFace / yolov5-face 等）**：同样面临导出工具链或额外运行时依赖，且缺乏与现有 ArcFace 特征模型同套官方配对的来源可追溯性。否决。
- **为兼容 v1 保留双布局（YOLO + SCRFD）解析分支**：增加分支与测试负担；旧权重本就未入库、v1 清单仅存在于过渡期，直接升 schema v2 并明确拒绝更简单、更不易误用。否决。

## Consequences

- 正面：检测与特征为同一官方组合（InsightFace `buffalo_sc`），来源/版本/预处理口径统一可追溯；免去 PyTorch/Ultralytics 导出工具链与 AGPL 依赖；`det_500m.onnx` 仅约 2.4 MB，九输出按 stride 分层，解码与 NMS 计算量可控。
- 代价：检测器实现与解码逻辑完全重写并新增/重写单测；清单 schema 为破坏性升级（v1 被拒绝），所有部署需重新生成 `manifest.json`；`docs/MODEL_WEIGHTS.md`、实测耗时与评测记录需按新检测器复核。
- 许可：权重许可风险由“AGPL-3.0 导出权重”转为“InsightFace 官方预训练权重可能标注仅限非商业研究”，详见 [ADR-0006](0006-model-weights-license.md)；仓库代码保持 MIT。
- 后续：若需再次替换检测器，只需实现 `FaceDetector` 端口并扩展清单布局校验，应用层、底库与数据库不受影响。
