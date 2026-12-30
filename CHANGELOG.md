# 变更记录（Changelog）

本文件记录 **SCRFD + ArcFace 门禁人脸识别系统（face-access）** 的所有重要变更。

> 项目早期名称为“YOLO 门禁人脸识别系统（yolo-face-access）”，检测模型为 YOLO，GitHub 仓库亦曾用名 `yolo-face-access`（2026-12-28 更名为 `face-access`）；`[1.0.0]` 及 `[2.0.0]` 中本次变更之前的条目均按当时事实保留原样，对应评测数据基于旧 YOLO 检测模型。

格式基于 [Keep a Changelog 1.1.0](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

## [2.1.0] - 2026-12-30

### Added

- **手动删除通行记录（单条与批量）**：后端新增 `DELETE /api/events/{event_id}`（204）与 `POST /api/events/batch-delete`（单次上限 200 条，返回 `{"deleted": N}`），保持同源 CSRF 校验并在删除数据库记录后自动清理对应的本地抓拍图片；前端通行记录页支持单行删除、勾选批量删除与详情弹窗内删除（均含二次确认并自动校准分页）。
- **Windows 本地一键启动脚本**（`scripts/start.ps1`）：一行命令按顺序启动 Web 管理服务与推理服务（先等待 Web `/api/healthz` 就绪，再启动推理并等待 `/internal/health` 就绪与摄像头进入 `streaming`）；自动前置 CUDA 运行库目录到 `PATH`、用环境变量覆盖高位端口（默认 Web `18000` / 推理 `18100`，`internal_base_url` 同步），首次启动且未提供口令时自动生成随机初始管理员口令（已初始化则忽略），启动前执行 `--check-config` 自检，日志写入 `%TEMP%\face-access-run\`，支持 `-Status` / `-Stop` / `-Restart` 及 `-WebPort` / `-InferencePort` / `-Config` / `-InitialPassword` / `-TimeoutSeconds` 参数；`README.md` 新增“本地开发一键启动（Windows）”说明。

### Changed

- **管理后台交互与体验优化**：
  - 通行记录页新增快捷筛选条（今天 / 近 24 小时 / 近 7 天 / 仅陌生人 / 仅拒绝）、可选 10 秒自动刷新开关（弹窗打开、勾选批量操作或页面隐藏时自动暂停），以及已注册人员姓名直达人员详情页链接；
  - 实时预览页右侧新增“最近通行动态”实时列表（5 秒轮询，点击可打开详情弹窗并支持直接删除），将静态连接参数折叠至可展开区域，并在视频舞台底部栏新增全屏切换按钮；
  - 人员详情页顶部操作区新增“通行记录”快捷入口（直达按该人员筛选的通行记录页）；
  - 侧边栏布局取消固定 `1024px` 最小宽度限制，在 `<= 960px` 窄屏/分屏下自动切换为紧凑图标侧栏。

### Fixed

- **推理服务 CUDA 闲置失效**：当检测/特征模型使用 `CUDAExecutionProvider` 时，推理服务新增后台保活线程（`inference-keepalive`），每 `model_keepalive_interval_seconds`（默认 10 秒）在 `inference_lock` 下执行一次最小 warmup，避免摄像头初始化阻塞或长时间无人通行等空闲场景下 GPU 驱动回收 CUDA 上下文，导致后续每帧推理持续报 `CUDA failure 999` / `cuDNN failure 4000` 且流水线进入 `degraded`；纯 CPU 模型不启用，保活异常仅记 `model_keepalive_failed` 告警不中断服务。

## [2.0.0] - 2026-12-29

检测模型由 YOLO 切换为 InsightFace SCRFD（`det_500m.onnx` + `w600k_mbf.onnx` 官方配对），模型清单升至 schema v2，项目与仓库统一更名为 `face-access`；新增离线识别评测脚本与完整 SCRFD + ArcFace 离线/GPU 端到端实测记录，并补齐非技术演示指南与反向代理 HTTPS 部署指引。

### Added

- **离线人脸识别评测脚本**（`scripts/evaluate_recognition.py`）：三种模式——`lfw-verify`（LFW 1:1 验证，含 10 折交叉验证与 EER）、`open-set`（开放集 1:N，确定性切分与可复现 `split_hash`，同一查询集对照运行时质量门控与跳过门控两口径，输出 TAR / FRR / FAR / 误识别率 / Rank-1、分数分布、阈值扫描表与误接受优先的推荐阈值）、`benchmark`（CPU / GPU 性能基准）；检测、对齐与特征提取复用运行时链路，只读本地数据集目录，支持 `--json-out` 与 `--split-out`；新增 50 个单元测试（`tests/unit/test_evaluate_recognition_script.py`）。
- **离线评测记录**（`docs/EVALUATION.md`）：评测环境与模型版本、LFW 数据集来源与许可、三种模式口径与指标定义、可复现命令、LFW 1:1（质量门控开/关）、开放集 1:N（每身份注册 1 张 / 3 张，两口径对照）、CPU / GPU（RTX 4060）性能基准结果，以及本机 USB 摄像头端到端功能验证（CPU 路径，5.4 节）、解读与局限。
- **SCRFD + ArcFace 离线评测重测**（2026-12-28，Windows 11 + RTX 4060 Laptop 8 GB + `onnxruntime-gpu` 1.32.0，`CUDAExecutionProvider` 实测生效未回退；结果输出到仓库外 `eval-out-scrfd/`）：`docs/EVALUATION.md` 第 5 章改用新数据——LFW 1:1 关闭质量门控准确率 0.9368、EER 0.0426、10 折交叉验证 pooled 0.9742，开启质量门控准确率 0.9574、EER 0.0058、pooled 0.9951；开放集 1:N 开启质量门控 Rank-1 0.9989（每身份注册 1 张 / 3 张），跳过质量门控的 pure 口径 0.9637 / 0.9537；benchmark CPU 合计 62.57 ms/张（15.98 fps）、GPU 合计 16.72 ms/张（59.8 fps，加速约 3.7 倍）。同时清理文档中检测器切换期的待复测标记；旧 YOLO 检测期数据（含 5.4 节 USB 端到端功能验证）保留并明确标注为历史记录、本次未重跑，5.4 节末尾补充 SCRFD 单帧探针说明（低质量样本最高检测分 0.3454 < `conf_threshold=0.5`，属质量门控预期行为）。
- **SCRFD + ArcFace + GPU 端到端功能验证**（2026-12-28，本地 2026-12-29 06:49–06:53；Windows 11 + RTX 4060 Laptop 8 GB + `onnxruntime-gpu` 1.32.0 + CUDA 13 / cuDNN 9 运行库）：真实 Web + 推理双进程（临时端口 18000 / 18100）下，`model_loaded` 与 `/internal/health` 均确认两个模型 `providers=["CUDAExecutionProvider","CPUExecutionProvider"]`、`dropped_providers=[]`；USB 摄像头（1280×720，`fps_est≈15.3~15.4`，`reconnects_total=0`）自动抓拍落库 1 条 `denied/stranger` 事件；Web multipart 上传 LFW 图片成功注册返回 201（`similarity_to_self=1.0`、`embedder_version="arcface-w600k-mbf-512:9cc6e4a75f0e"`、`gallery_reloaded=true`，共 7 次上传均 201）；无人时抓拍注册返回 422 `no_face`；file 源合成视频（1280×720 / 15 fps / 4 s 循环）经真实推理与 Web API 依次产出 `allowed`、`person_disabled`、`permission_not_yet_valid`、`permission_expired`、`out_of_schedule`、`multiple_faces`（2 条事件）、`stranger`、`ambiguous_match` 事件且 `snapshot_status=stored`，覆盖除 `liveness_failed`（第一版不做活体检测，ADR-0003）外全部原因码；合成视频整帧 `avg_frame≈23~27 ms`、`avg_detect≈15.6~18.2 ms`，USB 整帧 `avg_detect≈58.6~61.7 ms`。受控同图/近同图相似度 0.9525~0.9766、陌生人 0.159~0.1741，仅用于验证链路，不替代域内样本校准；临时脚本、临时数据库与抓拍图位于 `.handoff/e2e-live/`，跑完已删除不入库；记录见 `docs/EVALUATION.md` 5.5 节。
- **GPU 路径实测**（旧 YOLO 检测期历史记录）：Windows 11 + NVIDIA GeForce RTX 4060 Laptop GPU（8 GB）+ `onnxruntime-gpu` 1.32.0（CUDA 13.0 / cuDNN 9 构建）实测启用 `CUDAExecutionProvider`，`benchmark` 合计耗时约 12.6 ms/张（CPU 约 119.5 ms/张，约 9.5 倍加速）；安装与验证步骤见 `docs/MODEL_WEIGHTS.md` 7.1.1 节。SCRFD + ArcFace 下的最新重测见上方“SCRFD + ArcFace 离线评测重测”条目。
- **本机端到端功能验证（USB 摄像头，CPU 路径）**（旧 YOLO 检测期历史记录，本次未重跑）：Windows 11 + 内置 USB 摄像头（1280×720）下，Web 管理服务与推理服务双进程完成登录改密、摄像头取流、抓拍注册、`allowed`、停用后 `denied/person_disabled`、恢复启用的完整链路，SQLite、媒体文件与 `/api/events` 逐项一致；实测同一人相似度在 0.4094~0.9529 间波动，`0.45` 阈值存在误拒风险，640×480 画面人脸不足 80 px 会被质量门控拒绝；记录见 `docs/EVALUATION.md` 5.4 节。
- **业务流程演示指南（`docs/DEMO_GUIDE.md`，非技术人员版）**：面向非技术演示者，覆盖演示前准备（含系统就绪判据：推理服务在线、帧源采集中、底库已同步）与业务主线速览，以及登录与首次改密、陌生人拒绝、新建人员、摄像头抓拍注册（含人脸质量校验）、本人通行、停用/启用、通行记录查询与导出 CSV 的分幕脚本（含“多人同框”“非通行时段”可选环节），并附常见问题、演示后恢复现场与术语对照；`README.md` 文档索引同步收录。

### Changed

- **破坏性变更：检测模型由 YOLO 切换为 InsightFace SCRFD**（`det_500m.onnx`，来自官方 `buffalo_sc.zip`，与现有 ArcFace `w600k_mbf.onnx` 为官方配对组合）。检测器由 `YoloFaceDetector`（单输出 `yolov8-face-kpt20`）改为 `ScrfdFaceDetector`（9 输出 `scrfd-kps9`：`scores` `443/468/493`、`bboxes` `446/471/496`、`keypoints` `449/474/499`，`strides=[8,16,32]`、`num_anchors=2`）；预处理改为等比缩放 + 右下零填充、`(x-127.5)/128` 归一化（不再使用 114 灰边 letterbox）；分值直接作为置信度；贪心 NMS 默认 `models.detector.nms_iou` 由 `0.45` 调整为 `0.4`（与 InsightFace `nms_thresh=0.4` 一致）。检测端口 `FaceDetector.detect(image) -> Sequence[FaceDetection]` 与后续跟踪、质量门控、5 点对齐、ArcFace 特征、底库匹配流程保持不变，`FaceDetection.source` 默认值由 `"yolo"` 改为 `"scrfd"`。
- **破坏性变更：模型清单升至 schema v2**（`models/manifest*.json` 的 `schema_version: 2`）。`detector.input` 移除 `scale` 与 `letterbox_pad_value`，改为 `normalize: "minus127.5_div128"`；`detector.output` 改为 9 输出描述（`layout: "scrfd-kps9"`、`strides`、`num_anchors`、`names`、`keypoint_order`）。旧 v1 / YOLO 清单会被明确拒绝（错误信息提示按 `docs/MODEL_WEIGHTS.md` 重新生成）。`--runtime` 校验与零输入试跑改为核对 9 个输出名集合及按 `strides`/`num_anchors` 派生的期望形状；`max_detections` 等配置项不变。升级步骤：删除旧 YOLO 权重（`yolov8n-face.onnx`、`yolo11n-face.onnx` 等），放置 `models/det_500m.onnx`，按 [docs/MODEL_WEIGHTS.md](docs/MODEL_WEIGHTS.md) 重写 `models/manifest.json`（`det_500m.onnx` 的 sha256 为 `5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a`，size `2524817`），再运行 `uv run python scripts/verify_models.py --runtime`。
- **项目元数据与包名调整为 `face-access`**：`pyproject.toml` 项目名由 `yolo-face-access` 改为 `face-access`，description 与关键词同步改为 SCRFD + ArcFace 表述；显示名称统一为“SCRFD + ArcFace 门禁人脸识别系统（face-access）”（部署相关文件与 CI 注释使用“边缘门禁人脸识别系统（face-access）”）。GitHub 仓库同步由 `ZTxxxx42/yolo-face-access` 更名为 `ZTxxxx42/face-access`（`https://github.com/ZTxxxx42/face-access`），文档中的仓库与 issue 链接统一更新为新地址（旧地址由 GitHub 自动重定向）。
- 文档全面同步 SCRFD + ArcFace：新增 ADR-0007（检测模型选型由 YOLO 改为 SCRFD，修订 ADR-0002 相关部分），ADR-0006 更新为 InsightFace `buffalo_sc` 权重许可说明；`docs/DESIGN.md`、`docs/diagrams/02-recognition-pipeline-flow.drawio`、`docs/MODEL_WEIGHTS.md`（新增 `det_500m.onnx` 获取来源、真实 sha256/size、schema v2 字段与示例、9 输出签名、校验排障与旧 YOLO 权重迁移提示）、`docs/EVALUATION.md`（权重表改为 SCRFD；切换期先保留历史评测并标注待复测，随后已由上述 SCRFD + ArcFace 重测结果替换）、`README.md`、`CLAUDE.md`、`CONTRIBUTING.md`、`deploy/face-access.env.example`、`.github/workflows/ci.yml` 注释同步更新。
- **NMS 面积与交集计算对齐 InsightFace 官方含端点口径**：`nms_indices`（SCRFD 解码后处理共用）计算框面积与交集时由 `(x2-x1)*(y2-y1)` 改为 `(x2-x1+1)*(y2-y1+1)`，与 InsightFace 官方实现一致；仍按分数降序贪心抑制、`IoU <= iou_threshold` 保留，默认 `models.detector.nms_iou=0.4` 不变。`docs/DESIGN.md`、`docs/MODEL_WEIGHTS.md`、`docs/EVALUATION.md` 与 `docs/adr/0007-scrfd-arcface-detection.md` 的后处理说明同步补充该口径。
- 文档全面清除检测器切换期的复测占位标记并同步实测结论：`README.md`、`docs/DEMO_GUIDE.md`、`docs/EVALUATION.md`、`docs/MODEL_WEIGHTS.md`、`docs/DESIGN.md` 的评测摘要与演示问答改为 SCRFD + ArcFace 新数据或明确标注为旧 YOLO 历史记录；`docs/DEMO_GUIDE.md` 补充低质量样本（暗光、低头、眼镜）检测置信度低于默认阈值的提示。
- `docs/DESIGN.md` 5.10 节由“阈值校准流程”更新为“离线评测与阈值校准流程”，接入 `scripts/evaluate_recognition.py` 三种模式、推荐阈值规则与门禁样本校准步骤；`docs/DESIGN.md` 仓库结构、5.1 节默认阈值说明与 `README.md` 中的同类描述同步更新。
- `README.md` 增加“评测与性能基准”入口与 `docs/EVALUATION.md` 文档索引；GPU 组配置与已知边界说明按实测行为修正；开发状态中 GPU 路径实测移出待真机验证项，补充本机 USB 摄像头端到端验证（CPU 路径），待真机验证项增加 GPU 端到端验证；已知边界补充 `0.45` 阈值在 USB 摄像头实测下的误拒风险。
- `docs/MODEL_WEIGHTS.md` 6.5 节与第 7 章补充 GPU（RTX 4060）实测记录、CUDA 13 / cuDNN 9 运行库安装与 `PATH` 前置步骤，以及缺失 cuDNN 时的真实行为。
- `CLAUDE.md` 补充离线评测命令与 Windows GPU 环境提示。
- `CLAUDE.md` 补充许可与阈值占位说明、`--extra hungarian` 可选依赖、前端单个测试命令、`file` 帧源循环重置跟踪说明，并同步 CUDA 运行库目录已持久化到用户 `PATH` 及 Windows 排除端口段导致 `8000` 绑定失败时的临时换端口提示。
- 文档同步 SCRFD + GPU 端到端实测结果与 CUDA 运行库 `PATH` 持久化说明：`docs/EVALUATION.md` 新增 5.5 节（环境、端口保留说明、providers 核对、USB 路径、multipart 上传注册成功与 422 `no_face`、file 源 8 场景原因码表、耗时与局限），同步 1.1 节、5.4 节末尾、6.3 节未验证项与第 7 章结论/待办；`README.md` 顶部说明、已知边界、开发状态与 GPU 组配置；`docs/MODEL_WEIGHTS.md` 6.5 节端到端状态、7.1 节 `PATH` 步骤与 7.2 节 Linux 待验证说明；`docs/DEMO_GUIDE.md` 4.2 节与 6.2 节引用；`docs/adr/0007-scrfd-arcface-detection.md` 的验证状态说明。
- 校正文档与实现不一致之处并补充反向代理部署指引：`README.md`「部署与运维」新增第 5 节“反向代理与 HTTPS（可选）”（收紧监听地址、启用 `web.session.secure`、nginx 透传 `Host`/`X-Forwarded-For`/`X-Forwarded-Proto`、跨机反代须设置 `FORWARDED_ALLOW_IPS` 的代理头信任边界）；`CLAUDE.md`、`CONTRIBUTING.md`、`docs/DESIGN.md` 移除不存在的 `tests/e2e/` 与 `tests/fixtures/` 表述，改为实际测试结构（`tests/integration/test_web_*.py` Web API 链路、夹具位于 `tests/conftest.py` 与 `tests/integration/web_helpers.py`、样例图由 OpenCV 程序化生成）；`docs/DESIGN.md` 9.5 节如实说明 Argon2id 使用库默认参数、暂未实现旧哈希参数自动重算。

### Removed

- 移除 `export` extra（PyTorch / Ultralytics 仅用于开发期导出 ONNX 权重，SCRFD `det_500m.onnx` 由 InsightFace 官方直接提供，运行时与开发均不再需要）。
- 移除 YOLO 检测器实现（`YoloFaceDetector`）及 YOLO 相关常量（`yolov8-face-kpt20` / `yolov5-face-kpt16` 输出布局、`LETTERBOX_PAD_VALUE` 等）；旧 YOLO 权重（`yolo*.onnx`）不再受支持。

### Fixed

- 修复人员详情页（`/persons/:id`）打开后一直停在骨架屏的问题：`PersonDetailView.vue` 的 `watch(..., { immediate: true })` 在 `regError` / `regResult` 声明前同步执行，触发暂时性死区 `ReferenceError` 导致组件初始化失败；已调整声明顺序，并补充人员详情页 Playwright 端到端用例（覆盖从列表进入、刷新、人脸模板与缩略图渲染，以及同类初始化错误检测）。
- 修正文档中 GPU 启用行为的描述：缺失 cuDNN 等运行库时不会静默回退 CPU，而是 CUDA 会话创建成功、首次推理失败并转为 `ModelLoadError` 使推理服务启动失败；仅配置的 EP 均不可用或会话创建阶段失败时才回退 CPU。
- 修正 `lfw-verify` 10 折交叉验证分折未按 `pairs.txt` 每折连续分块（每折 300 对同人 + 300 对异人）划分的问题：初版公式使第 1~9 折仅含单一类别、第 10 折吞掉大部分配对；已改为与 LFW 官方 View 2 分组一致的分折 `(index // (2 * per_fold)) % fold_count + 1`，补回归单测（单元测试 46 → 50 个，含审查修正的异常兜底与 N/A 展示用例），重跑后更新 `docs/EVALUATION.md` 5.2 节交叉验证数字（配置阈值下的准确率、EER 与阈值扫描表不变）。

## [1.0.0] - 2026-12-22

首个正式版本，覆盖里程碑 M0 ~ M7 的软件部分；真实 RTSP/IPC 摄像头联调、RTX 4060 GPU 路径实测、真实门禁样本阈值校准与真实 Linux 目标机 systemd 启动验证等真机项由 [issue #13](https://github.com/ZTxxxx42/face-access/issues/13) 跟踪。

### Added

- **系统设计文档 v1.0**（`docs/DESIGN.md`）：完成需求追问与设计确认，覆盖目标与非目标、系统架构、核心数据流、领域模型与数据库设计、关键规则与边界用例、接口清单、配置项、模型资产、非功能设计、测试策略与里程碑 M0 ~ M7。
- **领域术语表**（`GLOSSARY.md`）：统一规范术语及应避免的同义词，覆盖人脸检测、人脸识别、人脸底库、人脸模板、通行权限、通行决策、通行事件、抓拍图、跟踪轨迹、冷却时间、推理服务、Web 管理服务等。
- **架构决策记录 ADR-0001 ~ ADR-0006**（`docs/adr/`）：
  - ADR-0001：推理统一走 ONNX Runtime，目标边缘平台保持可移植
  - ADR-0002：人脸检测与身份识别分离：YOLO 检测 + 独立 ArcFace 特征模型
  - ADR-0003：第一版不做活体检测与硬件开门控制，仅预留接口
  - ADR-0004：运行时拆为推理服务与 Web 管理服务两个进程
  - ADR-0005：目标跟踪以纯 NumPy 实现 ByteTrack 核心算法
  - ADR-0006：模型权重不入库，仓库代码 MIT，接受候选权重的许可边界
- **架构图表 draw.io 源文件**（`docs/diagrams/`）：系统架构图、识别流水线流程图、人脸注册流程图、端到端时序图、数据保留清理流程图、ER 图，共 6 张，与设计文档 Mermaid 预览一一对应。
- **仓库初始骨架**：MIT 许可证（`LICENSE`）、项目说明（`README.md`）、`.gitignore`（忽略本地配置、密钥、数据目录、模型权重与前端构建产物）、协作指南（`CONTRIBUTING.md`）。
- **M0 工程骨架**：
  - `pyproject.toml` + `uv.lock` + `.python-version`（Python 3.14）；互斥 extra `cpu` / `gpu`，可选 `hungarian` / `export`，dev 依赖组（pytest、ruff、import-linter、mypy）。
  - 配置加载与校验（`infrastructure/config.py`）：YAML + `FACE_ACCESS__` 环境变量覆盖、逐项中文错误、路径解析、脱敏摘要；`config/config.example.yaml` 全量模板。
  - 结构化日志（`infrastructure/logging_setup.py`）：JSON / 文本格式、轮转文件、日志脱敏。
  - 入口 `python -m face_access.web|inference --check-config`。
  - Alembic 初始空迁移（`0001_initial`），`migrations/env.py` 从应用配置读取数据库路径。
  - `models/manifest.example.json` 模型清单模板。
  - import-linter 7 条分层依赖契约、pytest/ruff/mypy 配置与 106 个单元测试。
  - GitHub Actions CI（ruff、lint-imports、pytest）与 `deploy/` systemd unit / 环境变量示例。
- **M1 领域核心与跟踪**：
  - 领域层 `domain/`（纯逻辑、无 I/O、时钟注入）：人员实体、通行权限（有效期 + 按星期时段 + 跨午夜 + 时区）、开放集 1:N 匹配、通行决策与原因码优先级、去重（轨迹标志 + 冷却表）、人脸质量校验、保留期截止计算。
  - 纯 NumPy ByteTrack 跟踪器（`infrastructure/tracking/`）：8 维卡尔曼滤波、IoU 贪心/可选匈牙利匹配、高分低分两阶段匹配、轨迹确认与丢失缓冲。
  - `scripts/demo_decision.py` 通行决策演示脚本；领域与跟踪单元测试 227 项。
- **M2 存储与媒体**：
  - Alembic 迁移 `0002_core_schema`：7 张表（person、access_schedule、face_template、access_event、admin_user、admin_session、gallery_state）及索引、CHECK、外键与初始版本行。
  - SQLAlchemy 2.0 引擎（WAL、`busy_timeout`、外键强制）与仓储（写冲突 3 次退避重试、底库版本同事务递增、人员禁止物理删除）。
  - 应用端口 Protocol 与 DTO（`application/ports.py`）。
  - 本地媒体存储（路径安全、原子写）与图片编解码（解压炸弹防护、JPEG 编码、缩放、拉普拉斯方差）。
  - 集成测试 121 项（迁移、引擎、仓储、媒体、编解码、embedding）。
- **M3 推理引擎与流水线**：
  - ONNX Runtime 会话封装与执行器选择（CUDA → CPU 回退），模型清单校验（文件存在、大小、sha256、输入输出签名、试跑与预热），`embedder_version = "<id>:<sha256[:12]>"`。
  - YOLO 人脸检测器（letterbox、多布局输出解析、NMS、五点关键点）、五点相似变换对齐（112×112）、ArcFace 类特征提取（预处理 + L2 归一化）。
  - 纯 NumPy ByteTrack 跟踪接入的单帧流水线 `FramePipeline`：检测 → 跟踪 → 质量门控 → 识别（按 `recognition.interval_ms` 复用）→ 通行决策 → 去重 → 抓拍与事件落库 → 执行器 → 预览发布；过期帧丢弃、连续异常降级、统计与健康状态。
  - 底库快照 `GalleryManager`：按 `gallery_state.version` 不可变快照原子重载，失败保留旧快照并标记 `stale`，支持后台轮询兜底。
  - 帧源：`FrameHub` 帧交换区、RTSP/USB（FFmpeg 低延迟选项、指数退避重连、URL 凭据脱敏）、本地文件/图片序列帧源。
  - 标注渲染与预览/抓拍 JPEG 输出、活体与开门执行器的 noop 实现与配置守卫（启用非 noop 时拒绝启动）。
  - 推理模块单元测试 634 项（检测/对齐/嵌入/清单/流水线/底库/采集/标注），另有 3 项真实权重冒烟测试在缺少权重时自动跳过。
- **M4 推理服务进程**：
  - 组装根 `python -m face_access.inference`：配置校验、只允许绑定 `127.0.0.1`、数据库结构版本校验（不执行迁移）、模型加载、底库初始化失败重试、采集/流水线/底库轮询/HTTP 四线程监督、优雅关闭与退出码约定。
  - 内部 HTTP API（FastAPI + uvicorn）：`GET /internal/health`、`GET /internal/gallery/status`、`POST /internal/gallery/reload`、`POST /internal/faces/extract`、`POST /internal/faces/capture`、`GET /internal/preview/frame`、`GET /internal/preview.mjpg`（MJPEG，支持标注/原始流与占位帧）；统一错误信封与中文消息；禁用文档端点。
  - 单元测试 102 项与端到端集成测试 4 项（真实 SQLite + Alembic + 目录帧源 + uvicorn + Web 推理客户端对齐 + 启动失败路径）。
- **M5 Web 管理服务**：
  - 应用服务层 `application/services/`（纯用例、无框架依赖）：认证、人员、人脸模板、通行事件、保留期清理、系统状态、底库重载通知。
  - Web 层 `web/`（FastAPI）：`python -m face_access.web` 启动（自动执行 Alembic 迁移并校验版本、首次启动初始化管理员）；Argon2id 口令与会话 Cookie（HttpOnly、SameSite=Lax、空闲超时）；登录失败限流；强制首次改密；同源校验、Content-Type 校验、请求体流式上限、安全响应头与 `X-Request-Id`；统一错误信封。
  - REST API：认证 `/api/auth/*`、人员 `/api/persons*`（禁止删除，返回 405）、人脸模板上传/抓拍注册/图片读取/删除（质量校验与错误码映射）、通行事件查询/详情/CSV 导出（公式注入防护、导出审计）/抓拍图、实时预览透传 `/api/preview/frame|stream`、系统状态 `/api/system/status`、健康检查 `/api/healthz`；静态托管 Vue SPA（缺失时优雅降级）。
  - 保留期调度器（启动后首次 + 每日本地 `retention.cleanup_time`）、媒体维护与孤儿文件清理、HTTP 推理内部客户端。
  - 单元与集成测试 427 项。
- **M6 前端管理后台 SPA**（`frontend/`，Vue 3 + Vite + TypeScript + Element Plus）：
  - 登录与强制改密、路由守卫、统一 API 封装与错误信封中文提示。
  - 实时预览页（MJPEG 透传、自动重连、暂停/继续与标注切换）、人员管理（搜索/筛选/分页、新建/编辑、通行时段编辑、启停用、详情与人脸模板缩略图/上传注册/摄像头抓拍注册/删除）、通行记录（多条件筛选、分页排序、详情与抓拍大图、CSV 导出）、系统状态（Web 与保留期摘要、推理健康防御性展示、定时刷新）。
  - 统一设计令牌与响应式布局；Vitest 单元/组件测试 11 个文件 121 个用例。
- **模型权重下载与配置指引**（`docs/MODEL_WEIGHTS.md`）：权重不入库与许可警示、检测/特征模型规格、`manifest.json` 逐字段说明与 `sha256` 计算命令、启动校验与真实权重冒烟测试触发方式、可选 GPU（`uv sync --extra gpu`）说明。
- **前端按需引入与端到端测试**（issue #10）：
  - Element Plus 改为按需自动引入（`unplugin-vue-components` / `unplugin-auto-import` + `ElementPlusResolver`，生成 `auto-imports.d.ts` / `components.d.ts` 入库），移除全量组件注册与全量样式；首屏 JS 由约 1070 kB（gzip 约 340 kB）降至约 255 kB（gzip 96 kB），重型组件按路由懒加载。
  - Playwright E2E 测试（`frontend/e2e/`，11 个场景：登录/强制改密、人员启停用、事件筛选与导出失败、系统状态手动清理与冲突提示），mock `/api/**`，不依赖后端、数据库与模型权重；`npm run test:e2e` 先构建再用 `vite preview` 托管。
  - CI 新增 `frontend` job（Node 22 LTS：`npm ci` → 构建与类型检查 → Vitest → Playwright Chromium E2E，失败上传报告与产物）。
- **系统清理手动触发与模板上限配置**（issue #12）：
  - 配置项 `web.max_templates_per_person`（默认 20，范围 1 ~ 200）控制单个人员最多人脸模板数，超出返回 409 `template_limit_reached`。
  - 新端点 `POST /api/system/retention/run`：需登录与同源校验，立即执行一次保留期清理并返回与 `/api/system/status` 中 `last_summary` 同形的摘要；已有清理在运行时返回 409 `retention_already_running`（不阻塞事件循环）。
  - 前端系统状态页新增“立即清理”按钮（二次确认、请求期间禁用、成功展示中文清理摘要并刷新状态、冲突与失败中文提示），新增 Vitest 组件测试 5 项与 Playwright E2E 2 项（前端测试 12 个文件 127 个用例）。
- **非 ASCII 视频路径兜底**（issue #11）：本地视频文件在 OpenCV 直接打开失败且路径含非 ASCII 字符（或位于 Windows）时，依次尝试 Windows 8.3 短路径、复制到 ASCII 临时目录后打开，用后清理临时文件；全部失败给出中文原因与建议。
- **模型文件离线校验脚本 `scripts/verify_models.py`**（issue #13）：
  - 命令 `uv run python scripts/verify_models.py [--config PATH] [--runtime]`：默认离线校验 `models/manifest.json` 的 schema、权重文件存在性/大小/sha256，以及清单输入尺寸与配置 `models.detector.input_size` / `models.embedder.input_size` 是否一致；`--runtime` 额外创建 ONNX Runtime 会话并校验输入输出名称、形状与试跑输出维度。
  - 成功退出码 0 并在 stdout 打印中文摘要，失败退出码 1 并在 stderr 打印中文错误；不依赖摄像头、数据库与 Web 服务。
- **真实权重端到端实测记录**（issue #13，结论写入 `docs/MODEL_WEIGHTS.md` 6.5 节）：
  - 环境：Windows 11、CPython 3.14.11、onnxruntime 1.32.0（CPU）、OpenCV 5.1.0；实测权重与 `models/manifest.json` 均不入库，文档不提供权重下载直链。
  - 真实权重冒烟测试 `uv run pytest -m models tests/unit/inference/test_models_smoke.py -v` 由 skip 变为 **3 passed**。
  - 本地文件源 + 真实 SQLite/Alembic + Web/推理双进程 HTTP 联调走通：注册（201，约 205 ms）前陌生人 `denied`，注册后底库自动重载并匹配为 `allowed`（similarity 0.9849）、抓拍快照返回 JPEG；`/api/system/status` 返回推理可达且模型 id / sha256 前缀 / EP 正确。
  - CPU 性能（606×517 人像，640 输入）：detect 均值约 102 ms、embed 均值约 19.7 ms、detect+align+embed 均值约 122 ms（p95 约 159 ms），可满足 `detect_fps: 5`（200 ms 预算）；10 fps 文件源按 `detect_fps` 丢帧属预期。
  - 小样本余弦阈值交叉验证：正样本代理最小 0.9652、负样本最大 0.1713，默认阈值 0.45 位于间隙内；样本量小且正样本为同图扰动，**仍需真机样本校准**。
  - 未完成项：真实 RTSP/IPC 摄像头联调（本机无设备）与 RTX 4060 GPU 路径未实测，保留待办/可选步骤。

### Changed

- 质量拒绝码映射收敛到领域层 `domain.enums.api_quality_code()`（唯一映射源，`low_det_score` → `low_detection_score`，其余直通），Web 应用服务与推理内部接口共用，并补齐全量枚举测试（issue #5）。
- 配置校验新增 `tracking.matcher='hungarian'` 的 scipy 依赖检查：缺失时启动/`--check-config` 直接报中文错误并提示 `uv sync --extra hungarian`（issue #7）。
- 修正 DESIGN 5.2 等处 ByteTrack 丢失轨迹删除边界措辞，与实现及测试对齐（丢失 1..30 帧保留，第 31 帧仍未匹配才删除，issue #4）。
- 模型与协作文档更新（issue #13、#6 文档部分）：`docs/MODEL_WEIGHTS.md` 开头说明改为“候选权重需自行核实 + 2026-12-22 本机实测记录作为参考”，6.2 节改为 `scripts/verify_models.py` 离线校验脚本用法并保留真实权重冒烟测试，新增 6.5 节记录实测参考清单配置与结果（含局限说明），第 7 章补充 GPU 路径尚未实测的说明；`CONTRIBUTING.md` 常用命令表补充 `verify_models.py` 的 `--config` / `--runtime` 用法与退出码约定；`docs/DESIGN.md` 8 章说明补充实测参考指向。
- 部署与运维文档（issue #6）：`README.md` 新增“部署与运维”章节（目标主机目录/权限与服务用户 `faceaccess`、`/var/lib/face-access` 属主、env 文件 600 权限与初始口令移除、Web 先于推理的启动与升级顺序、GPU 组配置、常见运维命令、保留期清理、健康检查、时区与备份），文档索引补充 `deploy/`；`docs/DESIGN.md` 2.5 节目录树补充 `frontend/dist/` 与集中部署绝对路径说明，9.6 节升级顺序改为先停推理后 Web、先启 Web 确认 `/api/healthz` 再启推理。

### Fixed

- 初始管理员口令校验补齐并与部署文档承诺对齐：配置加载与首次初始化均拒绝长度不足 10 字符的口令及示例占位口令 `change-me-before-first-start`；`deploy/face-access.env.example` 与 `docs/DESIGN.md` 示例中的初始口令改为注释行，未实际配置时 Web 服务按约定拒绝启动（fail-closed，发布前安全审查 M1/L1）。
- Web 推理内部客户端禁用 httpx 环境代理（`trust_env=False`），避免 Windows 系统代理或 `HTTP_PROXY` 把发往 `127.0.0.1:8100` 的请求转发到代理导致 502。
- 预览流透传 `annotated=false` 时显式传 `annotated=0`，与服务端原始帧流保持一致。
