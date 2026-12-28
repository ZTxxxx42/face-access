# 人脸识别离线评测记录（LFW 验证 / 开放集 1:N / 性能基准）

本文记录本项目在 Windows 开发机上使用离线评测脚本 `scripts/evaluate_recognition.py` 得到的**实测数据与解读**：LFW 1:1 人脸验证、基于 LFW 切分的开放集 1:N 识别模拟，以及 CPU / GPU 性能基准。当前检测模型为 InsightFace SCRFD `det_500m.onnx`、特征模型为 ArcFace `w600k_mbf.onnx`（ADR-0007）。

- 适用对象：准备部署、调优阈值或复现评测的开发者与部署者。
- 相关文档：[docs/MODEL_WEIGHTS.md](MODEL_WEIGHTS.md)（权重许可、清单与 GPU 运行库安装）、[docs/DESIGN.md](DESIGN.md) 第 5.10 节（阈值校准流程）、[README.md](../README.md)（部署与运维）。
- 范围声明：本文中的数字均来自本机实测 JSON 输出，**不是**模型门禁场景下的识别率承诺；LFW 是 1:1 验证协议，不能据此宣称 1:N 门禁识别率。LFW 数据集、权重、`models/manifest.json`、`config/config.yaml` 与评测输出均不入库（见第 2 章与第 4 章）。

> 摘要（2026-12-28 本机实测，SCRFD `det_500m.onnx` + ArcFace `w600k_mbf.onnx`，RTX 4060 Laptop 8 GB）：
> - GPU 路径（`CUDAExecutionProvider`）实测生效、未回退 CPU：100 张 640 输入的人脸检测耗时从 CPU 约 41.0 ms/张降至约 13.2 ms/张（约 3.1 倍），完整检测+对齐+嵌入从约 62.6 ms/张降至约 16.7 ms/张（约 3.7 倍），合计吞吐约 59.8 帧/秒（CPU 约 16.0 帧/秒）；基准核对确认 `dropped_providers=[]`、`fell_back_to_cpu=false`。
> - LFW 1:1（6,000 对，配置阈值 0.45）：标准口径（不做质量门控）准确率 0.9368、EER 0.0426；启用运行时质量门控后准确率 0.9574、EER 0.0058，但可评估配对从 5,963 降至 3,501。
> - 开放集 1:N（LFW 切分，423 个注册身份）：运行时质量门控口径下 Rank-1 为 0.9989（每身份 1 张注册）/ 0.9989（3 张注册），阈值 0.45 时 FAR 均为 0、误识别率 0.0006 / 0.0008；跳过质量门控时出现高达 0.9554 / 0.9680 的冒充分数与 0.0020 / 0.0070 的 FAR、0.0051 / 0.0295 的误识别率，无法选出安全阈值，说明质量门控对开放集识别是必要的。
> - 默认阈值 `0.45` **仍是占位值**：本数据切分下运行时口径的推荐阈值分别为约 0.365（reg1）与 0.482（reg3），随注册照数量与质量变化明显；部署前必须用自家摄像头/门禁场景样本按 5.10 流程重新校准。
> - 第 5.4 节的 USB 摄像头端到端记录为**旧 YOLO 检测模型历史记录（2026-12-26），本次未重跑**，其中相似度数值不代表当前 SCRFD 版本；SCRFD + ArcFace + `CUDAExecutionProvider` 的端到端功能验证（USB 摄像头 + file 源合成视频，覆盖 multipart 上传注册成功与全部可触发原因码）见第 5.5 节（2026-12-28，本地 2026-12-29 凌晨）。

---

## 1. 评测环境与模型版本

### 1.1 运行环境

| 项 | 值 |
| --- | --- |
| 实测日期 | 2026-12-28（本机本地时间；评测日志时间 22:06–22:24） |
| 操作系统 | Windows 11 Pro（10.0.26300） |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，8,188 MiB；驱动 621.47（NVIDIA-SMI CUDA UMD 13.5） |
| Python | 3.14.11（`.venv`，uv 0.14.0；CI 为 Python 3.12） |
| ONNX Runtime | `onnxruntime-gpu` 1.32.0（唯一 ORT 包；ORT 构建 CUDA 13.0.88 / cuDNN 9；可用 provider：`TensorrtExecutionProvider`、`CUDAExecutionProvider`、`CPUExecutionProvider`） |
| CUDA / cuDNN 运行库 | PyPI wheel 装在仓库与 `.venv` 外：`C:\Users\<用户名>\AppData\Local\face-access\cuda13\bin`（`<用户名>` 为 Windows 用户名占位；20 个 DLL，`nvidia-cuda-runtime 13.5.76`、`nvidia-cublas 13.11.0.59`、`nvidia-cudnn-cu13 9.29.0.40` 等）；运行时仅需把该目录前置到 `PATH`，不改系统目录（该目录已追加到本机用户环境变量 `PATH`，新开终端生效；细节见 [docs/MODEL_WEIGHTS.md](MODEL_WEIGHTS.md) 第 7 章）。系统 CUDA Toolkit 安装残缺（缺 cuDNN 9），本次 GPU 运行不依赖它 |
| OpenCV | 5.1.0 |
| 实际生效的 ExecutionProvider | benchmark CPU 组：`["CPUExecutionProvider"]`；GPU 组：detector 与 embedder 均为 `["CUDAExecutionProvider", "CPUExecutionProvider"]`，`dropped_providers=[]`、`fell_back_to_cpu=false`（即未回退 CPU） |

> 实测期间 ONNX Runtime 1.32 会向 stderr 打印 `No registered plugin EP device found for 'CUDAExecutionProvider' with device_id=0`，属新插件 EP API 探测时的无害提示，不影响推理与结果；不是错误，也不代表回退 CPU。

### 1.2 模型与配置

| 角色 | 清单 `id` | 文件 | sha256（前 12 位） | 大小（字节） | 输入 / 输出 |
| --- | --- | --- | --- | --- | --- |
| 人脸检测 | `scrfd-500m-640` | `det_500m.onnx` | `5e4447f50245` | 2,524,817 | `input.1` `[1, 3, 640, 640]` → 9 个输出 `scrfd-kps9`（scores `443/468/493`、bboxes `446/471/496`、keypoints `449/474/499`，`strides=[8,16,32]`、`num_anchors=2`） |
| 人脸特征 | `arcface-w600k-mbf-512` | `w600k_mbf.onnx` | `9cc6e4a75f0e` | 13,616,099 | `input.1` `[1, 3, 112, 112]` → `516` `[1, 512]`（`l2_normalized=false`） |

- **评测模型说明**：本文第 5.1–5.3 节的全部实测数字均在 SCRFD `det_500m.onnx`（schema v2 清单，输入预处理为 BGR→RGB 后 `(x-127.5)/128`、等比缩放 + 零填充，默认 `nms_iou=0.4`）下测得；检测后处理 NMS 的面积与交集按 InsightFace 官方含端点口径 `(x2-x1+1)*(y2-y1+1)` 计算，`IoU <= iou_threshold` 保留。旧 YOLO 检测模型（`yolov8n-face.onnx`，`yolov8n-face-640`）已废弃，其历史评测结果保存在仓库外 `D:\face-access-datasets\eval-out\`，仅作历史对照，不再代表当前版本。
- `embedder_version`：`arcface-w600k-mbf-512:9cc6e4a75f0e`（当前特征模型标识，特征模型未更换；更换权重后旧人脸模板不参与匹配，需重新注册）。
- 权重来源、许可风险与完整清单示例见 [docs/MODEL_WEIGHTS.md](MODEL_WEIGHTS.md) 第 6.5 节；权重与 `models/manifest.json` 均为本机文件，不入库。
- 评测读取的运行时配置（`config/config.yaml`，本机文件，不入库）：

| 配置项 | 值 | 说明 |
| --- | --- | --- |
| `recognition.similarity_threshold` | `0.45` | 临时占位值，本次评测未修改（模板 `config/config.example.yaml` 保持 0.45） |
| `quality.min_face_size_px` | `80` | 运行时质量门控：最小框短边（像素） |
| `quality.min_face_ratio` | `0.03` | 运行时质量门控：最小框短边占画面短边比例 |
| `quality.min_det_score` | `0.6` | 运行时质量门控：最低检测置信度 |
| `quality.min_blur_score` | `60` | 运行时质量门控：最低清晰度（拉普拉斯方差） |
| `models.providers_priority` | `["CUDAExecutionProvider", "CPUExecutionProvider"]` | 默认配置；GPU 基准即按此生效 |

---

## 2. 数据集与许可

### 2.1 LFW 来源与构成

- 数据集：**Labeled Faces in the Wild（LFW）**，用于研究无约束环境下的人脸验证；本次只使用原始版（未使用 deepfunneled 版）。
- 官方站点 `vis-www.cs.umass.edu/lfw` 当前域名已无法解析，本次经 **figshare 镜像**获取（与 scikit-learn 当前使用的源一致）：

| 文件 | 来源 | 大小（字节） | SHA256 |
| --- | --- | --- | --- |
| `lfw.tgz`（原始图像） | `https://ndownloader.figshare.com/files/5976018` | 180,566,744 | `055f7d9c632d7370e6fb4afc7468d40f970c34a80d4c6f50ffec63f5a8d536c0` |
| `pairs.txt`（View 2 验证配对） | `https://ndownloader.figshare.com/files/5976006` | 155,335 | `ea42330c62c92989f9d7c03237ed5d591365e89b3e649747777b70e692dc1592` |

- 数据规模：13,233 张 250×250 JPEG，5,749 个身份（1,680 个身份 ≥ 2 张图，4,069 个身份仅 1 张图）。图像由 Viola-Jones 人脸框外扩 2.2 倍裁剪，**未对齐、保留背景**，且含合影（多人脸）。
- View 2 协议：10 折交叉验证，每折 300 对同人 + 300 对异人，共 **6,000 对**，涉及 4,281 个身份、7,701 张图。`pairs.txt` 共 6,001 行（首行 `10 300`），本次 `pairs.txt` 未做任何修订。
- 本地目录布局（仓库外）：`D:\face-access-datasets\lfw\lfw\<人名>\<人名>_####.jpg` 与 `D:\face-access-datasets\lfw\pairs.txt`。仓库中**不包含**任何 LFW 图片、`pairs.txt` 或由其派生的评测输出。

### 2.2 已知勘误（未修订，按官方要求 as is 使用）

LFW 官方勘误记录了两类标注问题，官方要求结果按原样使用，本次评测也未修正：

- `pairs.txt` 中 6 对同人配对的标签有误；
- 1 张错标身份的照片：`Recep_Tayyip_Erdogan_0004.jpg`（实为 Abdullah Gul）。

因此 LFW 准确率存在约 0.1% 量级的已知标注噪声，比较不同来源的结果时应留意其协议与勘误处理方式。

### 2.3 许可与引用要求

- LFW **没有正式的开源许可证**；图像版权归原新闻媒体，数据集发布方声明可“无费用、无限制”用于研究，并要求引用论文。2019 年的 DISCLAIMER 强调 LFW 是研究基准，**不能据此推断商业适用性**。
- 本项目定位为个人学习、非商业用途；在本地对 LFW 做离线评测属于研究用途，符合上述声明，但须遵守：
  - 引用原始论文（见下）；
  - 不再分发：LFW 图像、`pairs.txt`、切分清单与评测结果文件均放在仓库外，**不得提交到 Git，也不得上传网盘、对象存储或随发布包分发**；
  - 对外公开评测结果时，只引用汇总指标，不附带数据集图像。

引用格式（BibTeX 键 `LFWTech`）：

> Gary B. Huang, Manu Ramesh, Tamara Berg, and Erik Learned-Miller. Labeled Faces in the Wild: A Database for Studying Face Recognition in Unconstrained Environments. University of Massachusetts, Amherst, Technical Report 07-49, October, 2007.

---

## 3. 评测工具（`scripts/evaluate_recognition.py`）

脚本为离线单进程工具：只读本地数据、不联网、不写数据库；复用运行时的模型加载、人脸检测、5 点对齐、特征提取与质量规则（`infrastructure.vision`），不启动推理服务或 Web 管理服务。失败时退出码 1，stderr 输出中文错误（无 Traceback，带脱敏）。单元测试 `tests/unit/test_evaluate_recognition_script.py`（50 个用例）纯逻辑、不依赖权重、数据集或网络。

### 3.1 三种模式

| 子命令 | 输入与前提 | 输出 / 指标 | 用途 |
| --- | --- | --- | --- |
| `lfw-verify` | LFW 目录布局（`<人名>/*.jpg`）与 `pairs.txt`；`pairs.txt` 缺省依次查找 `<dataset-dir>/pairs.txt`、`<dataset-dir>/../pairs.txt`，也可用 `--pairs-file` 指定 | 可评估配对与失败原因、配置阈值下准确率 / TAR / FAR / FRR、EER、10 折交叉验证、逐阈值扫描表 | 复现标准 LFW 1:1 人脸验证，观察检测/对齐/嵌入链路的整体验证能力 |
| `open-set` | 目录布局 `<身份>/*`（任意常见图片扩展名）；按固定种子确定性切分注册图、真匹配查询、陌生人查询；`--register-count` 指定每身份注册图数（本次 1 与 3） | 覆盖率与失败原因、底库模板数、Rank-1、配置阈值与推荐阈值下的 TAR / FRR / FAR / 误识别率、分数分布、逐阈值扫描表；`--split-out` 可导出切分清单与哈希 | 模拟开放集 1:N 识别（含陌生人与已注册人员），评估阈值与质量门控 |
| `benchmark` | 递归扫描 `<dataset-dir>` 下图片并用 `--seed`（默认 42）抽 `--samples` 张（默认 100）；缺省依次测 CPU 与 `CUDA → CPU` 两组，也可用 `--providers` 自定义 | 每组 `detect`、`align_embed`、`total` 的均值 / p95 / frames-per-second，检测与嵌入成功数，实际 provider、`dropped_providers`、`fell_back_to_cpu` | 对比 CPU 与 GPU 推理耗时，并核对是否真正启用 CUDA |

公共参数：`--config PATH`（缺省取环境变量 `FACE_ACCESS_CONFIG`，否则当前目录 `config/config.yaml`）、`--json-out PATH`（结果 JSON）、`--threshold-step STEP`（扫描步长 0.001~1.0，默认 0.05）。`open-set` 其余默认值：`--seed 42`、`--min-images 5`、`--max-identities` 取全部可用身份、`--stranger-count 1000`、`--safety-margin 0.05`。`benchmark` 预热为 loader 零输入 3 次 + 每组首个可对齐样本 2 轮；读图与解码不计入耗时；若请求 CUDA 但 detector 与 embedder 没有同时落到 CUDA（任一侧回退），标记 `fell_back_to_cpu=true`；会话创建阶段被丢弃的 provider 记入 `dropped_providers`。

### 3.2 评测口径

- **LFW 提取口径**（`--quality-mode`）：
  - `off`（默认，标准 LFW 验证协议）：仅做「检测 → 取最高分人脸 → 5 点对齐 112×112 → 嵌入」，不应用运行时质量门控；
  - `runtime`：在检测后额外应用第 1.2 节的运行时质量阈值（`min_face_size_px=80`、`min_face_ratio=0.03`、`min_det_score=0.6`、`min_blur_score=60`），用于观察质量门控对覆盖率与分数分布的影响。
  - 任一图像提取失败（无脸、多人脸、过小、模糊、关键点非法等）会记录原因码，并使涉及该图的配对变为“不可评估”，**不计入**准确率分母（会如实统计不可评估配对数）。
- **开放集双口径**（同一切分上分别计算）：
  - **口径 A（`runtime`，运行时质量门控）**：与人脸注册、识别流水线一致，启用全部运行时质量阈值；注册图不满足质量时不会进入底库模板，查询图不满足质量时不参与评估；
  - **口径 B（`pure`，跳过质量门控）**：仅做「检测 → 取最高分人脸 → 对齐 → 嵌入」，不应用任何质量阈值，用于与 A 对照，量化质量门控对识别精度、误接受与覆盖率的影响。
- **切分确定性**：`open-set` 的切分仅取决于数据集文件名与 `--seed` 等参数；结果中的 `split_hash` 为切分参数的 SHA256 前缀（reg1 为 `30b452322426`，reg3 为 `d3207ab17ddd`），相同参数重跑应得到相同切分。
- **10 折交叉验证**：第 k 折的阈值在其余各折全部可评估配对上按准确率最大化选出（并列时取较大阈值），再应用到第 k 折；报告合并准确率（所有折拼接后的正确数 / 总数）、折均准确率、每折阈值 / 正确数 / 总数 / 训练对数。分折按 `pairs.txt` 的标准连续分块布局——每折连续 `2 × per_fold` 行（前 300 行同人、后 300 行异人），共 10 折，与 LFW 官方 View 2 的分组一致。**注意**：模型未在 LFW 上训练，交叉验证只评估阈值泛化（在其余 9 折上选阈值再应用于本折），其数值不宜与文献中的 LFW 准确率直接对比（见第 6.2 节）。
- **原因码命名**：脚本 `runtime` 口径输出的原因码（`coverage.reason_counts`、LFW 的 `failed_reasons`）复用接口/质量码命名（如 `blurry`、`low_detection_score`、`multiple_faces`），与推理流水线（`inference/pipeline.py`）日志里的拒绝原因码命名（如 `low_det_score`、`landmarks_invalid`、`alignment_failed`）不同，但语义等价、拒绝集合一致。

### 3.3 指标定义

| 指标 | 定义 |
| --- | --- |
| 可评估配对 / 可评估查询 | 两张图（LFW）或查询图与注册图（open-set）均成功提取特征；open-set 还要求真实身份在底库中存在模板。否则不计入对应指标分母 |
| 余弦相似度 | `clip(dot(query, template), -1, 1)`；`score >= threshold` 判为同一人（含等号） |
| 准确率（LFW） | (同人被接受 + 异人被拒绝) / 可评估配对总数 |
| TAR（真接受率） | LFW 1:1：同人配对中 `score >= 阈值` 的比例；open-set：真匹配查询中 **top1 命中真实身份且 `top1_score >= 阈值`** 的比例；`TAR = 1 - FRR` |
| FRR（错误拒绝率） | `FRR = 1 - TAR`；open-set 下包含“被拒（未达阈值或 top1 错误）”与“误识别（top1 是错误身份且 `top1_score >= 阈值`）”两部分，误识别率是 FRR 的子集 |
| FAR（错误接受率） | LFW：异人被接受的比例；open-set：陌生人查询的 top1 分数 ≥ 阈值的比例（陌生人被接受为某已注册人员） |
| 误识别率（open-set） | 真匹配查询中，top1 命中**错误**已注册身份且 `top1_score >= 阈值` 的比例（FRR 的子集）；分母为可评估真匹配总数（含被拒绝的真匹配），与 FAR 的陌生人分母不同 |
| EER（等错误率） | 扫描阈值时对 `FAR - FRR` 过零点线性插值得到；同时报告对应阈值（仅 LFW 1:1 使用） |
| Rank-1（open-set） | 真匹配查询中 top1 最高分身份恰为真实身份的比例，与阈值无关（不要求分数高于阈值） |
| 推荐阈值（open-set） | `raw_candidate = round(max(冒充分数) + safety_margin, 3)`（默认 `safety_margin=0.05`），截断到 `[-1, 1]` 得 `candidate`；若 `candidate <= 真匹配 P5` 则 `safe=true`，提示“存在安全阈值：候选值不高于真匹配 P5”，否则 `safe=false`，提示“分布重叠，无安全阈值，优先改进注册照质量” |

说明：

- “分数分布”中，**真匹配分数**指真匹配查询与真实身份模板的相似度（各自可评估样本的 `n`），**冒充分数**指陌生人查询在所有注册身份中取到的最高相似度（`top1`）。
- 扫描表在每个阈值点同时输出 `correct_accepts`（真匹配接受且 top1 正确）、`wrong_accepts`（真匹配被接受但 top1 是错误身份）、`stranger_accepts`（陌生人被接受），便于核对误识别率的来源。
- JSON 中的键名：LFW 为 `config_metrics`、`eer`、`cross_validation`、`curve`；open-set 为 `policies.runtime` / `policies.pure` 下的 `coverage`、`gallery`、`genuine_queries`、`stranger_queries`、`config_point`、`recommendation`、`recommendation_point`、`distribution`、`threshold_table`；benchmark 为 `specs[]`（每组 `label`、`status`、`requested_providers`、`actual_detector_providers`、`actual_embedder_providers`、`dropped_providers`、`fell_back_to_cpu`、`timings`）。

---

## 4. 复现前提与命令

### 4.1 前提

1. **权重与清单**：按 [docs/MODEL_WEIGHTS.md](MODEL_WEIGHTS.md) 将两个权重（SCRFD `det_500m.onnx` 与 ArcFace `w600k_mbf.onnx`）放入本地 `models/`，并生成 schema v2 的 `models/manifest.json`（不入库；旧 schema v1 / YOLO 清单会被拒绝）。
2. **本地配置**：复制 `config/config.example.yaml` 为 `config/config.yaml`（不入库）；本文数字使用阈值 0.45 与 SCRFD 检测模型测得，复现时请保持相同配置。
3. **运行环境**：`uv sync --extra gpu`（GPU 基准/评测）或 `uv sync --extra cpu`（仅 CPU）；两个 extra 互斥，切换前先删除 `.venv/`。
4. **GPU 运行库（本机 Windows）**：运行 GPU 评测前把 CUDA 13 / cuDNN 9 运行库目录前置到 `PATH`（安装步骤见 [docs/MODEL_WEIGHTS.md](MODEL_WEIGHTS.md) 第 7.1 节；路径中的 `<用户名>` 为 Windows 用户名占位）：

   ```powershell
   # PowerShell（当前会话有效）
   $env:PATH = "C:\Users\<用户名>\AppData\Local\face-access\cuda13\bin;" + $env:PATH
   ```

   ```bash
   # Git Bash
   export PATH="/c/Users/<用户名>/AppData/Local/face-access/cuda13/bin:$PATH"
   ```

   > 不设置 PATH 时**不会静默回退 CPU**：CUDA EP 会话可以创建，但首次推理因加载 `cudnn64_9.dll` 失败转为 `ModelLoadError`，`lfw-verify` / `open-set` / `benchmark` 会报错退出，推理服务会启动失败（详见 [docs/MODEL_WEIGHTS.md](MODEL_WEIGHTS.md) 第 7 章）。
   >
   > 若只想用 CPU 运行评测（例如本机无 GPU 或想复现 CPU 数字），可用环境变量把 provider 限制为 CPU：PowerShell `$env:FACE_ACCESS__MODELS__PROVIDERS_PRIORITY='["CPUExecutionProvider"]'`（Git Bash 用单引号导出同名变量），`benchmark` 也可用 `--providers CPUExecutionProvider` 只测 CPU。
5. **数据集与输出目录**：LFW 放在仓库外（本文用 `D:\face-access-datasets\lfw\`），评测结果 JSON 放在仓库外（本文用 `D:\face-access-datasets\eval-out-scrfd\`；旧 YOLO 检测期的历史结果在 `D:\face-access-datasets\eval-out\`，仅作对照）。两者都不入 Git，不要复制进仓库。`lfw-verify` / `open-set` 的 `--dataset-dir` 指向含身份子目录的 `...\lfw\lfw`，脚本会自动在上一级找到 `pairs.txt`。

### 4.2 命令

以下命令均在仓库根目录执行（PowerShell 与 Git Bash 的命令行参数相同，仅路径引号与 PATH 设置方式不同）：

```bash
# 1) 性能基准：CPU 与 CUDA→CPU 各测 100 张（抽样 seed=42）
uv run python scripts/evaluate_recognition.py benchmark \
  --dataset-dir "D:\face-access-datasets\lfw\lfw" \
  --config "config\config.yaml" --samples 100 --seed 42 \
  --json-out "D:\face-access-datasets\eval-out-scrfd\benchmark.json"

# 2) LFW 1:1 验证：标准口径（off）与运行时质量门控口径（runtime）
uv run python scripts/evaluate_recognition.py lfw-verify \
  --dataset-dir "D:\face-access-datasets\lfw\lfw" \
  --config "config\config.yaml" \
  --json-out "D:\face-access-datasets\eval-out-scrfd\lfw_verify_off.json"

uv run python scripts/evaluate_recognition.py lfw-verify \
  --dataset-dir "D:\face-access-datasets\lfw\lfw" \
  --config "config\config.yaml" --quality-mode runtime \
  --json-out "D:\face-access-datasets\eval-out-scrfd\lfw_verify_runtime.json"

# 3) 开放集 1:N：每个注册身份 1 张注册图（reg1）与 3 张注册图（reg3）
uv run python scripts/evaluate_recognition.py open-set \
  --dataset-dir "D:\face-access-datasets\lfw\lfw" \
  --config "config\config.yaml" --register-count 1 \
  --split-out "D:\face-access-datasets\eval-out-scrfd\open_set_reg1_split.json" \
  --json-out "D:\face-access-datasets\eval-out-scrfd\open_set_reg1.json"

uv run python scripts/evaluate_recognition.py open-set \
  --dataset-dir "D:\face-access-datasets\lfw\lfw" \
  --config "config\config.yaml" --register-count 3 \
  --split-out "D:\face-access-datasets\eval-out-scrfd\open_set_reg3_split.json" \
  --json-out "D:\face-access-datasets\eval-out-scrfd\open_set_reg3.json"

# 4) 脚本帮助与单元测试（单测纯逻辑，不需要权重、数据集或网络）
uv run python scripts/evaluate_recognition.py --help
uv run pytest tests/unit/test_evaluate_recognition_script.py -q
```

- `open-set` 其余参数取默认值：`--seed 42`、`--min-images 5`、`--max-identities` 全部、`--stranger-count 1000`、`--safety-margin 0.05`、`--threshold-step 0.05`；`lfw-verify` 默认 `--threshold-step 0.05`、`--quality-mode off`。
- 进度输出：`lfw-verify` 在唯一图片数 ≥ 1000 时每 1000 张打印一次，`open-set` 在总图片数 ≥ 500 时每 500 张打印一次（stderr）。
- 本文数字对应的结果文件（均在仓库外 `D:\face-access-datasets\eval-out-scrfd\`，不入库）：`benchmark.json`、`lfw_verify_off.json`、`lfw_verify_runtime.json`、`open_set_reg1.json`、`open_set_reg3.json`、`open_set_reg1_split.json`、`open_set_reg3_split.json`；过程日志记录于 `.handoff/`（不入库）。
- 实测耗时参考（GPU，本机）：`lfw-verify`（off / runtime）与 `open-set`（reg1 / reg3）各约 2~3 分钟（日志时间 22:06–22:24）；首次运行需额外加载模型与预热。

---

## 5. 实测结果

> 以下 5.1–5.3 节为 2026-12-28 使用 SCRFD `det_500m.onnx` + ArcFace `w600k_mbf.onnx` 的实测结果；5.4 节为旧 YOLO 检测历史记录（本次未重跑）；5.5 节为 2026-12-28 SCRFD + ArcFace + `CUDAExecutionProvider` 端到端功能验证。

### 5.1 性能基准（`benchmark`，100 张 LFW 图片）

- 抽样：`samples_requested=100`，`samples_available=13233`，`samples_selected=100`，`samples_decoded=100`（解码失败 0）；每张图进入 `detect`，100 张均检出人脸，99 张完成对齐并嵌入（1 张已检出但未完成对齐/嵌入）。
- 预热：loader 零输入 3 次 + 每组首个可对齐样本 2 轮；读图与 JPEG 解码不计时。
- CPU 组使用 `onnxruntime-gpu` 1.32.0 的 `CPUExecutionProvider`；GPU 组 `actual_detector_providers` / `actual_embedder_providers` 均为 `["CUDAExecutionProvider", "CPUExecutionProvider"]`，`dropped_providers=[]`，`fell_back_to_cpu=false`。

| 阶段 | 计数 | CPU 均值 (ms) | CPU p95 (ms) | CPU (帧/秒) | GPU 均值 (ms) | GPU p95 (ms) | GPU (帧/秒) | 加速比（均值） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 人脸检测 `detect` | 100 | 40.98 | 55.57 | 24.40 | 13.20 | 16.44 | 75.79 | 约 3.1× |
| 对齐 + 嵌入 `align_embed` | 99 | 21.70 | 30.37 | 46.08 | 3.54 | 5.13 | 282.22 | 约 6.1× |
| 合计 `total` | 99 | 62.57 | 82.36 | 15.98 | 16.72 | 21.71 | 59.80 | 约 3.7× |

解读：

- GPU 上耗时主要来自每张图的检测（约 13.2 ms），对齐+嵌入仅约 3.5 ms；CPU 上检测约 41.0 ms、合计约 62.6 ms（16.0 帧/秒），p95 约 82.4 ms，相对默认 `detect_fps: 5` 的 200 ms 预算已有较大余量。
- 1 张未嵌入图片使 `align_embed` / `total` 计数为 99；`samples_detected=100` 表示检测阶段全部运行。
- 加速比按均值相除再取一位小数（`40.98/13.20≈3.11`、`21.70/3.54≈6.13`、`62.57/16.72≈3.74`）。
- 与旧 YOLO 历史基准（仓库外 `eval-out\benchmark.json`，2026-12-26）相比，SCRFD 的 CPU 检测/合计耗时明显下降；历史数字不再作为当前版本依据。

### 5.2 LFW 1:1 人脸验证（6,000 对）

**配对与覆盖情况**

| 口径 | 可评估配对 | 同人可评估 | 异人可评估 | 不可评估配对数 | 唯一图片 | 提取失败图片数（原因码） |
| --- | --- | --- | --- | --- | --- | --- |
| `off`（标准协议，不门控） | 5,963 | 2,980 | 2,983 | 37 | 7,701 | 22（`landmarks_invalid=12`、`no_face=10`） |
| `runtime`（运行时质量门控） | 3,501 | 1,764 | 1,737 | 2,499 | 7,701 | 1,827（`multiple_faces=1431`、`blurry=218`、`face_too_small=163`、`no_face=10`、`low_detection_score=5`） |

6,000 对中同人 3,000 对、异人 3,000 对。`off` 口径下被评估的配对占 99.4%，`runtime` 口径下占 58.4%：LFW 原图未裁剪、保留背景且含合影，运行时质量门控的 `multiple_faces` 拒绝了大量图片（1,827 张失败图片中有 1,431 张为多人脸，占 78.3%），同时 `blurry` 与 `face_too_small` 也过滤掉部分低质量图。被过滤的低质量样本不再计入分母，因此两个口径的“准确率”分母不同，不能只看百分比高低。

**汇总指标**

| 口径 | 阈值 0.450 下准确率 | 准确率（正确/可评估） | TAR | FAR | FRR | EER（对应阈值） | 10 折交叉验证：合并准确率 | 10 折交叉验证：折均准确率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `off` | 0.9368 | 5,586 / 5,963 | 0.8735 | 0.0000 | 0.1265 | 0.0426（阈值 0.119） | 0.9742（5,809 / 5,963） | 0.9742 |
| `runtime` | 0.9574 | 3,352 / 3,501 | 0.9155 | 0.0000 | 0.0845 | 0.0058（阈值 0.191） | 0.9951（3,484 / 3,501） | 0.9952 |

- 配置阈值 0.45 下，两个口径的 FAR 均为 0；`runtime` 口径的 TAR 从 0.8735 提升到 0.9155，同时 EER 从 0.0426 降至 0.0058——这与“低质量样本被质量门控剔除后，剩余样本的分数分布更干净”一致（详见第 5.3 节分数分布对照与第 6.1 节解读）。
- 10 折交叉验证选出的阈值：`off` 口径第 1 折为 0.233、第 3 折为 0.242、其余各折为 0.212；`runtime` 口径各折均为 0.242（0.241578~0.241931）。折划分按 `pairs.txt` 连续分块，与官方 View 2 分组一致；但交叉验证评估的是“在其余 9 折上选阈值再应用于本折”的阈值泛化，加上模型未在 LFW 上训练，合并值与折均值仍作内部参考、不与文献中的 LFW 准确率直接对比（见第 6.2 节）。
  - 各折测试对数：`off` 为 589~600 对（第 1~10 折依次 599 / 597 / 595 / 589 / 599 / 596 / 599 / 598 / 600 / 591），`runtime` 为 314~389 对（依次 357 / 340 / 355 / 371 / 389 / 349 / 325 / 350 / 314 / 351）；每折原始 600 行 = 300 同人 + 300 异人，因部分配对不可评估而略少。每折训练对数：`off` 5,363~5,374、`runtime` 3,112~3,187。

**阈值扫描关键点**（完整扫描见 JSON `curve`，步长 0.05，范围 0.00~1.00；`*` 为当前配置阈值）

| 阈值 | `off` 准确率 | `off` TAR | `off` FAR | `runtime` 准确率 | `runtime` TAR | `runtime` FAR |
| --- | --- | --- | --- | --- | --- | --- |
| 0.10 | 0.9443 | 0.9601 | 0.0714 | 0.9623 | 0.9972 | 0.0731 |
| 0.15 | 0.9685 | 0.9540 | 0.0171 | 0.9889 | 0.9960 | 0.0184 |
| 0.20 | 0.9742 | 0.9513 | 0.0030 | 0.9943 | 0.9932 | 0.0046 |
| 0.25 | 0.9742 | 0.9490 | 0.0007 | 0.9949 | 0.9909 | 0.0012 |
| 0.30 | 0.9723 | 0.9450 | 0.0003 | 0.9934 | 0.9875 | 0.0006 |
| 0.40 | 0.9561 | 0.9121 | 0.0000 | 0.9789 | 0.9581 | 0.0000 |
| 0.45* | 0.9368 | 0.8735 | 0.0000 | 0.9574 | 0.9155 | 0.0000 |
| 0.50 | 0.9063 | 0.8124 | 0.0000 | 0.9266 | 0.8543 | 0.0000 |
| 0.60 | 0.7692 | 0.5383 | 0.0000 | 0.7835 | 0.5703 | 0.0000 |

- `off` 口径的准确率在阈值 0.20~0.25 处达到峰值（0.9742），EER 出现在 0.119（FAR=FRR=0.0426）；
- `runtime` 口径的准确率在阈值 0.25 处达到峰值（0.9949），EER 出现在 0.191（FAR=FRR=0.0058）；
- 阈值 0.40 起两个口径的 FAR 均为 0；阈值继续升高（0.45 → 0.60）时 TAR 快速下降，说明对 LFW 这类难度较高的未约束图像，0.45 偏保守（拒绝率较高，但几乎不误接受）。

**失败原因说明**：`off` 口径 22 张失败图片为 `landmarks_invalid=12`、`no_face=10`；`runtime` 口径 1,827 张失败图片以 `multiple_faces=1431` 为主，其次为 `blurry=218`、`face_too_small=163`、`no_face=10`、`low_detection_score=5`，均为检测或运行时质量门控的拒绝原因。

### 5.3 开放集 1:N 识别（LFW 切分，注册身份各 1 张 / 3 张）

**切分概况**（仓库外切分清单 `open_set_reg*_split.json`，`--seed 42`、`--min-images 5`、`--stranger-count 1000`）

| 项目 | reg1（每身份 1 张注册） | reg3（每身份 3 张注册） |
| --- | --- | --- |
| 切分哈希 `split_hash` | `30b452322426` | `d3207ab17ddd` |
| 数据集身份总数 | 5,749 | 5,749 |
| 候选身份（图片数 ≥ 5） / 可用 / 选中注册 | 423 / 423 / 423 | 423 / 423 / 423 |
| 未注册身份 | 5,326 | 5,326 |
| 注册图数 / 真匹配查询图数 / 陌生人查询图数 | 423 / 5,562 / 1,000（来自 1,000 个身份） | 1,269 / 4,716 / 1,000（来自 1,000 个身份） |

**口径 A（`runtime`，运行时质量门控）与口径 B（`pure`，跳过质量门控）对照**

| 指标 | reg1 · A runtime | reg1 · B pure | reg3 · A runtime | reg3 · B pure |
| --- | --- | --- | --- | --- |
| 图片提取覆盖（成功/总图，比例） | 5,395 / 6,985（77.24%） | 6,969 / 6,985（99.77%） | 5,395 / 6,985（77.24%） | 6,969 / 6,985（99.77%） |
| 提取失败原因 | `multiple_faces=1245`、`blurry=196`、`face_too_small=137`、`no_face=7`、`low_detection_score=5` | `no_face=7`、`landmarks_invalid=9` | 同 reg1 · A | 同 reg1 · B |
| 底库模板可用（注册图 / 注册身份） | 332 / 423 张；332 / 423 身份（332 个模板） | 422 / 423 张；422 / 423 身份（422 个模板） | 974 / 1,269 张；419 / 423 身份（974 个模板） | 1,266 / 1,269 张；423 / 423 身份（1,266 个模板） |
| 真匹配查询：提取成功 / 可评估（无模板） | 4,316 / 3,554（762 个查询所属身份无模板） | 5,549 / 5,535（14 个无模板） | 3,674 / 3,667（7 个无模板） | 4,705 / 4,705（0 个无模板） |
| 陌生人查询：提取成功 / 参与评估 | 747 / 747 | 998 / 998 | 747 / 747 | 998 / 998 |
| Rank-1 准确率（正确/可评估） | 0.9989（3,550 / 3,554） | 0.9637（5,334 / 5,535） | 0.9989（3,663 / 3,667） | 0.9537（4,487 / 4,705） |
| 阈值 0.450：TAR | 0.9412 | 0.9075 | 0.9834 | 0.9430 |
| 阈值 0.450：FRR | 0.0588 | 0.0925 | 0.0166 | 0.0570 |
| 阈值 0.450：FAR | 0.0000 | 0.0020 | 0.0000 | 0.0070 |
| 阈值 0.450：误识别率 | 0.0006（wrong_accepts 2） | 0.0051（wrong_accepts 28） | 0.0008（wrong_accepts 3） | 0.0295（wrong_accepts 139） |
| 阈值 0.450：陌生人被接受数（`stranger_accepts`） | 0 | 2 | 0 | 7 |
| 真匹配分数：min / P5 / median / mean | -0.0106 / 0.4395 / 0.6354 / 0.6220 | -0.1567 / 0.3697 / 0.6234 / 0.5969 | -0.0106 / 0.5109 / 0.6678 / 0.6624 | -0.1129 / 0.4973 / 0.6730 / 0.6561 |
| 冒充分数：max / P95 / P99 / mean | 0.3153 / 0.2712 / 0.3003 / 0.2126 | 0.9554 / 0.2767 / 0.3105 / 0.2179 | 0.4316 / 0.2934 / 0.3198 / 0.2349 | 0.9680 / 0.3032 / 0.3565 / 0.2429 |
| 推荐阈值（`max 冒充分数 + 0.05` 截断） | 0.365 | 无安全阈值（raw 1.005 → 截断 1.000） | 0.482 | 无安全阈值（raw 1.018 → 截断 1.000） |
| 推荐判定 | `safe=true`（0.365 ≤ 真匹配 P5 0.4395） | `safe=false`（分布重叠，优先改进注册照质量） | `safe=true`（0.482 ≤ 真匹配 P5 0.5109） | `safe=false`（分布重叠，优先改进注册照质量） |
| 推荐阈值下：TAR / FRR / FAR / 误识别率 | 0.9862 / 0.0138 / 0.0000 / 0.0006 | 0.0000 / 1.0000 / 0.0000 / 0.0000（候选值 1.0 下无任何接受） | 0.9714 / 0.0286 / 0.0000 / 0.0008 | 0.0000 / 1.0000 / 0.0000 / 0.0000 |

**阈值扫描关键点**（完整表见 JSON `threshold_table`，步长 0.05；`*` 为配置阈值，`**` 为推荐阈值）

| 阈值 | reg1·A TAR | reg1·A FAR | reg1·A 误识别率 | reg1·B TAR | reg1·B FAR | reg1·B 误识别率 | reg3·A TAR | reg3·A FAR | reg3·A 误识别率 | reg3·B TAR | reg3·B FAR | reg3·B 误识别率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.300 | 0.9961 | 0.0107 | 0.0006 | 0.9615 | 0.0180 | 0.0061 | 0.9986 | 0.0388 | 0.0008 | 0.9537 | 0.0561 | 0.0302 |
| 0.350 | 0.9907 | 0.0000 | 0.0006 | 0.9563 | 0.0030 | 0.0052 | 0.9970 | 0.0027 | 0.0008 | 0.9526 | 0.0110 | 0.0300 |
| 0.365** | 0.9862 | 0.0000 | 0.0006 | — | — | — | — | — | — | — | — | — |
| 0.400 | 0.9736 | 0.0000 | 0.0006 | 0.9384 | 0.0020 | 0.0051 | 0.9935 | 0.0013 | 0.0008 | 0.9498 | 0.0080 | 0.0298 |
| 0.450* | 0.9412 | 0.0000 | 0.0006 | 0.9075 | 0.0020 | 0.0051 | 0.9834 | 0.0000 | 0.0008 | 0.9430 | 0.0070 | 0.0295 |
| 0.482** | — | — | — | — | — | — | 0.9714 | 0.0000 | 0.0008 | — | — | — |
| 0.500 | 0.8855 | 0.0000 | 0.0006 | 0.8504 | 0.0020 | 0.0043 | 0.9591 | 0.0000 | 0.0008 | 0.9239 | 0.0050 | 0.0291 |

> 完整扫描表见 JSON `threshold_table`：从 0.00 到 1.00 每 0.05 一步，并插入推荐阈值点（`is_recommended=true`；pure 口径推荐点 1.0 为“无安全阈值”的截断结果）。阈值 0.00~0.15 时 FAR 接近 1.0（陌生人几乎全部被接受），0.25 以下也有明显的误识别率，故本表只列出 0.30 及以上有决策意义的部分。reg1·A 在 0.365 推荐点、reg3·A 在 0.482 推荐点的指标见上表“推荐阈值下”一行。

**分数分布观察**

- 运行时质量门控口径（A）的冒充分数上界明显更低：reg1 为 0.3153、reg3 为 0.4316；而跳过质量门控（B）时，冒充分数最大值达到 **0.9554**（reg1）/ **0.9680**（reg3）（个别低质量陌生人查询的 top1 分数异常高），与真匹配分数严重重叠，无法选出安全阈值。
- 两种口径的真匹配中位数与均值接近（reg1：0.6354 vs 0.6234；reg3：0.6678 vs 0.6730），主要差异在低分尾部：A 口径的 P5 更高（reg1 0.4395 vs 0.3697；reg3 0.5109 vs 0.4973），即质量门控去掉了真匹配分数异常偏低的样本。
- 代价是覆盖率与底库可用性下降：A 口径下只有 77.24% 的图片通过质量门控，reg1 只有 332/423（78.5%）个注册身份建出模板；reg3 有 419/423（99.1%）个身份建出模板（974/1,269 张注册图可用）。这说明在实际部署中，**提高注册照质量（多张、清晰、单人脸、足够大）是提高底库覆盖率与识别效果的关键**。
- 两种口径下 reg3（每身份 3 张注册）的真匹配分数整体高于 reg1，且运行时推荐的阈值也随之从 0.365 升到 0.482：多模板注册抬高了真匹配分布，同时也抬高了陌生人 top1 冒充分数，阈值必须按实际注册策略重新校准。

### 5.4 本机端到端功能验证（USB 摄像头，CPU 路径）

> **历史记录声明**：本节为 **2026-12-26 旧 YOLO 检测模型（`yolov8n-face.onnx`）时期的历史端到端记录，本次（2026-12-28）SCRFD 重测未重新运行本节的 USB 端到端链路**；保留原文仅作功能链路与排错参考，其中相似度数值（0.4094~0.9529）与检测耗时均不代表当前 SCRFD 版本。当前版本的离线评测见 5.1–5.3 节；SCRFD + GPU 端到端功能验证见 5.5 节（2026-12-28，USB 摄像头 + file 源合成视频）。

本节记录 Web 管理服务 + 推理服务双进程 + 本机内置 USB 摄像头的主链路功能验证（编排脚本与原始记录位于被 gitignore 的 `.handoff/`，不入库）；它是功能链路验证，不是识别率评测。

- 时间与环境：本机本地时间 2026-12-26 00:22–00:35（日志与数据库时间为 UTC 2026-12-25 16:22–16:35）；Windows 11 Pro 10.0.26300 + Python 3.14.11；摄像头 `icspring camera`（`source_type: usb`、`usb.index: 0`，1280×720，`fps: 15`）；Web 管理服务监听 `0.0.0.0:8000`，推理服务监听 `127.0.0.1:8100`；配置 `similarity_threshold=0.45`、质量阈值同 1.2 节、`detect_fps=5.0`、`dedup.cooldown_seconds=5.0`。
- 实际 ExecutionProvider：`CPUExecutionProvider`（GPU 当轮被离线评测占用，用 `FACE_ACCESS__MODELS__PROVIDERS_PRIORITY='["CPUExecutionProvider"]'` 覆盖，未改配置文件）；**GPU 端到端未验证**。
- 检测模型：旧 YOLO `yolov8n-face.onnx`（历史；当前代码已切换为 SCRFD `det_500m.onnx`，本次未对该链路重跑）。

最终一轮（run 8，单轮约 66 s，含 3 次推理进程启动/重启与摄像头连接等待）完整链路：

| 步骤 | 实测结果 |
| --- | --- |
| Web 启动 | Alembic 迁移与管理员初始化；`GET /api/healthz` 返回 `{"status":"ok"}`；首次登录强制改密（login → password → me） |
| 推理启动 | 校验 schema 版本与模型清单、加载两个模型（`model_loaded providers=["CPUExecutionProvider"]`）、仅绑定 `127.0.0.1:8100` |
| USB 摄像头取流 | `connecting → streaming`；MSMF 打开约 13.3–16.5 s，期间 `/internal/health` 为 `degraded`，就绪后 `ok`、`fps_est≈15`、`reconnects_total=0`；原始 / 标注预览帧透传（87,178 / 91,014 bytes，1280×720）；`/api/system/status` 为 `ok` |
| 空底库 | 产生 `denied/stranger` 事件与抓拍（`similarity=null`、`threshold_snapshot=0.45`） |
| 创建人员 + 摄像头抓拍注册 | 创建人员 A；连续抓拍注册 2 个人脸模板（`source=camera_capture`、512 维、`embedder_version=arcface-w600k-mbf-512:9cc6e4a75f0e` 一致）；`gallery_state.version` 1→2→3→4 并触发 `gallery_reloaded` |
| 识别同一人脸 | `allowed`（`similarity=0.9202`、`threshold_snapshot=0.45`，抓拍 101,717 bytes） |
| 停用后再次通行 | 停用人员 A（version 5）并重启推理后产生 `denied/person_disabled`（`person_id` 仍为 A、`is_stranger=false`、`similarity=0.9529`，抓拍 102,215 bytes） |
| 恢复启用 | `status=active`、`gallery_state.version=6` |
| 一致性核对 | SQLite 3 条通行事件 / 2 条人脸模板 / 1 名人员 / `gallery_state.version=6` 与 `/api/events`、媒体文件（3 张抓拍 + 2 张模板图）逐项一致 |

实测发现与风险（旧 YOLO 历史记录）：

- **采集分辨率显著影响可用性**：640×480 时人物正常坐姿的人脸仅 69–75 px，低于 `quality.min_face_size_px=80`，摄像头抓拍注册 12 次与上传预览帧均返回 422 `face_too_small`，推理侧只记录 `recognition_quality_rejected`、不产生事件；切到 1280×720 后人脸 218–248 px，全链路成功。部署时应使用摄像头支持的高分辨率（如 1280×720）或保证人脸 ≥ 80 px。
- **同一人相似度波动较大**：1280×720 下同一人同一机位测得 0.4094 / 0.5823 / 0.9202 / 0.9529；0.4094 低于 0.45 会被判为 `stranger`（误拒风险），印证 0.45 为占位值，需真实样本标定与多模板注册。该组数值为旧 YOLO 检测期记录，未在 SCRFD 下重测。
- **USB 摄像头（Windows MSMF）打开耗时约 13–17 s**：就绪前 `/internal/health` 为 `degraded`；健康检查应以 `camera.state=streaming` 为判据并给 ≥ 20 s 宽限。
- **同一轨迹只发一次事件**（轨迹标志 + 冷却 5 s）；停用后再次通行通过重启推理重置轨迹完成，属设计行为。
- **停用人员仍保留在底库快照中**（用于判定 `person_disabled`），`usable_templates` 不等于允许通行。
- **质量拒绝只体现在推理日志与 422 响应中**，没有事件记录；排查“为什么没反应”需查看 `/internal/health.pipeline` 与推理日志。

**本次 SCRFD 单帧探针（非端到端评测）**：对旧端到端测试帧（640×480、暗光、低头、戴眼镜的低质量人像）做单帧检测探针，SCRFD 最高检测分仅 0.3454，低于默认 `conf_threshold=0.5` 时 0 检出。该结果属暗光低质量样本被检测置信度/质量门控拒绝的预期行为，不视为检测召回缺陷，也不建议为此下调默认 `conf_threshold=0.5` 或质量阈值；实际部署仍应保证采集分辨率与人脸像素（如 1280×720、人脸 ≥ 80 px）及充足光照。

本节未验证项（SCRFD / GPU 端到端、Web multipart 上传图片成功注册的真实链路、`person_disabled` 之外的权限原因码）已在 5.5 节补充实测；仍保留的未验证项（真实 Linux 目标机、真机 RTSP/IPC、域内样本阈值校准等）见 6.3 节。

### 5.5 本机 GPU 端到端功能验证（SCRFD + ArcFace + CUDA，2026-12-28）

本节补充 5.4 节之后的 SCRFD + GPU 端到端功能链路验证：真实 Web + 推理双进程、真实模型权重、`CUDAExecutionProvider`、SQLite、媒体落盘（编排脚本、临时配置、临时数据库与抓拍图位于被 gitignore 的 `.handoff/e2e-live/`，跑完已删除，不入库）；它验证业务链路与实际执行器，不是识别率评测。

- 时间与环境：本地 2026-12-29 06:49–06:53（Asia/Shanghai；日志 UTC 2026-12-28 22:49–22:53）；Windows 11 Pro 10.0.26300 + Python 3.14.11 + `onnxruntime-gpu` 1.32.0 + RTX 4060 Laptop 8 GB；CUDA 13 / cuDNN 9 运行库目录 `C:\Users\<用户名>\AppData\Local\face-access\cuda13\bin` 前置到 `PATH`（并已持久化到本机用户环境变量 `PATH`，新开终端生效）。
- 监听端口：Web 管理服务 `127.0.0.1:18000`、推理服务 `127.0.0.1:18100`（临时验证端口）。Windows 本机 `netsh interface ipv4 show excludedportrange protocol=tcp` 的保留段 `7969–8068` 包含默认 8000，绑定 8000 会报 `winerror 10013`；属本机端口保留配置而非产品缺陷，部署时按需调整 `web.port` 或排除端口段。
- 配置：`similarity_threshold=0.45`、`ambiguity_margin=0.0`（仅歧义场景临时设为 0.05）、`detect_fps=5`、`recognition.interval_ms=500`、`dedup.cooldown_seconds=5`、质量阈值同 1.2 节、`liveness.enabled=false`（noop）、`actuator.type=noop`。
- 模型与执行器：推理日志 `model_loaded` 记录 `scrfd-500m-640` 与 `arcface-w600k-mbf-512` 均为 `providers=["CUDAExecutionProvider", "CPUExecutionProvider"]`、`dropped_providers=[]`，`model_warmup_finished repeats=3`；`/internal/health.models` 中两个模型的 `providers` 同为上述列表；独立探针核对 `session.get_providers()` 第一项为 `CUDAExecutionProvider`；250×250 人脸检测（GPU）均值 11.71 ms、p50 11.93 ms、min 8.85 ms。
- 双进程与鉴权：Web 首次启动完成 Alembic 迁移（`0001_initial` → `0002_core_schema`）与管理员初始化；`GET /api/healthz` 返回 `{"status":"ok"}`；`POST /api/auth/login` 首次返回 `must_change_password=true` → `POST /api/auth/password` 204 → 再次登录 `must_change_password=false` → `GET /api/auth/me` 200；`GET /api/system/status` 显示 `inference.reachable=true`、`status=ok`。

#### A. USB 摄像头路径（真实摄像头）

- 摄像头 `icspring camera`（`source_type: usb`、`usb.index: 0`，1280×720，`fps: 15`）：`/internal/health.camera` 约 15 s 由 `connecting` 进入 `streaming`，`fps_est≈15.3~15.4`、`stall_seconds≈0.06~0.18`、`reconnects_total=0`；稳定后整帧 1280×720 的 `pipeline.avg_detect_ms≈58.6~61.7`（含整帧预处理与缩放）、`avg_embed_ms≈1.3`。
- 实时画面自动抓拍到一张人脸并落库：`decision=denied`、`decision_reason=stranger`、`similarity=null`、`face_count=1`、`snapshot_status=stored`、`events_emitted_total=1`。
- multipart 上传注册成功路径：创建人员 `E2E-GPU-001`（201，`gallery_reloaded=true`）后上传 LFW `George_W_Bush_0001.jpg`（JPEG，字段名 `file`）返回 **201**：`similarity_to_self=1.0`、`metrics={det_score: 0.8035, blur_score: 77.55, face_size_px: 89.0, face_ratio: 0.3548}`、`embedder_version="arcface-w600k-mbf-512:9cc6e4a75f0e"`、`source="upload"`、`gallery_reloaded=true`；人员详情 `template_count=1`、`usable_template_count=1`；`GET /api/persons/{id}/faces` 与模板图 URL 正常。
- 抓拍注册与质量拒绝 API：`POST /api/persons/E2E-GPU-002/faces/capture` 在镜头前无人时返回 **422** `no_face`（`未检测到人脸`，含 `thresholds` 摘要），说明抓拍注册链路已打到真实推理并返回质量拒绝码。
- `GET /api/events` 可查到上述 stranger 事件（`person_id=null`、`is_stranger=true`、`decision_reason=stranger`、`snapshot_status=stored`）。

#### B. file 源合成视频路径（受控覆盖全部可触发原因码）

为在无人工配合的情况下可重复覆盖权限与决策分支，用 Python/OpenCV 生成 8 段 1280×720 / 15 fps / 4 s 循环视频：将 LFW 单张 250×250 原图居中粘贴于 1280×720 灰底（或双图左右粘贴），按 file 帧源实时节奏出帧。先用真实模型离线探针核对每段视频解码后检测/质量门控均通过（单人帧检测分 0.847~0.892、清晰度 83.6~293.4；双人帧检出 2 张脸，清晰度 291.0 / 204.7）。通过真实 Web API 创建人员并用 multipart 上传注册（其余 6 次上传均 **201**、`similarity_to_self=1.0`、`gallery_reloaded=true`，`det_score` 0.7855~0.8547、`blur_score` 143.5~300.4、`face_size_px` 88~100；`gallery_state.version` 由 4 递增到 16，模板数 1→7）；随后每个场景单独重启推理进程并等待 `/api/events` 出现预期事件：

| 场景 | 配置 / 输入 | 事件结果（`/api/events` 真实落库） | 推理耗时（`/internal/health.pipeline`） |
| --- | --- | --- | --- |
| `allowed` | 有效人员 `E2E-GPU-001`（Bush 模板）+ `bush.mp4` | `decision=allowed`、`decision_reason=allowed`、`person_no=E2E-GPU-001`、`similarity=0.9766`、`face_count=1`、`snapshot_status=stored` | avg_detect 16.40 ms / avg_embed 1.40 ms / avg_frame 23.54 ms |
| `person_disabled` | 停用 `E2E-GPU-001` 后同一视频 | `decision=denied`、`decision_reason=person_disabled`、`person_no=E2E-GPU-001`、`is_stranger=false`、`similarity=0.9766`、`snapshot_status=stored` | 17.98 / 1.25 / 25.67 ms |
| `permission_not_yet_valid` | `E2E-GPU-011`，`valid_from=2026-12-31` + `blair.mp4` | `denied/permission_not_yet_valid`、`person_no=E2E-GPU-011`、`similarity=0.9525`、`snapshot_status=stored` | 15.57 / 1.35 / 23.24 ms |
| `permission_expired` | `E2E-GPU-012`，`valid_from=2026-01-01`、`valid_until=2026-12-28` + `powell.mp4` | `denied/permission_expired`、`person_no=E2E-GPU-012`、`similarity=0.9671`、`snapshot_status=stored` | 16.26 / 1.34 / 22.95 ms |
| `out_of_schedule` | `E2E-GPU-013`，时段规则每天 `00:00–00:01`（运行于本地约 06:52）+ `sharon.mp4` | `denied/out_of_schedule`、`person_no=E2E-GPU-013`、`similarity=0.9636`、`snapshot_status=stored` | 18.04 / 1.90 / 27.40 ms |
| `multiple_faces` | 已注册 `E2E-GPU-014`（Rumsfeld 模板）+ 未注册 Jacques_Chirac 双脸帧 | 2 条事件，均 `decision=denied`、`decision_reason=multiple_faces`、`face_count=2`、`snapshot_status=stored`：一条 `person_no=E2E-GPU-014`，另一条 `person_id=null`、`is_stranger=true`（`similarity=0.1590`） | 17.21 / 3.18 / 27.66 ms（`events_emitted_total=2`） |
| `stranger` | 未注册 `chirac.mp4` | `denied/stranger`、`person_id=null`、`is_stranger=true`、`similarity=0.1741`、`face_count=1`、`snapshot_status=stored` | 17.64 / 1.25 / 24.02 ms |
| `ambiguous_match` | `Gerhard_Schroeder` 同一张图分别注册到 `E2E-GPU-015` 与 `E2E-GPU-002`，临时 `recognition.ambiguity_margin=0.05` + `schroeder.mp4` | `denied/ambiguous_match`、`person_id=null`、`is_stranger=true`、`similarity=0.9725`、`face_count=1`、`snapshot_status=stored` | 18.17 / 1.84 / 27.46 ms |

- 结果：除第一版明确不实现的活体检测（`liveness.enabled=false`，`liveness_failed` 不可触发，见 ADR-0003）外，`ReasonCode` 中全部可触发原因码（`allowed`、`stranger`、`multiple_faces`、`ambiguous_match`、`person_disabled`、`permission_not_yet_valid`、`permission_expired`、`out_of_schedule`）均已在真实双进程 + 真实模型 + CUDA 链路上产生并落库事件与抓拍图。
- 受控场景的相似度为“同一张 LFW 图经视频压缩后与自身模板”的比对（0.9525~0.9766），仅说明链路与阈值判定工作正常，**不代表**真实门禁跨姿态/光照/距离的相似度分布，仍不能替代 6.3 节的域内样本校准。
- 合成视频链路整帧耗时（`avg_frame≈23~27 ms`、`avg_detect≈15.6~18.2 ms`、`avg_embed≈1.25~3.18 ms`）满足默认 `detect_fps=5`（200 ms 预算）；USB 1280×720 整帧 `avg_detect≈58.6~61.7 ms` 也低于 200 ms 预算。仍属单场景短时功能验证，不代表长时间运行稳定性。

---

## 6. 解读与局限

### 6.1 如何解读这些数字

1. **LFW 是 1:1 验证协议，不是 1:N 门禁识别率。** LFW 的准确率回答的是“给定两张图是否为同一人”的能力，不含 1:N 检索、多人同框门控、通行权限、轨迹去重等门禁系统因素；它也不能代表摄像头距离、角度、光照、运动模糊等真实门禁场景。开放集实验（第 5.3 节）虽然用 LFW 模拟了 1:N（423 个注册身份 + 1,000 个陌生人查询），但 LFW 图像本身是新闻照片，注册图与查询图来自同一身份的不同照片、且未围绕门禁场景设计，结果只应看作**方法演示与相对比较**（例如质量门控前后对比），不能当作部署后的预期识别率。
2. **质量门控是精度与覆盖率的权衡。** 本次评测清楚展示了两面性：
   - 在本数据集上，质量门控去掉了低质量 / 多人脸 / 模糊的查询与注册图，使 LFW EER 从 0.0426 降至 0.0058，开放集 Rank-1 从未门控的 0.9637/0.9537 提升到 0.9989/0.9989，并消除了 0.9554/0.9680 这类高风险冒充分数；
   - 但同时覆盖率和底库可用率下降（LFW 可评估配对比例 99.4% → 58.4%；开放集覆盖的图片比例 99.77% → 77.24%，有模板的注册身份 reg1 422/423 → 332/423、reg3 423/423 → 419/423）。门禁场景下，被质量门控拒绝的注册照需要用户重拍，被拒绝的查询帧在连续视频流中会被后续帧补偿，因此离线评测中“被拒”不等于“不可用”，但要意识到其影响。运行时口径的失败原因以 `multiple_faces` 为主（LFW 78.3%、开放集 78.3%），主要来自 LFW 原始合影图，而非门禁单人人脸场景。
3. **0.45 阈值目前仍是占位值。** 在本 LFW 切分下，运行时口径的推荐阈值为 0.365（reg1，0.365 下 TAR 0.9862、FAR 0、误识别率 0.0006）与 0.482（reg3，0.482 下 TAR 0.9714、FAR 0、误识别率 0.0008）；0.45 位于两者之间，配置阈值下 reg1/reg3 的 FAR 均为 0、TAR 分别为 0.9412 / 0.9834。该结果**不构成将默认值改为某个固定值的依据**：推荐阈值随注册照数量与质量明显变化（reg1 与 reg3 相差约 0.12），且来自 LFW 非门禁场景与仅 423 个注册身份的子集，对特征模型版本与摄像头画面质量高度敏感。本次评测**未修改** `config/config.example.yaml` 的 0.45。
4. **跳过质量门控（`pure`）风险高，不可作为门禁口径。** `pure` 口径下低质量陌生人查询的 top1 冒充分数可达 0.9554/0.9680，与真匹配分数重叠，`safe=false`、无安全阈值；在配置阈值 0.45 下仍有 FAR 0.0020/0.0070 与误识别率 0.0051/0.0295（reg3 有 139 个真匹配被误识别为错误身份）。运行时质量门控把冒充分数上界压到 0.3153/0.4316，才使阈值判定具有可用的安全边界。
5. **GPU 加速结论成立的前提是正确加载 CUDA/cuDNN 运行库。** benchmark 的 GPU 组已核对 `actual_*_providers` 包含 `CUDAExecutionProvider`、`dropped_providers=[]`、`fell_back_to_cpu=false`，并以 ORT profiling 与 `nvidia-smi` 在 [docs/MODEL_WEIGHTS.md](MODEL_WEIGHTS.md) 第 7 章记录了独立旁证，排除了“会话列出 CUDA 但实际跑在 CPU”的静默回退。

### 6.2 已知的方法学差异与局限

1. **10 折交叉验证已与官方 View 2 分组一致（已修复）。**
   - 官方 View 2 的 10 折按 `pairs.txt` 自然分组：每折 600 行（300 同人 + 300 异人）。
   - 初版脚本以 `pairs.txt` 首行 `10 300` 中的 `300` 为每折步长（`fold = min(index // 300, 9) + 1`）分折，会把第 1、3、5、7、9 折全部分到同人配对、第 2、4、6、8 折全部分到异人配对、第 10 折吞掉剩余 3,300 对（1,500 同人 + 1,800 异人）。
   - 现已改为 `(index // (2 * per_fold)) % fold_count + 1`（每折连续 `2 × per_fold` 行：前 300 行同人、后 300 行异人），并补充回归单测；修复不影响配置阈值下的准确率、EER 与阈值扫描表，本次 SCRFD 重测的交叉验证数字为：`off` 合并准确率 0.9742 / 折均 0.9742（5,809/5,963），`runtime` 合并 0.9951 / 折均 0.9952（3,484/3,501）；各折测试对数 `off` 589~600、`runtime` 314~389。
   - 仍保留一条局限：交叉验证衡量的是**阈值选择泛化**（在其余 9 折上选阈值再应用于本折），不是重新训练模型；加上模型未在 LFW 上训练，其数值仍只作内部参考，不与文献中的 LFW 10 折交叉验证准确率直接对比。
2. **LFW 标注噪声**：官方勘误中的 6 对错标与 1 张错标身份图未修订（见 2.2 节），影响量级约 0.1%。
3. **切分与评估设计**：
   - 开放集实验中每个候选身份只取 1 或 3 张注册图、查询图与注册图来自同一照片集合；LFW 多数身份仅 1 张图，423 个可用身份占 5,749 个身份的 7.4%，结果对身份分布的代表性有限。
   - 脚本只评估单张图片的检测→对齐→嵌入，不含视频多帧确认、`recognition.interval_ms` 复用、轨迹去重与整帧门控等运行时逻辑的影响。
   - 陌生人查询来自未注册身份（5,326 个），与门禁中“从未登记过的人员”相似；但 LFW 的“陌生人”也包含与已注册者长相相似的困难样本，具体分布无法与真实场景一一对应。
4. **环境差异**：本次评测在 Windows 11 + Python 3.14.11 + `onnxruntime-gpu` 1.32.0 + 自备 CUDA 13 / cuDNN 9 wheel 下完成；CI 与部署目标是 Python 3.12 / Linux，CPU 与 GPU 的绝对耗时（尤其驱动、GPU 型号、内存带宽不同的机器）会有差异，本文数字不应直接套用到目标机。
5. **benchmark 取样**：仅 100 张 LFW 图片、单次运行、无重复统计置信区间；1 张图未嵌入；读图解码不计时。它适合比较 CPU/GPU 量级与验证 provider，不是严格的性能基准测试。
6. **暗光/低质量样本的限制**：SCRFD 对暗光、低头、戴眼镜且分辨率仅 640×480 的低质量样本（单帧探针最高检测分 0.3454，低于默认 `conf_threshold=0.5` 时 0 检出）会出现 0 检出；这与运行时质量门控的保守策略一致（看不清的脸不应被当作没看见而放行，而应直接拒绝并等待更高分辨率/更好光照的画面）。该限制在真实夜间/逆光门禁点位需通过补光、摄像头分辨率与安装角度解决，不能靠下调置信度阈值绕过。

### 6.3 尚未验证项

以下项目本次**未**覆盖，仍由 [issue #13](https://github.com/ZTxxxx42/face-access/issues/13) 跟踪（GitHub 仓库已由 `ZTxxxx42/yolo-face-access` 更名为 `ZTxxxx42/face-access`，链接指向新地址）：

- **真实 Linux 目标机**：systemd 双服务、`--extra gpu` 在 Linux 上的 CUDA/cuDNN 加载、驱动兼容性与 `SupplementaryGroups=video render` 设备权限；
- **真机 RTSP / IPC 摄像头联调**：取流、丢帧、夜间/逆光、运动模糊、摄像头安装高度与俯角对检测与识别的影响；
- **域内真实门禁样本的阈值校准**：在真实门禁点位采集注册照与查询帧（覆盖不同距离、姿态、光照、遮挡），按 DESIGN 5.10 流程重新评估并给出最终 `recognition.similarity_threshold`；
- **不同并发/长时间运行下的性能与内存稳定性**（本次 benchmark 为单进程离线测量；5.5 节的端到端验证为单场景短时功能验证）。

已由 5.5 节（2026-12-28，Windows 本机 SCRFD + ArcFace + `CUDAExecutionProvider` 真实双进程）覆盖、不再列为未验证项的内容：SCRFD / GPU 端到端验证（USB 摄像头 + file 源合成视频，模型实际启用 CUDA 且未回退，含 `model_loaded` 日志与 `/internal/health` 核对）；Web multipart 上传图片成功注册的真实端到端链路（7 次上传均返回 201 并触发底库重载，`gallery_state.version` 递增）；`person_disabled` 之外权限原因码的真实触发（`permission_not_yet_valid`、`permission_expired`、`out_of_schedule`、`multiple_faces`、`ambiguous_match`、`stranger` 与 `allowed`）。`liveness_failed` 因第一版按 ADR-0003 明确不做活体检测（`liveness.enabled=false`，noop）不在第一版范围内，不计为缺失项。

---

## 7. 结论与后续

以下结论基于 2026-12-28 SCRFD `det_500m.onnx` + ArcFace `w600k_mbf.onnx` 的实测结果（第 5.4 节端到端为旧 YOLO 历史记录，已单独标注；第 5.5 节为本机 SCRFD + GPU 端到端受控功能验证）。

1. **性能**：在本机（Windows 11 + RTX 4060 Laptop GPU 8 GB）上，GPU（`CUDAExecutionProvider`）已实测生效且未静默回退 CPU；640 输入下的人脸检测+对齐+嵌入合计约 16.7 ms/张（59.8 帧/秒），相对 CPU 的约 62.6 ms/张（16.0 帧/秒）提升约 3.7 倍（检测 3.1 倍、对齐+嵌入 6.1 倍）。CPU 路径均值 62.6 ms、p95 约 82.4 ms，可满足默认 `detect_fps: 5`（200 ms 预算）；GPU 路径余量充足。部署目标机（Linux）上仍需按 [README.md](../README.md)“GPU 组配置”完成驱动、运行库与设备权限验证。
2. **识别效果**：LFW 1:1 验证在 SCRFD 检测模型、本机权重与配置 0.45 下达到准确率 0.9368（标准口径）/ 0.9574（运行时质量门控口径），EER 0.0426 / 0.0058；10 折交叉验证（折划分符合官方 View 2 分组）的合并准确率为 0.9742 / 0.9951。开放集 1:N（423 个注册身份）运行时口径 Rank-1 为 0.9989 / 0.9989（reg1 / reg3），阈值 0.45 下 FAR 为 0、误识别率 ≤ 0.0008。该结果说明“SCRFD 检测 + 5 点对齐 + ArcFace 类 512 维嵌入”的链路在无约束人脸上可用，但**它不是门禁 1:N 识别率**，且运行时口径以拒绝约 23% 的图片为代价。
3. **质量门控是开放集识别的关键**：跳过质量门控时出现 0.9554/0.9680 的高分冒充分数、0.0020/0.0070 的 FAR 与 0.0051/0.0295 的误识别率，且无安全阈值；启用运行时质量门控后，0.45 阈值下 FAR 为 0、误识别率 ≤ 0.0008、Rank-1 0.9989，但会拒绝约 23% 的图片（其中约 78% 为多人脸），并降低注册图可用率（reg1 332/423、reg3 974/1,269 张）。实际部署应引导用户提供高质量注册照，并关注质量拒绝码的分布。
4. **阈值仍待真实场景校准**：在本 LFW 切分下运行时口径推荐阈值为 0.365（reg1）与 0.482（reg3），0.45 处于同一量级但在 reg3 下略低于推荐值；推荐阈值随注册照数量/质量变化明显。最终阈值必须在真实门禁点位的摄像头样本上重新校准（[docs/DESIGN.md](DESIGN.md) 第 5.10 节），并将结论与样本说明写入 `config.yaml` 注释和本文档。本次未改动 `config/config.example.yaml` 的默认值。
5. **端到端与低质量样本**：2026-12-28 已在 Windows 本机完成 SCRFD + ArcFace + CUDA 的端到端功能验证（第 5.5 节）：模型实际启用 `CUDAExecutionProvider`（`dropped_providers=[]`）；USB 摄像头 1280×720 进入 `streaming`（约 15 fps、`reconnects_total=0`）并自动抓拍落库 stranger 事件；multipart 上传注册返回 201 且底库重载；file 源合成视频覆盖除 `liveness_failed`（第一版不做活体检测）外全部原因码并落库事件与抓拍图。受控同图/近同图场景相似度为 0.9525~0.9766、陌生人 0.159~0.1741，仅说明链路与阈值判定工作正常，**不代表**真实门禁跨姿态/光照/距离的相似度分布。历史记录（2026-12-26 旧 YOLO 检测 + USB 摄像头、CPU 路径，第 5.4 节）中同一人同一机位相似度在 0.4094~0.9529 间波动，0.4094 低于 0.45 被判为陌生人，仍说明 0.45 需要真实场景标定与多模板注册。SCRFD 对 640×480 暗光/低头/戴眼镜探针帧最高检测分 0.3454（默认 0.5 阈值下 0 检出），属低质量门控预期行为；采集应使用 1280×720 等分辨率并保证人脸 ≥ 80 px 与充足光照。
6. **后续待办**：
   - 在真实门禁点位采集注册照与查询帧完成域内阈值校准，并补充真机 RTSP/IPC 摄像头与真实 Linux 目标机联调后的端到端实测与长时间稳定性记录（见 6.3 节）；本机 SCRFD + GPU 受控端到端功能验证（5.5 节）已完成；
   - 若评测需要覆盖视频帧，可扩展脚本支持从本地视频或画面序列抽样，或在目标机上直接运行 open-set 口径；
   - 其余安全与合规要求不变：LFW 数据、切分清单、评测 JSON 与权重均在仓库外，不入库、不再分发；引用 LFW 时请使用 2.3 节的论文引用。
