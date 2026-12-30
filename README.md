# SCRFD + ArcFace 门禁人脸识别系统（face-access）

> **用途声明**：本项目仅用于个人学习与工程实践（非商业用途）。仓库代码采用 MIT 许可；模型权重（InsightFace `buffalo_sc.zip` 中的 SCRFD `det_500m.onnx` 与 ArcFace `w600k_mbf.onnx`）**不随仓库分发**，商用前请自行核实其许可，详见 [ADR-0006](docs/adr/0006-model-weights-license.md)。

在边缘设备上运行的**门禁人脸识别系统**：接入 IPC 摄像头（RTSP）/ USB 摄像头实时视频或图片，完成人脸检测、1:N 身份识别、通行决策、通行记录与人员管理，以无人值守双进程服务运行。

> 项目曾用名 `yolo-face-access`；v2.0.0 起检测模型由 YOLO 切换为 InsightFace SCRFD（`det_500m.onnx`），模型清单升至 schema v2，详见 [CHANGELOG.md](CHANGELOG.md)。

## 核心特性

- **检测与识别分离**：InsightFace SCRFD（`det_500m`）检测人脸与五点关键点，独立 ArcFace 模型（`w600k_mbf`）提取 512 维特征做开放集 1:N 匹配。
- **多帧确认去重**：纯 NumPy ByteTrack（卡尔曼滤波 + 两阶段 IoU 匹配），同一轨迹只触发一次通行事件，并有身份冷却时间兜底。
- **通行权限与整帧门控**：支持有效期与按星期跨午夜时段；仅当画面中恰有唯一已登记且权限通过的人员才放行，其余记录明确拒绝原因码。
- **双进程运行时**：推理服务独占摄像头（仅绑定 `127.0.0.1:8100`）；Web 管理服务（`0.0.0.0:8000`）提供 API 与 Vue 3 SPA，共享 SQLite（WAL）与媒体目录。
- **数据保留与清理**：每日定时清理过期通行事件与抓拍图，并支持在管理后台手动单条/批量删除通行记录（同步清理抓拍图）；人员仅支持停用，不物理删除。

## 已知边界（第一版范围）

- 不做活体检测、不直接驱动电锁/韦根硬件（已预留 `LivenessChecker` 与 `AccessActuator` 接口）。
- 默认面向受信任局域网 HTTP 运行；公网或不可信网络请参考 [部署与运维文档](docs/DEPLOYMENT.md) 前置 HTTPS 反代。
- 默认相似度阈值 `0.45` 为经验占位值，上线前需在真实门禁样本上重新校准（评测记录见 [docs/EVALUATION.md](docs/EVALUATION.md)）。

## 开发状态

当前版本 **v2.1.0**（变更记录见 [CHANGELOG.md](CHANGELOG.md)），已完成 M0 ~ M7 全部软件实现、CI、SCRFD + ArcFace 离线评测与 Windows 11 + RTX 4060 GPU 双进程端到端功能验证。

- **待真机验证项**（见仓库 issue #13）：真实 RTSP/IPC 摄像头联调、真实门禁样本阈值校准、真实 Linux 目标机 systemd 启动验证。

## 模型权重与离线评测

模型权重不随仓库分发。请按 [docs/MODEL_WEIGHTS.md](docs/MODEL_WEIGHTS.md) 放置 `det_500m.onnx` 与 `w600k_mbf.onnx`、生成 schema v2 的 `models/manifest.json` 并校验：

```bash
uv run python scripts/verify_models.py --runtime
uv run pytest -m models tests/unit/inference/test_models_smoke.py -v
```

离线评测脚本 `scripts/evaluate_recognition.py` 支持 `lfw-verify`（1:1 验证）、`open-set`（开放集 1:N）与 `benchmark`（CPU/GPU 基准）：

```bash
uv run python scripts/evaluate_recognition.py lfw-verify --dataset-dir <LFW 目录> --json-out <输出.json>
uv run python scripts/evaluate_recognition.py open-set --dataset-dir <数据集目录> --register-count 1 --json-out <输出.json>
uv run python scripts/evaluate_recognition.py benchmark --dataset-dir <数据集目录> --samples 100 --json-out <输出.json>
```

SCRFD + ArcFace 实测摘要（Windows 11 + RTX 4060 Laptop，详见 [docs/EVALUATION.md](docs/EVALUATION.md)）：LFW 1:1 开启质量门控准确率 `0.9574` / EER `0.0058`（10 折 pooled `0.9951`）；开放集 1:N 开启质量门控 Rank-1 `0.9989`；单张耗时 CPU `62.57 ms`（15.98 fps）→ GPU `16.72 ms`（59.8 fps，约 3.7× 加速）。

## 本地开发一键启动（Windows）

仓库提供 PowerShell 脚本 `scripts/start.ps1`，按正确顺序启动双进程（先 Web 迁移并就绪，再启推理），默认使用高位端口 `18000` / `18100`、自动前置 CUDA 运行库到 `PATH`、首次启动自动生成随机管理员口令，日志写入 `%TEMP%\face-access-run\`：

```powershell
# 前置：uv sync --extra gpu（或 cpu）、frontend 下 npm ci && npm run build、
#       models/ 权重与 manifest.json、config/config.yaml（模板为 config.example.yaml）

.\scripts\start.ps1                 # 启动并等待就绪
.\scripts\start.ps1 -Status         # 查看状态
.\scripts\start.ps1 -Stop           # 停止
.\scripts\start.ps1 -Restart        # 重启
```

可选参数：`-WebPort`、`-InferencePort`、`-Config <路径>`、`-InitialPassword <口令>`（≥ 10 字符）、`-TimeoutSeconds`（默认 90）。

## Linux 生产部署

Linux 边缘设备 systemd 双进程部署、升级顺序、GPU 组配置、运维命令与 Nginx HTTPS 反向代理指引，见 **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)** 与 [`deploy/`](deploy/)。

## 文档索引

| 文档 | 说明 |
| --- | --- |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | Linux systemd 部署、升级顺序、GPU 配置与 HTTPS 反向代理 |
| [docs/MODEL_WEIGHTS.md](docs/MODEL_WEIGHTS.md) | 模型权重获取、schema v2 清单填写与校验排障 |
| [docs/EVALUATION.md](docs/EVALUATION.md) | 离线识别评测记录、CPU/GPU 基准与端到端实测 |
| [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md) | 业务流程演示指南（非技术人员版） |
| [docs/DESIGN.md](docs/DESIGN.md) | 系统设计文档（架构、数据模型、接口与规则） |
| [CONTRIBUTING.md](CONTRIBUTING.md) | 开发环境搭建、常用命令、分层铁律与测试规范 |
| [GLOSSARY.md](GLOSSARY.md) | 领域术语表 |
| [docs/adr/](docs/adr/) / [docs/diagrams/](docs/diagrams/) | 架构决策记录（ADR-0001 ~ ADR-0007）与架构图 |

## 许可

代码以 [MIT License](LICENSE) 发布；模型权重不包含在本仓库内，受其各自许可约束。
