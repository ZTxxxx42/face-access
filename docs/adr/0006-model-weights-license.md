# 模型权重不入库，仓库代码 MIT，接受候选权重的许可边界

> **状态：已修订（2026-12-28，配合 [ADR-0007](0007-scrfd-arcface-detection.md)）。** 检测模型由 YOLO 切换为 InsightFace SCRFD `det_500m.onnx`、特征模型为 InsightFace ArcFace `w600k_mbf.onnx`，二者同属官方 `buffalo_sc` 发行包（`https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip`）。以下正文按新权重组合更新；原先关于 Ultralytics 系 `yolo*n-face`（AGPL-3.0）的记载保留在 Considered Options 中作为历史与对照。

仓库代码采用 MIT 许可证；人脸检测与特征提取的预训练权重——检测为 InsightFace SCRFD `det_500m.onnx`、特征为 InsightFace ArcFace `w600k_mbf.onnx`（官方 `buffalo_sc` 配套组合，官方可能标注仅限非商业研究用途）——**不提交入库**，由部署者通过 `models/manifest.json`（schema v2）自行下载或放置并校验 sha256。README 显著声明权重的来源许可与"本项目仅用于个人学习、非商业用途"范围。仓库代码本身仍为 MIT，不因权重切换而改变。

## Considered Options

- 立即改用 MIT/Apache/BSD 许可的替代权重：许可最干净，但会偏离“检测与特征使用 InsightFace 官方同套组合”的选型（ADR-0007），且质量与资料成熟度需重新评估。未采纳。
- 将仓库许可证改为 AGPL-3.0：原为与 Ultralytics 系 `yolo*n-face` 权重（AGPL-3.0）保持一致；切换为 InsightFace 权重后该理由不再成立，且仍限制学习项目引入其他 MIT 代码与使用方式。未采纳，代码保持 MIT。

## Consequences

商用、对外分发或对外提供服务前，必须重新核实每个权重的许可，替换为许可兼容的权重或取得授权，并新写 ADR 取代本条目。权重的来源、sha256 与许可见 `docs/MODEL_WEIGHTS.md` 与 `models/manifest.example.json`。
