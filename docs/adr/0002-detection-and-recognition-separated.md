# 人脸检测与身份识别分离：YOLO 检测 + 独立 ArcFace 特征模型

> **状态：已被 [ADR-0007](0007-scrfd-arcface-detection.md) 修订（2026-12-28）。** 本条目确立的“人脸检测与身份识别分离、各自独立端口、自行编排对齐与比对”原则继续有效；仅检测模型选型由 YOLO（yolov8n-face / yolo11n-face）改为 InsightFace SCRFD（`det_500m.onnx`，与 `w600k_mbf.onnx` 同属官方 `buffalo_sc` 组合）。原“否决 InsightFace 一体化方案”的理由相应更新为“只借用官方权重，不引入 InsightFace 黑盒运行时”，分离原则不变。以下为 2026-12-22 原始记录。

YOLO 只负责**人脸检测**，使用人脸专用权重（yolov8n-face / yolo11n-face）；身份识别由独立的轻量 ArcFace 类人脸特征模型完成，经五点关键点对齐后提取特征向量，与**人脸底库**做余弦相似度最近邻比对，采用开放集策略（低于阈值判为陌生人）。

## Considered Options

- 使用 InsightFace 一体化方案（SCRFD + ArcFace）：更省事，但检测部分不再是 YOLO，且流水线成为黑盒。
- 只用 YOLO：无法完成“这是谁”的身份识别，不满足门禁场景。
