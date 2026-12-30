# 部署与运维（Linux 边缘设备）

系统面向 Linux 边缘设备部署，由两个 systemd 服务组成（`face-access-web.service` 与 `face-access-inference.service`），共用服务用户 `faceaccess` 与同一 SQLite 数据库。部署前请先阅读 [docs/DESIGN.md](DESIGN.md) 第 2.5 节与第 9.6 节；unit 文件位于 [`deploy/systemd/`](../deploy/systemd/)，环境变量模板见 [`deploy/face-access.env.example`](../deploy/face-access.env.example)。

> 注册照、抓拍图与人脸特征向量属于个人敏感信息：系统仅应在受信任局域网内运行，部署者应遵守当地个人信息保护要求（告知、最小化、按保留期自动删除）。

## 1. 目标主机准备

目录与权限约定：

```text
/opt/face-access/                 # 代码、.venv、models/、frontend/dist/（root 所有，faceaccess 只读可执行）
/etc/face-access/config.yaml      # 主配置（root:faceaccess，640）
/etc/face-access/face-access.env  # 环境变量（root:faceaccess，600）
/var/lib/face-access/             # 数据目录：face_access.db、media/（faceaccess:faceaccess，750，可写）
```

目标机需先安装 uv（Python 由 uv 管理）。

**服务用户**（USB 摄像头需要 `video` 组；系统用户、不可登录）：

```bash
sudo useradd --system --no-create-home --shell /usr/sbin/nologin --groups video faceaccess
# 若用户已存在：sudo usermod -aG video faceaccess
```

**代码、依赖与前端构建产物**（`/opt/face-access` 对服务用户保持只读）：

```bash
sudo install -d -m 755 -o root -g root /opt/face-access
sudo git clone <仓库地址> /opt/face-access
cd /opt/face-access
sudo uv sync --extra cpu --no-dev --frozen        # GPU 主机用 --extra gpu（与 cpu 互斥）

cd /opt/face-access/frontend && npm ci && npm run build
sudo chown -R root:root /opt/face-access
sudo chmod -R a+rX /opt/face-access
```

**数据目录、配置与模型权重**：

```bash
sudo install -d -m 750 -o faceaccess -g faceaccess /var/lib/face-access
sudo install -d -m 750 -o root -g faceaccess /etc/face-access
sudo install -m 640 -o root -g faceaccess /opt/face-access/config/config.example.yaml /etc/face-access/config.yaml
sudo install -d -m 755 -o root -g root /opt/face-access/models
# 放入 det_500m.onnx、w600k_mbf.onnx 与 schema v2 的 manifest.json（权限 644，属主 root）
```

`/etc/face-access/config.yaml` 至少确认以下绝对路径（相对路径按配置文件所在目录解析）：

```yaml
app:
  data_dir: /var/lib/face-access
  models_dir: /opt/face-access/models
web:
  static_dir: /opt/face-access/frontend/dist
camera:
  source_type: rtsp          # rtsp / usb / file；RTSP 地址与口令通过环境变量提供
logging:
  file: null                 # 默认写 stdout 由 journald 收集
admin:
  initial_password: null     # 初始口令仅通过环境变量提供
```

**环境变量文件**（权限必须 600）：

```bash
sudo install -m 600 -o root -g faceaccess /opt/face-access/deploy/face-access.env.example /etc/face-access/face-access.env
sudo editor /etc/face-access/face-access.env
```

按注释填入 `FACE_ACCESS_CONFIG`、`FACE_ACCESS__APP__DATA_DIR`、`FACE_ACCESS__ADMIN__INITIAL_PASSWORD`（≥ 10 字符，未提供时 Web 拒绝启动）及 `FACE_ACCESS__CAMERA__RTSP__URL`。首次登录管理后台并完成强制改密后，建议删除环境变量中的初始口令行。

**安装并启动 systemd 服务**（必须先 Web 后推理）：

```bash
sudo install -m 644 -o root -g root /opt/face-access/deploy/systemd/face-access-web.service /etc/systemd/system/
sudo install -m 644 -o root -g root /opt/face-access/deploy/systemd/face-access-inference.service /etc/systemd/system/
sudo systemctl daemon-reload

sudo systemctl enable --now face-access-web.service
curl -fsS http://127.0.0.1:8000/api/healthz
sudo systemctl enable --now face-access-inference.service
```

Web 启动时独占执行 Alembic 迁移与管理员初始化；推理服务仅校验 schema 与模型清单。若推理服务触发 `StartLimit`，先修复 Web 再执行 `sudo systemctl reset-failed face-access-inference.service && sudo systemctl start face-access-inference.service`。

## 2. 升级顺序

迁移只向前，升级前先备份数据库与配置：

```bash
sudo sqlite3 /var/lib/face-access/face_access.db ".backup '/var/backups/face-access-$(date +%F).db'"
sudo cp -a /etc/face-access/config.yaml /etc/face-access/face-access.env /var/backups/
```

```bash
# 1. 先停推理后停 Web
sudo systemctl stop face-access-inference.service face-access-web.service

# 2. 更新代码、依赖与前端构建
cd /opt/face-access && sudo git pull --ff-only
sudo uv sync --extra cpu --no-dev --frozen        # CPU/GPU 切换时先删除 .venv/
cd /opt/face-access/frontend && npm ci && npm run build
sudo chown -R root:root /opt/face-access && sudo chmod -R a+rX /opt/face-access

# 3. 如有 unit 改动则重新复制并 daemon-reload，随后先启 Web 确认健康再启推理
sudo systemctl start face-access-web.service
curl -fsS http://127.0.0.1:8000/api/healthz
sudo systemctl start face-access-inference.service
sudo journalctl -u face-access-web -u face-access-inference -n 100 --no-pager
```

- **破坏性变更提示**：替换特征模型（embedder）后需重新注册全部人脸模板；从 v1.0.0（YOLO）升级到 v2.0.0（SCRFD）需删除旧 YOLO 权重，放置 `det_500m.onnx` 并按 [docs/MODEL_WEIGHTS.md](MODEL_WEIGHTS.md) 重写 schema v2 清单后运行 `uv run python scripts/verify_models.py --runtime`。

## 3. GPU 组配置

- **x86 + NVIDIA（`onnxruntime-gpu` / `CUDAExecutionProvider`）**：
  - 使用 `uv sync --extra gpu`（与 `--extra cpu` 互斥），确保驱动与 CUDA/cuDNN 运行库匹配并在服务环境中配置 `LD_LIBRARY_PATH`。**缺失 cuDNN 时不会静默回退 CPU**，首次推理失败会导致推理服务启动失败。
  - 配置 `models.providers_priority: ["CUDAExecutionProvider", "CPUExecutionProvider"]`。
  - 在 `face-access-inference.service` 中设置 `SupplementaryGroups=video render`（勿加 `PrivateDevices=yes`），确保 `/dev/nvidia*` 对 `faceaccess` 可读写。
  - 通过 `journalctl -u face-access-inference -g model_loaded` 或 `http://127.0.0.1:8100/internal/health` 确认实际生效的 providers。
- **Jetson Orin**：同样配置 `SupplementaryGroups=video render`，并安装匹配 JetPack/L4T 版本的 `onnxruntime-gpu` wheel。
- **RK3588 / 无 GPU 主机**：保持 `--extra cpu` 与默认 unit 配置。
- **文件日志**：若启用 `logging.file: /var/log/face-access/face-access.log`，需创建目录（`faceaccess:faceaccess` 750）并在两个 unit 的 `ReadWritePaths` 中追加 `/var/log/face-access`。

## 4. 常用运维命令

```bash
systemctl status face-access-web.service face-access-inference.service
sudo journalctl -u face-access-web -u face-access-inference -f
curl -fsS http://127.0.0.1:8000/api/healthz
curl -sS http://127.0.0.1:8100/internal/health | /opt/face-access/.venv/bin/python -m json.tool
sudo timedatectl set-timezone Asia/Shanghai
```

- **保留期清理**：Web 服务每日 `03:00`（`retention.cleanup_time`）自动清理过期通行事件（默认 90 天）与抓拍图（默认 30 天），亦可在管理界面或 `POST /api/system/retention/run` 手动触发。
- **备份**：每日使用 `sqlite3 face_access.db ".backup ..."` 备份数据库，并妥善备份 `/etc/face-access/`（注意权限收紧）。

## 5. 反向代理与 HTTPS（可选）

若局域网不可信或需经公网访问，请前置 TLS 反向代理（如 nginx）：

1. 同机反代时，设置 `FACE_ACCESS__WEB__HOST=127.0.0.1` 与 `FACE_ACCESS__WEB__SESSION__SECURE=true` 并重启 Web。
2. 透传 `Host`、`X-Forwarded-For`、`X-Forwarded-Proto`；MJPEG 预览流（`/api/preview/*`）建议关闭 `proxy_buffering`。
3. 跨机反代时，在 `face-access-web.service` 中设置 `Environment=FORWARDED_ALLOW_IPS=<反代主机IP>`（切勿设为 `*`），避免所有请求共享限流计数。
