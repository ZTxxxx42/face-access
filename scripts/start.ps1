<#
.SYNOPSIS
    Windows 本地开发一键启动 face-access（Web 管理服务 + 推理服务）。

.DESCRIPTION
    按正确顺序启动双进程：先启动 Web 管理服务（独占 Alembic 迁移与管理员初始化），
    待 /api/healthz 就绪后再启动推理服务（校验 schema 版本与模型清单）。
    脚本会自动：
      - 将 models 目录外的 CUDA 运行库目录前置到 PATH（若存在）
      - 覆盖端口为高位端口（默认 Web 18000 / 推理 18100），避开 Windows 排除端口段
      - 首次启动且未提供初始口令时自动生成随机初始口令（仅首次初始化管理员有效）
      - 日志写入 %TEMP%\face-access-run\
      - 等待 Web 与推理服务就绪后打印访问地址、PID、日志路径

    生产环境（Linux + systemd）请按 README.md“部署与运维”部署，不要使用本脚本。

.PARAMETER WebPort
    Web 管理服务端口，默认 18000（须与 -Stop / -Status 使用同一值）。

.PARAMETER InferencePort
    推理服务端口，默认 18100（须与 -Stop / -Status 使用同一值）。

.PARAMETER Config
    配置文件路径（默认 config\config.yaml，或外部已设置的 FACE_ACCESS_CONFIG）。

.PARAMETER InitialPassword
    初始管理员口令（≥ 10 字符，仅首次初始化管理员时生效）。
    未提供且未设置 FACE_ACCESS__ADMIN__INITIAL_PASSWORD 时自动生成随机口令。

.PARAMETER Stop
    停止两个服务（按端口查找监听进程并结束）。

.PARAMETER Restart
    先停止再重新启动。

.PARAMETER Status
    查看两个服务的运行状态与健康检查结果。

.PARAMETER TimeoutSeconds
    等待单个服务就绪的最长秒数，默认 90。

.EXAMPLE
    .\scripts\start.ps1

.EXAMPLE
    .\scripts\start.ps1 -Stop

.EXAMPLE
    .\scripts\start.ps1 -Restart
#>
[CmdletBinding()]
param(
    [int]$WebPort = 18000,
    [int]$InferencePort = 18100,
    [string]$Config = "",
    [string]$InitialPassword = "",
    [switch]$Stop,
    [switch]$Restart,
    [switch]$Status,
    [int]$TimeoutSeconds = 90
)

$ErrorActionPreference = "Stop"

$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $repo

$python = Join-Path $repo ".venv\Scripts\python.exe"
$runDir = Join-Path $env:TEMP "face-access-run"
$webOutLog = Join-Path $runDir "web.out.log"
$webErrLog = Join-Path $runDir "web.err.log"
$infOutLog = Join-Path $runDir "inference.out.log"
$infErrLog = Join-Path $runDir "inference.err.log"
$webLauncherPidFile = Join-Path $runDir "web.launcher.pid"
$infLauncherPidFile = Join-Path $runDir "inference.launcher.pid"

function Get-ListeningPid {
    param([int]$Port)
    $found = netstat -ano -p tcp | Select-String -Pattern "^\s*TCP\s+\S+:$Port\s+\S+\s+LISTENING\s+(\d+)\s*$"
    if ($found) {
        return [int]$found[0].Matches[0].Groups[1].Value
    }
    return $null
}

function Stop-PortService {
    param([int]$Port, [string]$Name, [string]$LauncherPidFile)
    $stopped = $false
    $listenPid = Get-ListeningPid -Port $Port
    if ($listenPid) {
        Stop-Process -Id $listenPid -Force -ErrorAction SilentlyContinue
        Write-Host "  已停止 $Name（PID $listenPid，端口 $Port）"
        $stopped = $true
        for ($i = 0; $i -lt 20; $i++) {
            if (-not (Get-ListeningPid -Port $Port)) { break }
            Start-Sleep -Milliseconds 250
        }
    }
    if ($LauncherPidFile -and (Test-Path -LiteralPath $LauncherPidFile)) {
        $launcherPid = (Get-Content -LiteralPath $LauncherPidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($launcherPid) {
            Stop-Process -Id ([int]$launcherPid) -Force -ErrorAction SilentlyContinue
        }
        Remove-Item -LiteralPath $LauncherPidFile -ErrorAction SilentlyContinue
    }
    if (-not $stopped) {
        Write-Host "  $Name 未在端口 $Port 运行"
    }
}

function Stop-AllServices {
    Write-Host "停止 face-access 服务..."
    Stop-PortService -Port $InferencePort -Name "推理服务" -LauncherPidFile $infLauncherPidFile
    Stop-PortService -Port $WebPort -Name "Web 管理服务" -LauncherPidFile $webLauncherPidFile
}

function Get-JsonOrNull {
    param([string]$Url)
    try {
        return Invoke-RestMethod -Uri $Url -TimeoutSec 2 -ErrorAction Stop
    } catch {
        return $null
    }
}

function Show-LogTail {
    param([string]$Title, [string]$Path)
    if (Test-Path -LiteralPath $Path) {
        $lines = Get-Content -LiteralPath $Path -Tail 20 -ErrorAction SilentlyContinue
        if ($lines) {
            Write-Host "--- $Title（最后 20 行）---" -ForegroundColor DarkYellow
            $lines | ForEach-Object { Write-Host "  $_" }
        }
    }
}

function Start-FaceAccessProcess {
    param([string]$Module, [string]$OutLog, [string]$ErrLog)
    Remove-Item -LiteralPath $OutLog, $ErrLog -ErrorAction SilentlyContinue
    return Start-Process -FilePath $python -ArgumentList "-m", $Module `
        -WorkingDirectory $repo `
        -RedirectStandardOutput $OutLog `
        -RedirectStandardError $ErrLog `
        -PassThru -WindowStyle Hidden
}

# ---------------------------------------------------------------------------
# -Status / -Stop / -Restart 分支
# ---------------------------------------------------------------------------
if ($Status) {
    $webPid = Get-ListeningPid -Port $WebPort
    $infPid = Get-ListeningPid -Port $InferencePort
    Write-Host "Web 管理服务（端口 $WebPort）: $(if ($webPid) { "运行中 PID=$webPid" } else { '未运行' })"
    if ($webPid) {
        $health = Get-JsonOrNull "http://127.0.0.1:$WebPort/api/healthz"
        Write-Host "  healthz: $(if ($health) { $health.status } else { '无响应' })"
    }
    Write-Host "推理服务（端口 $InferencePort）: $(if ($infPid) { "运行中 PID=$infPid" } else { '未运行' })"
    if ($infPid) {
        $health = Get-JsonOrNull "http://127.0.0.1:$InferencePort/internal/health"
        if ($health) {
            Write-Host "  status=$($health.status)  camera=$($health.camera.state)  frames_processed=$($health.pipeline.frames_processed)"
        } else {
            Write-Host "  internal/health: 无响应"
        }
    }
    exit 0
}

if ($Stop -or $Restart) {
    Stop-AllServices
    if ($Stop -and -not $Restart) {
        Write-Host "已停止。"
        exit 0
    }
}

# ---------------------------------------------------------------------------
# 前置检查
# ---------------------------------------------------------------------------
if (-not (Test-Path -LiteralPath $python)) {
    Write-Host "错误：未找到虚拟环境 $python" -ForegroundColor Red
    Write-Host "请先在仓库根目录执行：uv sync --extra gpu（或 --extra cpu，二者互斥）"
    exit 1
}

if ($Config) {
    if (-not (Test-Path -LiteralPath $Config)) {
        Write-Host "错误：配置文件不存在：$Config" -ForegroundColor Red
        exit 1
    }
    $env:FACE_ACCESS_CONFIG = (Resolve-Path -LiteralPath $Config).Path
}

$isDefaultConfig = -not $Config -and -not $env:FACE_ACCESS_CONFIG
$effectiveConfig = if ($Config) {
    $env:FACE_ACCESS_CONFIG
} elseif ($env:FACE_ACCESS_CONFIG) {
    $env:FACE_ACCESS_CONFIG
} else {
    Join-Path $repo "config\config.yaml"
}
if (-not (Test-Path -LiteralPath $effectiveConfig)) {
    Write-Host "错误：配置文件不存在：$effectiveConfig" -ForegroundColor Red
    Write-Host "请复制模板：Copy-Item config\config.example.yaml config\config.yaml，然后按需修改"
    exit 1
}

if ($isDefaultConfig) {
    if (-not (Test-Path -LiteralPath (Join-Path $repo "models\manifest.json"))) {
        Write-Host "错误：未找到 models\manifest.json（模型权重与清单不入库）" -ForegroundColor Red
        Write-Host "请按 docs/MODEL_WEIGHTS.md 准备权重与清单后再启动"
        exit 1
    }
    if (-not (Test-Path -LiteralPath (Join-Path $repo "frontend\dist\index.html"))) {
        Write-Host "错误：未找到前端构建产物 frontend\dist\index.html" -ForegroundColor Red
        Write-Host "请先构建前端：cd frontend; npm ci; npm run build"
        exit 1
    }
}

$occupiedWeb = Get-ListeningPid -Port $WebPort
$occupiedInf = Get-ListeningPid -Port $InferencePort
if ($occupiedWeb) {
    Write-Host "错误：Web 端口 $WebPort 已被占用（PID $occupiedWeb）。" -ForegroundColor Red
    Write-Host "若为已启动的 face-access 服务，请使用 -Restart 重启或 -Stop 停止；否则请用 -WebPort 指定其他端口。"
    exit 1
}
if ($occupiedInf) {
    Write-Host "错误：推理端口 $InferencePort 已被占用（PID $occupiedInf）。" -ForegroundColor Red
    Write-Host "若为已启动的 face-access 服务，请使用 -Restart 重启或 -Stop 停止；否则请用 -InferencePort 指定其他端口。"
    exit 1
}

# ---------------------------------------------------------------------------
# 环境准备（子进程继承当前进程环境变量）
# ---------------------------------------------------------------------------
$cudaBin = Join-Path $env:LOCALAPPDATA "face-access\cuda13\bin"
if (Test-Path -LiteralPath $cudaBin) {
    $env:PATH = "$cudaBin;$env:PATH"
}

$env:FACE_ACCESS__WEB__PORT = "$WebPort"
$env:FACE_ACCESS__INFERENCE__PORT = "$InferencePort"
$env:FACE_ACCESS__INFERENCE__INTERNAL_BASE_URL = "http://127.0.0.1:$InferencePort"

$passwordSource = "none"
if ($InitialPassword) {
    $env:FACE_ACCESS__ADMIN__INITIAL_PASSWORD = $InitialPassword
    $passwordSource = "provided"
} elseif ($env:FACE_ACCESS__ADMIN__INITIAL_PASSWORD) {
    $passwordSource = "env"
} else {
    $generated = (& $python -c "import secrets; print('Fa-' + secrets.token_urlsafe(9))").Trim()
    $env:FACE_ACCESS__ADMIN__INITIAL_PASSWORD = $generated
    $passwordSource = "generated"
}

# 启动前配置自检（失败直接给出配置错误）
$prevPref = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$webCheckOut = (& $python -m face_access.web --check-config 2>&1 | Out-String)
$webCheckCode = $LASTEXITCODE
if ($webCheckCode -eq 0) {
    $infCheckOut = (& $python -m face_access.inference --check-config 2>&1 | Out-String)
    $infCheckCode = $LASTEXITCODE
} else {
    $infCheckOut = ""
    $infCheckCode = 0
}
$ErrorActionPreference = $prevPref
if ($webCheckCode -ne 0) {
    Write-Host "错误：Web 配置校验失败：" -ForegroundColor Red
    Write-Host $webCheckOut
    exit 1
}
if ($infCheckCode -ne 0) {
    Write-Host "错误：推理服务配置校验失败：" -ForegroundColor Red
    Write-Host $infCheckOut
    exit 1
}

New-Item -ItemType Directory -Force -Path $runDir | Out-Null
Remove-Item -LiteralPath $webLauncherPidFile, $infLauncherPidFile -ErrorAction SilentlyContinue

# ---------------------------------------------------------------------------
# 1) 启动 Web 管理服务
# ---------------------------------------------------------------------------
Write-Host "[1/2] 启动 Web 管理服务（端口 $WebPort）..."
$webProc = Start-FaceAccessProcess -Module "face_access.web" -OutLog $webOutLog -ErrLog $webErrLog
$webProc.Id | Set-Content -LiteralPath $webLauncherPidFile

$deadline = (Get-Date).AddSeconds($TimeoutSeconds)
$webReady = $false
while ((Get-Date) -lt $deadline) {
    if ($webProc.HasExited) { break }
    $health = Get-JsonOrNull "http://127.0.0.1:$WebPort/api/healthz"
    if ($health -and $health.status -eq "ok") {
        $webReady = $true
        break
    }
    Start-Sleep -Milliseconds 500
}
if (-not $webReady) {
    Write-Host "错误：Web 管理服务在 $TimeoutSeconds 秒内未就绪。" -ForegroundColor Red
    Show-LogTail "web.out.log" $webOutLog
    Show-LogTail "web.err.log" $webErrLog
    Stop-AllServices
    exit 1
}
Write-Host "      Web 就绪：http://127.0.0.1:$WebPort/api/healthz"

# ---------------------------------------------------------------------------
# 2) 启动推理服务
# ---------------------------------------------------------------------------
Write-Host "[2/2] 启动推理服务（端口 $InferencePort）..."
$infProc = Start-FaceAccessProcess -Module "face_access.inference" -OutLog $infOutLog -ErrLog $infErrLog
$infProc.Id | Set-Content -LiteralPath $infLauncherPidFile

$deadline = (Get-Date).AddSeconds($TimeoutSeconds)
$infHealth = $null
while ((Get-Date) -lt $deadline) {
    if ($infProc.HasExited) { break }
    $infHealth = Get-JsonOrNull "http://127.0.0.1:$InferencePort/internal/health"
    if ($infHealth) { break }
    Start-Sleep -Milliseconds 500
}
if (-not $infHealth) {
    Write-Host "错误：推理服务在 $TimeoutSeconds 秒内未就绪。" -ForegroundColor Red
    Show-LogTail "inference.out.log" $infOutLog
    Show-LogTail "inference.err.log" $infErrLog
    Stop-AllServices
    exit 1
}

# 推理服务 HTTP 已就绪；再稍等摄像头进入 streaming（不强制，超时仅提示）
$camDeadline = (Get-Date).AddSeconds(20)
while ((Get-Date) -lt $camDeadline) {
    if (-not $infHealth -or $infHealth.camera.state -ne "streaming") {
        if ($infProc.HasExited) { break }
        Start-Sleep -Milliseconds 500
        $infHealth = Get-JsonOrNull "http://127.0.0.1:$InferencePort/internal/health"
    } else {
        break
    }
}

# ---------------------------------------------------------------------------
# 汇总输出
# ---------------------------------------------------------------------------
$webListenPid = Get-ListeningPid -Port $WebPort
$infListenPid = Get-ListeningPid -Port $InferencePort
$adminInitialized = $false
if (Test-Path -LiteralPath $webOutLog) {
    $adminInitialized = Select-String -LiteralPath $webOutLog -SimpleMatch '"admin_initialized"' -Quiet
}

Write-Host ""
Write-Host "face-access 已启动" -ForegroundColor Green
Write-Host "  Web 管理服务 : http://127.0.0.1:$WebPort  (PID $webListenPid)"
Write-Host "  推理服务     : http://127.0.0.1:$InferencePort/internal/health  (PID $infListenPid)"
$camState = if ($infHealth) { $infHealth.camera.state } else { "unknown" }
$modelsInfo = if ($infHealth -and $infHealth.models.detector) { "$($infHealth.models.detector.id) + $($infHealth.models.embedder.id)" } else { "unknown" }
Write-Host "  摄像头状态   : $camState"
Write-Host "  模型         : $modelsInfo（providers: $($infHealth.models.detector.providers -join ', ')）"
Write-Host "  日志目录     : $runDir"
if ($adminInitialized) {
    Write-Host "  管理员账号   : admin"
    if ($passwordSource -eq "env") {
        Write-Host "  初始口令     : 使用环境变量 FACE_ACCESS__ADMIN__INITIAL_PASSWORD（首次登录强制修改）"
    } else {
        Write-Host "  初始口令     : $($env:FACE_ACCESS__ADMIN__INITIAL_PASSWORD)（首次登录强制修改）" -ForegroundColor Yellow
    }
} else {
    Write-Host "  管理员账号   : admin 已存在（沿用原有密码，初始口令未使用）"
}
Write-Host ""
Write-Host "查看状态：.\scripts\start.ps1 -Status"
Write-Host "停止服务：.\scripts\start.ps1 -Stop"
