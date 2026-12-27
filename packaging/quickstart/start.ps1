# Ariadne quickstart launcher (Windows PowerShell)
# Starts the 3D panel (ariadne-api) and the MCP server (ariadne-mcp --sse).
$ErrorActionPreference = 'Stop'
Set-Location -Path $PSScriptRoot

$UvxFrom = if ($env:ARIADNE_UVX_FROM) { $env:ARIADNE_UVX_FROM } else { 'ariadne-mcp-server' }

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host '[quickstart] uv not found.' -ForegroundColor Yellow
    Write-Host 'Install it first:'
    Write-Host '  powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"'
    Write-Host 'Then run this script again.'
    exit 1
}

if (-not (Test-Path '.env')) {
    Copy-Item '.env.example' '.env'
    Write-Host '[quickstart] Created .env from .env.example.'
    Write-Host '[quickstart] Fill in OPENAI_* and EMBEDDING_* keys, then run this script again.'
    exit 1
}

# Load KEY=VALUE lines into the process environment (ignore comments / blanks).
# 值支持成对引号与引号外的行尾注释，与 Python envfile 解析口径一致。
Get-Content '.env' | ForEach-Object {
    $line = $_.Trim()
    if (-not $line -or $line.StartsWith('#')) { return }
    if ($line -match '^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$') {
        $key = $matches[1]
        $val = $matches[2].Trim()
        if ($val.Length -ge 1 -and ($val[0] -eq '"' -or $val[0] -eq "'")) {
            $q = [string]$val[0]
            $end = $val.IndexOf($q, 1)
            if ($end -gt 0) { $val = $val.Substring(1, $end - 1) }
        } else {
            $hash = $val.IndexOf(' #')
            if ($hash -ge 0) { $val = $val.Substring(0, $hash).Trim() }
        }
        [Environment]::SetEnvironmentVariable($key, $val, 'Process')
    }
}

function Quote-Arg([string]$value) {
    if ($value -match '\s') { return '"' + $value + '"' }
    return $value
}

$YamlPath = if ($env:ARIADNE_YAML) { $env:ARIADNE_YAML } else { './data/memory_graph.yaml' }
$VizPort = if ($env:ARIADNE_VIZ_PORT) { $env:ARIADNE_VIZ_PORT } else { '8765' }
$McpPort = if ($env:ARIADNE_PORT) { $env:ARIADNE_PORT } else { '8766' }

New-Item -ItemType Directory -Force -Path './data' | Out-Null

Write-Host "[quickstart] panel : http://127.0.0.1:$VizPort"
Write-Host "[quickstart] mcp   : http://127.0.0.1:$McpPort/sse"
Write-Host "[quickstart] graph : $YamlPath"

$api = Start-Process -FilePath 'uvx' -NoNewWindow -PassThru -ArgumentList @(
    '--from', (Quote-Arg $UvxFrom), 'ariadne-api',
    '--yaml', (Quote-Arg $YamlPath), '--host', '127.0.0.1', '--port', $VizPort
)
$mcp = Start-Process -FilePath 'uvx' -NoNewWindow -PassThru -ArgumentList @(
    '--from', (Quote-Arg $UvxFrom), 'ariadne-mcp',
    '--yaml', (Quote-Arg $YamlPath), '--sse', '--host', '127.0.0.1', '--port', $McpPort
)

$exitCode = 0
try {
    # PowerShell 5 需先取 Handle 缓存进程句柄，WaitForExit 后 ExitCode 才可读
    $null = $mcp.Handle
    $mcp.WaitForExit()
    $exitCode = $mcp.ExitCode
}
finally {
    # uvx 是包装启动器：用 taskkill /T 终止整棵进程树（真实服务是 uvx 的子进程）。
    # ErrorActionPreference=Stop 下原生命令写 stderr 会抛终止错误，必须 try/catch，
    # 否则一个进程清理失败会打断其余进程的清理。
    foreach ($proc in @($api, $mcp)) {
        if ($proc -and -not $proc.HasExited) {
            try {
                & taskkill /PID $proc.Id /T /F 2>$null | Out-Null
            } catch {
                try { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue } catch { }
            }
        }
    }
}
exit $exitCode
