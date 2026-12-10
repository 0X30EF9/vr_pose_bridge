param(
    [switch]$NoBuild,
    [switch]$NoGui,
    [switch]$WithSim,
    [string]$BaseImage = $(if ($env:BASE_IMAGE) { $env:BASE_IMAGE } else { "ros:jazzy-ros-base" }),
    [string]$ImageName = $(if ($env:IMAGE_NAME) { $env:IMAGE_NAME } else { "vr-pose-bridge:dev" }),
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Command
)
$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ContainerWorkspace = "/workspaces/vr_pose_bridge"
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { Write-Error "docker not found." }

$needBuild = -not $NoBuild
if (-not $needBuild) { docker image inspect $ImageName *> $null; if ($LASTEXITCODE -ne 0) { $needBuild = $true } }
if ($needBuild) {
    $simFlag = if ($WithSim) { "1" } else { "0" }
    docker build --build-arg "BASE_IMAGE=$BaseImage" --build-arg "USER_ID=1000" --build-arg "GROUP_ID=1000" --build-arg "INSTALL_SIM=$simFlag" `
        -t $ImageName -f (Join-Path $ProjectRoot "docker/Dockerfile") $ProjectRoot
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$dockerArgs = @("run", "--rm")
if (-not [Console]::IsInputRedirected -and -not [Console]::IsOutputRedirected) { $dockerArgs += "-it" }
if (-not $NoGui) { $dockerArgs += @("-e", "DISPLAY=$(if ($env:DISPLAY) { $env:DISPLAY } else { 'host.docker.internal:0' })") }
$dockerArgs += @("-v", "${ProjectRoot}:${ContainerWorkspace}", "-w", $ContainerWorkspace, $ImageName)
if ($Command -and $Command.Count -gt 0) { $dockerArgs += $Command } else { $dockerArgs += "/bin/bash" }
& docker @dockerArgs
exit $LASTEXITCODE
