# Builds the DLSS Frame Generation VapourSynth plugin and drops it where the
# app ships it from: fluid_motion/resources/dlssg/dlssg.dll (gitignored, like
# every other build output). FluidMotion.spec already bundles the whole
# resources folder, and bootstrap.install_dlssg copies the plugin out of it.
#
# Needs CMake and the MSVC build tools (Visual Studio 2026 Build Tools here).
# The NVIDIA SDK is fetched at a pinned commit and verified by fetch_sdks.ps1;
# its runtime DLL is NOT copied into resources -- the RTX SDKs license allows
# it only as part of an application, and the installer downloads it from
# NVIDIA's own repository instead, the way it already handles TensorRT.
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$repo = Resolve-Path (Join-Path $here '..\..')

if (-not (Test-Path (Join-Path $here 'third_party\dlss_sdk_310.9.16\include\nvsdk_ngx.h'))) {
    & (Join-Path $here 'fetch_sdks.ps1')
}
$build = Join-Path $here 'build'
cmake -S $here -B $build -G 'Visual Studio 18 2026' -A x64 | Out-Host
if ($LASTEXITCODE -ne 0) { throw 'cmake configure failed' }
cmake --build $build --config Release --target dlssg | Out-Host
if ($LASTEXITCODE -ne 0) { throw 'cmake build failed' }

$dest = Join-Path $repo 'fluid_motion\resources\dlssg'
New-Item -ItemType Directory -Force -Path $dest | Out-Null
Copy-Item -Force (Join-Path $build 'Release\dlssg.dll') (Join-Path $dest 'dlssg.dll')
Write-Host "dlssg.dll -> $dest"
