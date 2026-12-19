# Downloads what CMakeLists.txt expects under third_party/ (gitignored).
#
# Every file comes from the vendor's own GitHub repository at a fixed commit
# or tag, and the binaries plus the headers the code actually includes are
# checked against SHA-256 values recorded when the probe was built. NVIDIA's
# files are not committed: the RTX SDKs license (section 2) allows them only
# as part of an application, never stand-alone. Running this means accepting
# that license (third_party/dlss_sdk_310.9.16/LICENSE.txt).
$ErrorActionPreference = 'Stop'
$root = Join-Path $PSScriptRoot 'third_party'

$dlssCommit = '9981c6350dc58c0ce21f024fd65e31e851c31689'  # NVIDIA/DLSS "DLSS 310.9.16 SDK"
$dlssRaw = "https://raw.githubusercontent.com/NVIDIA/DLSS/$dlssCommit"
$vsRaw = 'https://raw.githubusercontent.com/vapoursynth/vapoursynth/R70/include'

$dlssHeaders = @(
    'nvsdk_ngx.h', 'nvsdk_ngx_defs.h', 'nvsdk_ngx_defs_dlssd.h', 'nvsdk_ngx_defs_dlssg.h', 'nvsdk_ngx_defs_vk.h',
    'nvsdk_ngx_helpers.h', 'nvsdk_ngx_helpers_cuda.h', 'nvsdk_ngx_helpers_d3d.h', 'nvsdk_ngx_helpers_dlssd.h',
    'nvsdk_ngx_helpers_dlssd_cuda.h', 'nvsdk_ngx_helpers_dlssd_d3d.h', 'nvsdk_ngx_helpers_dlssd_vk.h',
    'nvsdk_ngx_helpers_dlssg.h', 'nvsdk_ngx_helpers_dlssg_d3d.h', 'nvsdk_ngx_helpers_dlssg_vk.h',
    'nvsdk_ngx_helpers_vk.h', 'nvsdk_ngx_loader.h', 'nvsdk_ngx_params.h', 'nvsdk_ngx_params_dlssd.h',
    'nvsdk_ngx_params_dlssg.h', 'nvsdk_ngx_standalone_common.h', 'nvsdk_ngx_standalone_cuda.h', 'nvsdk_ngx_vk.h'
)

$files = @()
foreach ($h in $dlssHeaders) { $files += @{ Url = "$dlssRaw/include/$h"; Dest = "dlss_sdk_310.9.16/include/$h" } }
$files += @{ Url = "$dlssRaw/lib/Windows_x86_64/x64/nvsdk_ngx_d.lib"; Dest = 'dlss_sdk_310.9.16/lib/nvsdk_ngx_d.lib' }
$files += @{ Url = "$dlssRaw/lib/Windows_x86_64/rel/nvngx_dlssg.dll"; Dest = 'dlss_sdk_310.9.16/lib/nvngx_dlssg.dll' }
$files += @{ Url = "$dlssRaw/LICENSE.txt"; Dest = 'dlss_sdk_310.9.16/LICENSE.txt' }
$files += @{ Url = "$vsRaw/VapourSynth4.h"; Dest = 'vapoursynth/VapourSynth4.h' }
$files += @{ Url = "$vsRaw/VSHelper4.h"; Dest = 'vapoursynth/VSHelper4.h' }

$pinned = @{
    'dlss_sdk_310.9.16/lib/nvngx_dlssg.dll'                     = '8d59d49b36410dd6b62fef2503a5871d347415bd85d943fa0848563a95dd50c7'
    'dlss_sdk_310.9.16/lib/nvsdk_ngx_d.lib'                     = 'bc43df9ec032004fde681d3e3afd01cde239e03a0125b822e88674c84287f99c'
    'dlss_sdk_310.9.16/LICENSE.txt'                             = 'd4216e39ebef5f9b50a6712ebb37beeb5379862a67733a9999c651f21592aaf0'
    'dlss_sdk_310.9.16/include/nvsdk_ngx.h'                     = 'dc38e7467cf415379c9d12ae1b6e4a494c453ed92720fb53e92aecb523e7b848'
    'dlss_sdk_310.9.16/include/nvsdk_ngx_helpers_dlssg_d3d.h'   = '6335ebcb95de39a361e87fe0257d6ce0723e5d8deaa15db3b35afacf2b3f4220'
    'vapoursynth/VapourSynth4.h'                                = 'a73a23aa9ea8395f475644344cf7b60fbc9de29a571b9af131361265c09c8530'
    'vapoursynth/VSHelper4.h'                                   = 'a648bc2123e17365548be83070a6f1363994ccef54433d3848aa84f15c419892'
}

foreach ($f in $files) {
    $dest = Join-Path $root $f.Dest
    New-Item -ItemType Directory -Force -Path (Split-Path $dest) | Out-Null
    Write-Host "fetch $($f.Dest)"
    Invoke-WebRequest -Uri $f.Url -OutFile $dest -UseBasicParsing
}
foreach ($k in $pinned.Keys) {
    $got = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $root $k)).Hash.ToLowerInvariant()
    if ($got -ne $pinned[$k]) { throw "$k SHA-256 $got does not match the recorded $($pinned[$k])" }
}
$sig = Get-AuthenticodeSignature (Join-Path $root 'dlss_sdk_310.9.16/lib/nvngx_dlssg.dll')
if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notlike '*NVIDIA Corporation*') {
    throw "nvngx_dlssg.dll is not validly signed by NVIDIA ($($sig.Status))"
}
Write-Host 'SDKs ready; hashes and the NVIDIA signature check out.'
