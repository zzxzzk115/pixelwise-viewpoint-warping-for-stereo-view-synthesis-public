# Downloads the scenes used in the paper (about 2.6 GB) from the release page of this repository,
# verifies their SHA-256 checksums and extracts them to assets/models/. The downloaded archives
# are deleted afterwards; an interrupted download resumes with the archives already verified.
#
# The scenes are adaptations of third-party assets, exported from Blender as glTF 2.0. Each
# extracted directory contains the license of the original:
#   Intel_Sponza, Intel_Sponza_Tree   Intel Sample Library (F. Meinl, A. Kaplanyan), CC BY 4.0
#   Ehrengrab_Johannes_Benk           noe-3d.at, CC0 1.0
#
# -From <dir> takes the archives from a local directory instead of downloading them.
#
# -Bistro also downloads the scene of the Bistro views (0.6 GB) and its environment map from the
# same release, both unmodified:
#   BistroOfficial                Amazon Lumberyard Bistro v5.2 (ORCA), exterior scene, CC BY 4.0
#   citrus_orchard_puresky_4k.hdr Poly Haven, CC0 1.0, to assets/textures/environment/
param([string] $From = '', [switch] $Bistro)

$ErrorActionPreference = 'Stop'

$baseUrl = 'https://github.com/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public/releases/download/assets-v1'
$archives = @(
    @{ Name = 'Intel_Sponza_scene.zip';      Sha256 = 'f1277a6e32d3a516042719afc76b0b028d36f9381af1c346276ed87e270a8a76' },
    @{ Name = 'Intel_Sponza_textures_1.zip'; Sha256 = '1f434bb3403e3c59fd946668b5c88805c378eb5dad1d38a91a065d3ecc5213c4' },
    @{ Name = 'Intel_Sponza_textures_2.zip'; Sha256 = '8b4f5eb998d01527ced3bdc524fc67b896671bebd4bdddac4272a5bfefb4b78b' },
    @{ Name = 'Intel_Sponza_Tree.zip';       Sha256 = '926b7c9d1705437366b6e451e4fadbe4f556813a7f56d408c8ac75781b137d13' },
    @{ Name = 'Ehrengrab_Johannes_Benk.zip'; Sha256 = '75a19e2e74f3024e159b28a0b780c22f86675a66432eef2293c60338c01f36d0' }
)

if ($Bistro) {
    $archives += @{ Name = 'BistroOfficial.zip'; Sha256 = '9a9c4206659401872b5583fec93b6928a79d6cbd016f4e63310c23dff330607f' }
}

$root     = Split-Path -Parent $PSScriptRoot
$models   = Join-Path $root 'assets\models'
$download = if ($From) { (Resolve-Path $From).Path } else { Join-Path $models '.download' }
New-Item -ItemType Directory -Force $models, $download | Out-Null

function Test-Archive([string] $Path, [string] $Sha256) {
    return (Test-Path $Path) -and ((Get-FileHash -Algorithm SHA256 $Path).Hash -eq $Sha256)
}

foreach ($a in $archives) {
    $file = Join-Path $download $a.Name
    if (-not (Test-Archive $file $a.Sha256)) {
        if ($From) { throw "$($a.Name) is missing from $From or does not match its checksum" }
        Write-Host "downloading $($a.Name)"
        curl.exe --fail --location --retry 3 --output $file "$baseUrl/$($a.Name)"
        if ($LASTEXITCODE -ne 0) { throw "download of $($a.Name) failed" }
        if (-not (Test-Archive $file $a.Sha256)) { throw "$($a.Name) does not match its checksum" }
    }
    Write-Host "extracting $($a.Name)"
    tar.exe -xf $file -C $models
    if ($LASTEXITCODE -ne 0) { throw "extraction of $($a.Name) failed" }
}

if ($Bistro) {
    $mapName = 'citrus_orchard_puresky_4k.hdr'
    $mapDir  = Join-Path $root 'assets\textures\environment'
    $map     = Join-Path $mapDir $mapName
    if (-not (Test-Archive $map '633637d9b6517c6f47eaca1a3b03bc2e958a984cc6cd0044f58336a741ee48b6')) {
        New-Item -ItemType Directory -Force $mapDir | Out-Null
        if ($From) {
            Copy-Item (Join-Path $download $mapName) $map
        } else {
            Write-Host "downloading $mapName"
            curl.exe --fail --location --retry 3 --output $map "$baseUrl/$mapName"
            if ($LASTEXITCODE -ne 0) { throw "download of $mapName failed" }
        }
        if (-not (Test-Archive $map '633637d9b6517c6f47eaca1a3b03bc2e958a984cc6cd0044f58336a741ee48b6')) { throw "$mapName does not match its checksum" }
    }
}

if (-not $From) { Remove-Item -Recurse -Force $download }

$sceneFiles = @('Intel_Sponza\scene.gltf', 'Intel_Sponza_Tree\scene.gltf', 'Ehrengrab_Johannes_Benk\scene.gltf')
if ($Bistro) { $sceneFiles += 'BistroOfficial\BistroExterior.fbx' }
foreach ($file in $sceneFiles) {
    if (-not (Test-Path (Join-Path $models $file))) { throw "$file is missing after extraction" }
}
Write-Host "scenes are in $models"
