# Full-image quality of the four warping methods at the first Sculpture viewpoint of
# supplementary Table 3 (the row "Ours" is also the full method of supplementary Table 2):
# lateral warping (left eye rendered, right eye synthesized), 3234 x 3826 per eye, 70 degree
# vertical field of view, 0.065 m eye separation, source widening s = 0.35, depth-aware pull-push
# inpainting, area lights off.
#
# Without arguments the script measures that viewpoint. For each method it saves the synthesized right eye, compares it
# with the directly rendered right eye, and writes results/quality_table.csv:
#   PSNR_dB   PSNR of the saved 8-bit images (display RGB), the measure used in the paper
#   SSIM, FLIP, Hole_px   reported by the application for the same frame; Hole_px is the number
#                         of pixels the method left to inpainting
# The images are kept in results/ as BMP files.
#
# For figures and web pages the script also writes
#   results/quality_table.json    the settings, the scores above, the scores over the hole region
#                                 and the file names of all images
#   results/intermediate/         per method: the forward-projected depth with holes in magenta,
#                                 the depth after scanline filling, where holes show their depth
#                                 guide, the depth each pixel is reconstructed with after the
#                                 outlier correction (none of the three for mesh warping, which
#                                 has no such stages), the warped image before inpainting, the
#                                 same with holes in magenta, and the FLIP error map of the final
#                                 image
#
# Build first with scripts/build.ps1 and download the scenes with scripts/fetch_assets.ps1.
#
# -Viewpoints all, or a comma-separated list of the ids below, renders further viewpoints for
# figures and web pages instead. Each one gets the same files in results/<id>/, and
# results/viewpoints.json lists them with their camera settings:
#   sculpture-a          the viewpoint above
#   teaser               Fig. 1, pose fitted to the published figure
#   bistro-pipeline      Fig. 2
#   bistro-balcony       far end of the near-field sequence of the supplementary video
#   bistro-balcony-near  near end of the same sequence
# The Bistro viewpoints need the Bistro scene and its environment map, which
# scripts/fetch_assets.ps1 -Bistro installs. -BistroScene and -EnvMap give their locations when
# they are elsewhere.
param(
    [string[]] $Viewpoints = @(),
    [string]   $BistroScene = '',
    [string]   $EnvMap = ''
)
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$exe  = Join-Path $root 'build\windows\x64\release\pvw\pvw.exe'
if (-not (Test-Path $exe)) { throw "pvw.exe not found at $exe. Run scripts\build.ps1 first." }

$resultsDir = Join-Path $root 'results'
New-Item -ItemType Directory -Force $resultsDir | Out-Null

Add-Type -ReferencedAssemblies System.Drawing -TypeDefinition @'
using System;
using System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;

public static class ImageCompare
{
    static byte[] Load(string path, out int width, out int height)
    {
        using (var bitmap = new Bitmap(path))
        {
            width = bitmap.Width;
            height = bitmap.Height;
            var data = bitmap.LockBits(new Rectangle(0, 0, width, height), ImageLockMode.ReadOnly,
                                       PixelFormat.Format24bppRgb);
            var bytes = new byte[data.Stride * height];
            Marshal.Copy(data.Scan0, bytes, 0, bytes.Length);
            bitmap.UnlockBits(data);
            return bytes;
        }
    }

    // PSNR over the three color channels of two 8-bit images, peak value 255.
    public static double Psnr(string pathA, string pathB)
    {
        int wa, ha, wb, hb;
        byte[] a = Load(pathA, out wa, out ha);
        byte[] b = Load(pathB, out wb, out hb);
        if (wa != wb || ha != hb) throw new ArgumentException("image sizes differ");
        int stride = a.Length / ha;
        double sum = 0.0;
        for (int y = 0; y < ha; ++y)
            for (int x = 0; x < wa * 3; ++x)
            {
                double d = a[y * stride + x] - b[y * stride + x];
                sum += d * d;
            }
        double mse = sum / ((double)wa * ha * 3.0);
        return 10.0 * Math.Log10(255.0 * 255.0 / mse);
    }
}
'@

# Viewpoints. Pos, Yaw and Pitch are the values of --camera-pos, --camera-yaw and --camera-pitch;
# the first viewpoint is the spawn pose of the scene profile and is run without them.
$table = @(
    @{ Id = 'sculpture-a'; Label = 'Sculpture, supplementary Table 3, viewpoint A'; Scene = 'sponza'
       Profile = 'intel-sponza-tree'; Width = 3234; Height = 3826; Fov = 70; Lights = 'none'; Sky = $false
       Pos = @(6.885, 1.394, 0.155); Yaw = -165.80; Pitch = -3.51; Spawn = $true },
    @{ Id = 'teaser'; Label = 'Sponza, teaser (Fig. 1)'; Scene = 'sponza'
       Profile = 'intel-sponza-tree'; Width = 1600; Height = 1600; Fov = 39.6; Lights = 'vr-sculpture'; Sky = $false
       Pos = @(7.238, 1.450, 1.375); Yaw = -143.0; Pitch = -1.55 },
    @{ Id = 'bistro-pipeline'; Label = 'Bistro, pipeline (Fig. 2)'; Scene = 'bistro'
       Profile = 'bistro'; Width = 1600; Height = 1600; Fov = 39.6; Lights = 'none'; Sky = $true
       Pos = @(-1.9812, 0.3047, 0.8995); Yaw = -19.332; Pitch = 1.404 },
    @{ Id = 'bistro-balcony'; Label = 'Bistro, balcony'; Scene = 'bistro'
       Profile = 'bistro'; Width = 1600; Height = 1600; Fov = 60; Lights = 'none'; Sky = $true
       Pos = @(-6.5, 15.5, 9.5); Yaw = -45.0; Pitch = 0.0 },
    @{ Id = 'bistro-balcony-near'; Label = 'Bistro, balcony, near the railing'; Scene = 'bistro'
       Profile = 'bistro'; Width = 1600; Height = 1600; Fov = 60; Lights = 'none'; Sky = $true
       Pos = @(-5.85, 15.5, 8.85); Yaw = -45.0; Pitch = 0.0 }
)

$eyeSeparation = 0.065
$widening      = 0.35

function Format-Number([double] $Value) { $Value.ToString([cultureinfo]::InvariantCulture) }

# Arguments that select the scene, the camera and the image size of a viewpoint.
function Get-ViewArguments($View) {
    $a = @('--mode', 'debug', '--sim', '--no-vsync',
           '--scene-profile', $View.Profile, '--area-light-profile', $View.Lights,
           '--render-width', "$($View.Width)", '--render-height', "$($View.Height)",
           '--camera-fov', (Format-Number $View.Fov),
           '--warp-offset', (Format-Number $eyeSeparation), '--no-ssr', '--max-frames', '32')
    if (-not $View.Spawn) {
        $a += @('--camera-pos') + ($View.Pos | ForEach-Object { Format-Number $_ })
        $a += @('--camera-yaw', (Format-Number $View.Yaw), '--camera-pitch', (Format-Number $View.Pitch))
    }
    if ($View.Scene -eq 'bistro') {
        $scene = if ($BistroScene) { $BistroScene } else { Join-Path $root 'assets\models\BistroOfficial\BistroExterior.fbx' }
        $map   = if ($EnvMap) { $EnvMap } else { Join-Path $root 'assets\textures\environment\citrus_orchard_puresky_4k.hdr' }
        if (-not (Test-Path $scene)) { throw "Bistro scene not found at $scene (run fetch_assets with -Bistro, or give the path with -BistroScene)" }
        if (-not (Test-Path $map)) { throw "environment map not found at $map (run fetch_assets with -Bistro, or give the path with -EnvMap)" }
        if ($BistroScene) { $a += @('--scene', $scene) }
        $a += @('--sky', '--env-map', $map)
    }
    return $a
}

# Saves the viewport panel whose label contains $View.
function Invoke-Pvw([string[]] $Arguments, [string] $What, [string] $Image, [string] $View = 'Right') {
    Write-Host "running: $What"
    # An image left by an earlier run must not be mistaken for the result of this one.
    Remove-Item $Image -ErrorAction SilentlyContinue
    $Arguments += @('--dump-view', $View, '--dump-frame', $Image)
    # The application logs to stderr; merge it and read the exit code afterwards.
    $ErrorActionPreference = 'Continue'
    $log = & $exe @Arguments 2>&1 | ForEach-Object { $_.ToString() }
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($code -ne 0) { throw "pvw exited with code $code for '$What'" }
    if (-not (Test-Path $Image)) { throw "pvw did not save $Image" }
    if ($log -match 'matched no panel') { throw "pvw saved the window instead of the '$View' view for '$What'" }
    return $log
}

$methods = @(
    @{ Name = 'Mesh-based warping';             Key = 'mesh';      Args = @('--warp-method', 'graphics') },
    @{ Name = '2x2 depth splatting';            Key = 'splat2x2';  Args = @('--warp-method', 'compute', '--splat-kernel', 'corner2x2') },
    @{ Name = 'Iterative depth (single layer)'; Key = 'iterative'; Args = @('--warp-method', 'iterative') },
    @{ Name = 'Ours';                           Key = 'ours';      Args = @('--warp-method', 'compute') }
)

# Intermediate images the application writes in the same run with --dump-intermediates. Mesh
# warping rasterizes the grid directly, so it has no forward depth projection and no depth filling.
$views = @('forward_depth', 'filled_depth', 'corrected_depth', 'warped', 'warped_holes', 'flip_error')

$warp    = @('--warp-mode', 'left-to-right', '--wider-reference', (Format-Number $widening))
$measure = @('--live-metrics-interval', '5', '--error-map')
$pattern = 'quality: frame FLIP (\S+) SSIM (\S+) PSNR \S+ RMSE \S+ \| hole FLIP (\S+) SSIM (\S+) PSNR (\S+) RMSE \S+ \| holes (\d+) px'

function Get-Settings($View) {
    [ordered]@{
        scene              = $View.Profile
        width              = $View.Width
        height             = $View.Height
        fov_y_deg          = $View.Fov
        eye_separation_m   = $eyeSeparation
        source_widening    = $widening
        warp               = 'left-to-right'
        camera_pos         = $View.Pos
        yaw                = $View.Yaw
        pitch              = $View.Pitch
        fov                = $View.Fov
        area_light_profile = $View.Lights
        sky                = $View.Sky
    }
}

# Renders the target eye directly and with the four methods, and writes the images, the table
# and the JSON file of one viewpoint to $outDir.
function Invoke-Viewpoint($View, [string] $outDir) {
    $common = Get-ViewArguments $View
    $midDir = Join-Path $outDir 'intermediate'
    New-Item -ItemType Directory -Force $midDir | Out-Null

    $truth = Join-Path $outDir 'ground_truth.bmp'
    Invoke-Pvw ($common + @('--warp-mode', 'none')) "$($View.Id): ground truth (right eye rendered directly)" $truth | Out-Null

    $rows    = @()
    $entries = @()
    foreach ($m in $methods) {
        $image = Join-Path $outDir "$($m.Key).bmp"
        Remove-Item (Join-Path $midDir "$($m.Key)_*.bmp") -ErrorAction SilentlyContinue
        $log = Invoke-Pvw ($common + $warp + $measure + $m.Args +
                           @('--dump-intermediates', (Join-Path $midDir "$($m.Key)_"))) "$($View.Id): $($m.Name)" $image
        $line = $log | Select-String $pattern | Select-Object -Last 1
        if (-not $line) { throw "no quality line in the log of '$($m.Name)'" }
        $g = $line.Matches[0].Groups
        $psnr = [ImageCompare]::Psnr($image, $truth).ToString('F3', [cultureinfo]::InvariantCulture)
        $rows += [pscustomobject]@{
            Method  = $m.Name
            PSNR_dB = $psnr
            SSIM    = $g[2].Value
            FLIP    = $g[1].Value
            Hole_px = $g[6].Value
        }

        $files = [ordered]@{ result = "$($m.Key).bmp" }
        foreach ($v in $views) {
            $file = "intermediate/$($m.Key)_$v.bmp"
            if (Test-Path (Join-Path $outDir $file)) { $files[$v] = $file }
        }
        if ($files.Count -lt 4) { throw "pvw did not save the intermediate images of '$($m.Name)'" }

        $entries += [ordered]@{
            key          = $m.Key
            name         = $m.Name
            psnr_db      = [double]$psnr
            ssim         = [double]$g[2].Value
            flip         = [double]$g[1].Value
            hole_px      = [int]$g[6].Value
            hole_psnr_db = [double]$g[5].Value
            hole_ssim    = [double]$g[4].Value
            hole_flip    = [double]$g[3].Value
            images       = $files
        }
    }

    $csv = Join-Path $outDir 'quality_table.csv'
    $rows | Export-Csv -NoTypeInformation -Encoding utf8 $csv
    $rows | Format-Table -AutoSize | Out-Host
    Write-Host "wrote $csv"

    # psnr_db is computed from the saved images; the hole_* scores are the application's figures
    # over the pixels the method left to inpainting.
    $json = Join-Path $outDir 'quality_table.json'
    $document = [ordered]@{
        settings     = Get-Settings $View
        ground_truth = 'ground_truth.bmp'
        methods      = $entries
    }
    [IO.File]::WriteAllText($json, ($document | ConvertTo-Json -Depth 5), (New-Object Text.UTF8Encoding $false))
    Write-Host "wrote $json"
}

$requested = @($Viewpoints | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
if ($requested.Count -eq 0) {
    Invoke-Viewpoint $table[0] $resultsDir
    return
}

$selected = if ($requested -contains 'all') { $table } else {
    foreach ($id in $requested) {
        $view = $table | Where-Object { $_.Id -eq $id }
        if (-not $view) { throw "unknown viewpoint '$id'. Known: all, $(($table | ForEach-Object { $_.Id }) -join ', ')" }
        $view
    }
}

# viewpoints.json lists every viewpoint that has been rendered, including those of earlier runs.
foreach ($view in $selected) { Invoke-Viewpoint $view (Join-Path $resultsDir $view.Id) }
$index = @(foreach ($view in $table) {
    if (Test-Path (Join-Path $resultsDir "$($view.Id)\quality_table.json")) {
        [ordered]@{ id = $view.Id; label = $view.Label; scene = $view.Scene; dir = $view.Id; settings = Get-Settings $view }
    }
})
$indexFile = Join-Path $resultsDir 'viewpoints.json'
[IO.File]::WriteAllText($indexFile, (ConvertTo-Json -InputObject $index -Depth 5), (New-Object Text.UTF8Encoding $false))
Write-Host "wrote $indexFile"
