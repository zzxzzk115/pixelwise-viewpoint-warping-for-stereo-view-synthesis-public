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
#   results/hole_mask.bmp         the hole region, red: the union of the pixels that the four
#                                 methods of the paper left to inpainting. As in the paper
#                                 (Sec. VII), every method is scored over this one region, so the
#                                 hole scores of different methods cover the same pixels; Hole_px
#                                 remains the count of the method's own holes. Hole SSIM averages
#                                 the SSIM map over the region, with windows that extend past it.
#   results/intermediate/         per method: the forward-projected depth with holes in magenta,
#                                 the depth after scanline filling, where holes show their depth
#                                 guide, the depth each pixel is reconstructed with after the
#                                 outlier correction (none of the three for mesh warping, which
#                                 has no such stages), the warped image before inpainting, the
#                                 same with holes in magenta, the FLIP error map of the final
#                                 image, and its own hole mask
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
#
# -Center adds center warping (Sec. V-B) for each viewpoint, in a center/ directory next to its
# other files: both eyes are synthesized from one view rendered at the head center, with the
# default alpha = 1.05 and z-offset 0.5 and without source widening, and each is compared with
# the same eye rendered directly. The camera of the viewpoint is the head center there, so the
# two eyes are not those of the lateral run.
#   center/center_view.bmp                 the center view, resampled to the eye resolution
#   center/ground_truth_<eye>.bmp          left and right eye rendered directly
#   center/<method>_<eye>.bmp              the synthesized eyes
#   center/intermediate/<method>_<eye>_*   the intermediate images of each
#   center/hole_mask_<eye>.bmp             the shared hole region of each eye
#   center/quality_table.json              scores per method and eye, and the settings
param(
    [string[]] $Viewpoints = @(),
    [switch]   $Center,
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

    static void Save(string path, byte[] bytes, int width, int height)
    {
        using (var bitmap = new Bitmap(width, height, PixelFormat.Format24bppRgb))
        {
            var data = bitmap.LockBits(new Rectangle(0, 0, width, height), ImageLockMode.WriteOnly,
                                       PixelFormat.Format24bppRgb);
            Marshal.Copy(bytes, 0, data.Scan0, bytes.Length);
            bitmap.UnlockBits(data);
            bitmap.Save(path, ImageFormat.Bmp);
        }
    }

    // Pixels of a hole mask written by pvw: red channel above 127.
    public static long MaskCount(string path)
    {
        int w, h;
        byte[] a = Load(path, out w, out h);
        int stride = a.Length / h;
        long count = 0;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                if (a[y * stride + x * 3 + 2] > 127) ++count;
        return count;
    }

    // Writes the union of hole masks as a mask (red at a hole) and returns its pixel count.
    public static long MaskUnion(string[] paths, string output)
    {
        int w = 0, h = 0;
        byte[] union = null;
        foreach (string path in paths)
        {
            int wa, ha;
            byte[] a = Load(path, out wa, out ha);
            if (union == null) { w = wa; h = ha; union = new byte[a.Length]; }
            if (wa != w || ha != h) throw new ArgumentException("mask sizes differ");
            int stride = a.Length / h;
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                    if (a[y * stride + x * 3 + 2] > 127) union[y * stride + x * 3 + 2] = 255;
        }
        Save(output, union, w, h);
        return MaskCount(output);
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
function Get-ViewArguments($View, $Position = $null) {
    $a = @('--mode', 'debug', '--sim', '--no-vsync',
           '--scene-profile', $View.Profile, '--area-light-profile', $View.Lights,
           '--render-width', "$($View.Width)", '--render-height', "$($View.Height)",
           '--camera-fov', (Format-Number $View.Fov),
           '--warp-offset', (Format-Number $eyeSeparation), '--no-ssr', '--max-frames', '32')
    if ($Position -or -not $View.Spawn) {
        $a += @('--camera-pos') + ($(if ($Position) { $Position } else { $View.Pos }) | ForEach-Object { Format-Number $_ })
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
$views = @('forward_depth', 'filled_depth', 'corrected_depth', 'warped', 'warped_holes', 'flip_error', 'hole_mask')

$warp    = @('--warp-mode', 'left-to-right', '--wider-reference', (Format-Number $widening))
$measure = @('--live-metrics-interval', '5', '--error-map')
$pattern = 'quality: frame FLIP (\S+) SSIM (\S+) PSNR \S+ RMSE \S+ \| hole FLIP (\S+) SSIM (\S+) PSNR (\S+) RMSE \S+ \| holes (\d+) px'
# The methods of the paper, whose holes form the shared hole region.
$paperMethods = $methods[0..3]

# Runs one method and returns its log. With $Mask the hole scores are taken over that mask;
# with $Prefix the intermediate images are written.
function Invoke-Method($Arguments, [string] $What, [string] $Image, [string] $View, [string] $Mask, [string] $Prefix) {
    if ($Mask) { $Arguments += @('--hole-mask', $Mask) }
    if ($Prefix) { $Arguments += @('--dump-intermediates', $Prefix) }
    return Invoke-Pvw $Arguments $What $Image $View
}

# The quality line of a log.
function Get-Quality($Log, [string] $What) {
    $line = $Log | Select-String $pattern | Select-Object -Last 1
    if (-not $line) { throw "no quality line in the log of '$What'" }
    return $line.Matches[0].Groups
}

# Scores of every method over the frame and over the shared hole region. The methods of the
# paper run first, each with its own mask, and the union of their masks is written to $MaskPath;
# they are then scored once more over it, and the other methods over it directly. Returns, per
# method key, the log of the run that produced the image and the quality line over the shared
# region.
function Invoke-Methods($Common, [string] $What, [string] $ImageOf, [string] $PrefixOf, [string] $View,
                        [string] $MaskPath, [string] $Scratch) {
    $runs = @{}
    foreach ($m in $paperMethods) {
        $runs[$m.Key] = @{ Log = Invoke-Method ($Common + $m.Args) "${What}: $($m.Name)" ($ImageOf -f $m.Key) $View '' ($PrefixOf -f $m.Key) }
    }
    $masks = [string[]] @($paperMethods | ForEach-Object { ($PrefixOf -f $_.Key) + 'hole_mask.bmp' })
    foreach ($mask in $masks) { if (-not (Test-Path $mask)) { throw "pvw did not save $mask" } }
    $count = [ImageCompare]::MaskUnion($masks, $MaskPath)
    foreach ($m in $methods) {
        if ($runs.ContainsKey($m.Key)) {
            $log = Invoke-Method ($Common + $m.Args) "${What}: $($m.Name), shared hole region" $Scratch $View $MaskPath ''
            $runs[$m.Key].Hole = Get-Quality $log $m.Name
        } else {
            $log = Invoke-Method ($Common + $m.Args) "${What}: $($m.Name)" ($ImageOf -f $m.Key) $View $MaskPath ($PrefixOf -f $m.Key)
            $runs[$m.Key] = @{ Log = $log; Hole = Get-Quality $log $m.Name }
        }
    }
    Remove-Item $Scratch -ErrorAction SilentlyContinue
    return @{ Runs = $runs; MaskPx = $count }
}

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

    foreach ($m in $methods) { Remove-Item (Join-Path $midDir "$($m.Key)_*.bmp") -ErrorAction SilentlyContinue }
    $scored = Invoke-Methods ($common + $warp + $measure) $View.Id (Join-Path $outDir '{0}.bmp') `
                             (Join-Path $midDir '{0}_') 'Right' (Join-Path $outDir 'hole_mask.bmp') (Join-Path $outDir 'scoring.bmp')

    $rows    = @()
    $entries = @()
    foreach ($m in $methods) {
        $image = Join-Path $outDir "$($m.Key).bmp"
        $log   = $scored.Runs[$m.Key].Log
        $g     = Get-Quality $log $m.Name
        $hole  = $scored.Runs[$m.Key].Hole
        $own   = [ImageCompare]::MaskCount((Join-Path $midDir "$($m.Key)_hole_mask.bmp"))
        $psnr = [ImageCompare]::Psnr($image, $truth).ToString('F3', [cultureinfo]::InvariantCulture)
        $rows += [pscustomobject]@{
            Method  = $m.Name
            PSNR_dB = $psnr
            SSIM    = $g[2].Value
            FLIP    = $g[1].Value
            Hole_px = $own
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
            hole_px      = [int]$own
            hole_psnr_db = [double]$hole[5].Value
            hole_ssim    = [double]$hole[4].Value
            hole_flip    = [double]$hole[3].Value
            images       = $files
        }
    }

    $csv = Join-Path $outDir 'quality_table.csv'
    $rows | Export-Csv -NoTypeInformation -Encoding utf8 $csv
    $rows | Format-Table -AutoSize | Out-Host
    Write-Host "wrote $csv"

    # psnr_db is computed from the saved images; the hole_* scores are the application's figures
    # over the shared hole region, hole_px is the count of the method's own holes.
    $json = Join-Path $outDir 'quality_table.json'
    $document = [ordered]@{
        settings     = Get-Settings $View
        ground_truth = 'ground_truth.bmp'
        hole_region  = [ordered]@{ image = 'hole_mask.bmp'; px = $scored.MaskPx
                                   methods = @($paperMethods | ForEach-Object { $_.Key }) }
        methods      = $entries
    }
    [IO.File]::WriteAllText($json, ($document | ConvertTo-Json -Depth 5), (New-Object Text.UTF8Encoding $false))
    Write-Host "wrote $json"
}

$centerAlpha   = 1.05
$centerZOffset = 0.5

# Center warping of one viewpoint, written to $outDir\center. Returns the path of its JSON file
# relative to $outDir.
function Invoke-CenterViewpoint($View, [string] $outDir) {
    $dir    = Join-Path $outDir 'center'
    $midDir = Join-Path $dir 'intermediate'
    New-Item -ItemType Directory -Force $midDir | Out-Null

    # The pose is passed explicitly for every run, also for the spawn viewpoint, so that the
    # directly rendered eyes and the center view share it exactly.
    $common = Get-ViewArguments $View $View.Pos
    $warp   = @('--warp-mode', 'center', '--center-alpha', (Format-Number $centerAlpha),
                '--center-z-offset', (Format-Number $centerZOffset))

    # Without warping the camera is the left eye and the right eye is one eye separation to its
    # right. Moving it half a separation to the left of the head center gives the two eyes of
    # center warping. The camera's right vector is (-sin yaw, 0, cos yaw).
    $yaw     = $View.Yaw * [Math]::PI / 180.0
    $half    = $eyeSeparation / 2.0
    $leftEye = @([Math]::Round($View.Pos[0] + [Math]::Sin($yaw) * $half, 6), $View.Pos[1],
                 [Math]::Round($View.Pos[2] - [Math]::Cos($yaw) * $half, 6))
    $direct  = (Get-ViewArguments $View $leftEye) + @('--warp-mode', 'none')
    $truth   = @{ left = Join-Path $dir 'ground_truth_left.bmp'; right = Join-Path $dir 'ground_truth_right.bmp' }
    Invoke-Pvw $direct "$($View.Id), center: left eye rendered directly" $truth.left 'Left' | Out-Null
    Invoke-Pvw $direct "$($View.Id), center: right eye rendered directly" $truth.right 'Right' | Out-Null

    $log = Invoke-Pvw ($common + $warp + $methods[3].Args) "$($View.Id), center: center view" (Join-Path $dir 'center_view.bmp') 'Center reference'
    $size = $log | Select-String 'center view (\d+) x (\d+)' | Select-Object -Last 1
    if (-not $size) { throw 'no center view size in the log' }

    # Each eye has its own shared hole region, from the methods of the paper for that eye.
    $scored = @{}
    $maskPx = [ordered]@{}
    foreach ($eye in 'left', 'right') {
        foreach ($m in $methods) { Remove-Item (Join-Path $midDir "$($m.Key)_${eye}_*.bmp") -ErrorAction SilentlyContinue }
        $panel = if ($eye -eq 'left') { 'Left' } else { 'Right' }
        $scored[$eye] = Invoke-Methods ($common + $warp + $measure + @('--center-eye', $eye)) "$($View.Id), center, $eye eye" `
                                       (Join-Path $dir "{0}_$eye.bmp") (Join-Path $midDir "{0}_${eye}_") $panel `
                                       (Join-Path $dir "hole_mask_$eye.bmp") (Join-Path $dir 'scoring.bmp')
        $maskPx[$eye] = $scored[$eye].MaskPx
    }

    $entries = @()
    foreach ($m in $methods) {
        $eyes = [ordered]@{}
        foreach ($eye in 'left', 'right') {
            $image = Join-Path $dir "$($m.Key)_$eye.bmp"
            $log   = $scored[$eye].Runs[$m.Key].Log
            $g     = Get-Quality $log "$($m.Name), $eye eye"
            $hole  = $scored[$eye].Runs[$m.Key].Hole
            $own   = [ImageCompare]::MaskCount((Join-Path $midDir "$($m.Key)_${eye}_hole_mask.bmp"))
            $files = [ordered]@{ result = "$($m.Key)_$eye.bmp" }
            foreach ($v in $views) {
                $file = "intermediate/$($m.Key)_${eye}_$v.bmp"
                if (Test-Path (Join-Path $dir $file)) { $files[$v] = $file }
            }
            if ($files.Count -lt 4) { throw "pvw did not save the intermediate images of '$($m.Name)', $eye eye" }
            $eyes[$eye] = [ordered]@{
                psnr_db      = [Math]::Round([ImageCompare]::Psnr($image, $truth[$eye]), 3)
                ssim         = [double]$g[2].Value
                flip         = [double]$g[1].Value
                hole_px      = [int]$own
                hole_psnr_db = [double]$hole[5].Value
                hole_ssim    = [double]$hole[4].Value
                hole_flip    = [double]$hole[3].Value
                images       = $files
            }
        }
        $entries += [ordered]@{ key = $m.Key; name = $m.Name; eyes = $eyes }
    }
    $entries | ForEach-Object {
        [pscustomobject]@{ Method = $_.name; Left_PSNR_dB = $_.eyes.left.psnr_db; Right_PSNR_dB = $_.eyes.right.psnr_db
                           Left_hole_px = $_.eyes.left.hole_px; Right_hole_px = $_.eyes.right.hole_px }
    } | Format-Table -AutoSize | Out-Host

    $settings = Get-Settings $View
    $settings.warp               = 'center'
    $settings.source_widening    = 0
    $settings.center_alpha       = $centerAlpha
    $settings.center_z_offset    = $centerZOffset
    $settings.center_view_width  = [int]$size.Matches[0].Groups[1].Value
    $settings.center_view_height = [int]$size.Matches[0].Groups[2].Value
    $document = [ordered]@{
        settings     = $settings
        center_view  = 'center_view.bmp'
        ground_truth = [ordered]@{ left = 'ground_truth_left.bmp'; right = 'ground_truth_right.bmp' }
        hole_region  = [ordered]@{
            left    = [ordered]@{ image = 'hole_mask_left.bmp'; px = $maskPx.left }
            right   = [ordered]@{ image = 'hole_mask_right.bmp'; px = $maskPx.right }
            methods = @($paperMethods | ForEach-Object { $_.Key })
        }
        methods      = $entries
    }
    $json = Join-Path $dir 'quality_table.json'
    [IO.File]::WriteAllText($json, ($document | ConvertTo-Json -Depth 6), (New-Object Text.UTF8Encoding $false))
    Write-Host "wrote $json"
}

$requested = @($Viewpoints | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
if ($requested.Count -eq 0) {
    Invoke-Viewpoint $table[0] $resultsDir
    if ($Center) { Invoke-CenterViewpoint $table[0] $resultsDir }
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
foreach ($view in $selected) {
    Invoke-Viewpoint $view (Join-Path $resultsDir $view.Id)
    if ($Center) { Invoke-CenterViewpoint $view (Join-Path $resultsDir $view.Id) }
}
$index = @(foreach ($view in $table) {
    if (Test-Path (Join-Path $resultsDir "$($view.Id)\quality_table.json")) {
        $entry = [ordered]@{ id = $view.Id; label = $view.Label; scene = $view.Scene; dir = $view.Id; settings = Get-Settings $view }
        # The center warping results of a viewpoint, when it has been rendered with -Center.
        if (Test-Path (Join-Path $resultsDir "$($view.Id)\center\quality_table.json")) { $entry.center = "$($view.Id)/center" }
        $entry
    }
})
$indexFile = Join-Path $resultsDir 'viewpoints.json'
[IO.File]::WriteAllText($indexFile, (ConvertTo-Json -InputObject $index -Depth 5), (New-Object Text.UTF8Encoding $false))
Write-Host "wrote $indexFile"
