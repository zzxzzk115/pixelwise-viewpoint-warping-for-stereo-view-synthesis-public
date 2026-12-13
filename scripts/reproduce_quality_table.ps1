# Full-image quality of the four warping methods at the first Sculpture viewpoint of
# supplementary Table 3 (the row "Ours" is also the full method of supplementary Table 2):
# lateral warping (left eye rendered, right eye synthesized), 3234 x 3826 per eye, 70 degree
# vertical field of view, 0.065 m eye separation, source widening s = 0.35, depth-aware pull-push
# inpainting, area lights off.
#
# The script takes no arguments. For each method it saves the synthesized right eye, compares it
# with the directly rendered right eye, and writes results/quality_table.csv:
#   PSNR_dB   PSNR of the saved 8-bit images (display RGB), the measure used in the paper
#   SSIM, FLIP, Hole_px   reported by the application for the same frame; Hole_px is the number
#                         of pixels the method left to inpainting
# The images are kept in results/ as BMP files.
#
# Build first with scripts/build.ps1 and download the scenes with scripts/fetch_assets.ps1.
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$exe  = Join-Path $root 'build\windows\x64\release\pvw\pvw.exe'
if (-not (Test-Path $exe)) { throw "pvw.exe not found at $exe. Run scripts\build.ps1 first." }

$outDir = Join-Path $root 'results'
New-Item -ItemType Directory -Force $outDir | Out-Null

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

$common = @('--mode', 'debug', '--sim', '--no-vsync',
            '--scene-profile', 'intel-sponza-tree', '--area-light-profile', 'none',
            '--render-width', '3234', '--render-height', '3826', '--camera-fov', '70',
            '--warp-offset', '0.065', '--no-ssr',
            '--max-frames', '32', '--dump-view', 'Right')

function Invoke-Pvw([string[]] $Arguments, [string] $What, [string] $Image) {
    Write-Host "running: $What"
    # An image left by an earlier run must not be mistaken for the result of this one.
    Remove-Item $Image -ErrorAction SilentlyContinue
    $Arguments += @('--dump-frame', $Image)
    # The application logs to stderr; merge it and read the exit code afterwards.
    $ErrorActionPreference = 'Continue'
    $log = & $exe @common @Arguments 2>&1 | ForEach-Object { $_.ToString() }
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($code -ne 0) { throw "pvw exited with code $code for '$What'" }
    if (-not (Test-Path $Image)) { throw "pvw did not save $Image" }
    if ($log -match 'matched no panel') { throw "pvw saved the window instead of the right-eye view for '$What'" }
    return $log
}

$truth = Join-Path $outDir 'ground_truth.bmp'
Invoke-Pvw @('--warp-mode', 'none') 'ground truth (right eye rendered directly)' $truth | Out-Null

$methods = @(
    @{ Name = 'Mesh-based warping';             File = 'mesh.bmp';      Args = @('--warp-method', 'graphics') },
    @{ Name = '2x2 depth splatting';            File = 'splat2x2.bmp';  Args = @('--warp-method', 'compute', '--splat-kernel', 'corner2x2') },
    @{ Name = 'Iterative depth (single layer)'; File = 'iterative.bmp'; Args = @('--warp-method', 'iterative') },
    @{ Name = 'Ours';                           File = 'ours.bmp';      Args = @('--warp-method', 'compute') }
)

$pattern = 'quality: frame FLIP (\S+) SSIM (\S+) PSNR \S+ RMSE \S+ \| hole .* holes (\d+) px'

$rows = foreach ($m in $methods) {
    $image = Join-Path $outDir $m.File
    $log = Invoke-Pvw (@('--warp-mode', 'left-to-right', '--wider-reference', '0.35',
                         '--live-metrics-interval', '5', '--error-map') + $m.Args) $m.Name $image
    $line = $log | Select-String $pattern | Select-Object -Last 1
    if (-not $line) { throw "no quality line in the log of '$($m.Name)'" }
    $g = $line.Matches[0].Groups
    [pscustomobject]@{
        Method  = $m.Name
        PSNR_dB = [ImageCompare]::Psnr($image, $truth).ToString('F3', [cultureinfo]::InvariantCulture)
        SSIM    = $g[2].Value
        FLIP    = $g[1].Value
        Hole_px = $g[3].Value
    }
}

$csv = Join-Path $outDir 'quality_table.csv'
$rows | Export-Csv -NoTypeInformation -Encoding utf8 $csv
$rows | Format-Table -AutoSize
Write-Host "wrote $csv"
