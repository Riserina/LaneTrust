# One-Click CULane Unpack & Integrity Verification Script (`scripts/unpack_culane.ps1`)
# Run AFTER downloading CULane .tar.gz archives into `datasets\CULane\`

$ErrorActionPreference = "Stop"
$root = "datasets\CULane"

$archives = @(
    "driver_23_30frame_part1.tar.gz",
    "driver_23_30frame_part2.tar.gz",
    "driver_23_30frame.tar.gz",
    "driver_161_90frame.tar.gz",
    "driver_182_30frame.tar.gz",
    "driver_37_30frame.tar.gz",
    "driver_100_30frame.tar.gz",
    "driver_193_90frame.tar.gz",
    "laneseg_label_w16.tar.gz"
)

foreach ($a in $archives) {
    $p = Join-Path $root $a
    if (Test-Path $p) {
        Write-Host "[UNPACK] $a -> $root ..." -ForegroundColor Cyan
        tar -xzf $p -C $root
    }
}

# Handle accidental nested folder (e.g. driver_23_30frame_part1/driver_23_30frame/...)
foreach ($partDir in @("driver_23_30frame_part1", "driver_23_30frame_part2")) {
    $pd = Join-Path $root $partDir
    if (Test-Path $pd) {
        Write-Host "[MERGE] Moving contents of $partDir into driver_23_30frame ..." -ForegroundColor Yellow
        $target = Join-Path $root "driver_23_30frame"
        New-Item -ItemType Directory -Force -Path $target | Out-Null
        Get-ChildItem $pd | Move-Item -Destination $target -Force
        Remove-Item $pd -Recurse -Force
    }
}

# CRITICAL: Re-extract annotations_new.tar.gz LAST so corrected post-2018 .lines.txt overwrite older ones
$ann = Join-Path $root "annotations_new.tar.gz"
if (Test-Path $ann) {
    Write-Host "[OVERWRITE] Re-applying corrected annotations_new.tar.gz ..." -ForegroundColor Green
    tar -xzf $ann -C $root
}

Write-Host "`n=== VERIFYING EXTRACTED IMAGE COMPLETENESS ===" -ForegroundColor Cyan
& "D:\_Software\Miniconda\envs\lanetrust\python.exe" -c @"
from pathlib import Path
root = Path('datasets/CULane')
for split_name, list_path in [
    ('D_train',   'eval/splits/culane_train.txt'),
    ('D_select',  'eval/splits/culane_select.txt'),
    ('D_cal',     'eval/splits/culane_cal.txt'),
    ('D_test_in', 'eval/splits/culane_test_in.txt'),
    ('CULane_test (ext)', 'datasets/CULane/list/test.txt'),
]:
    p = Path(list_path)
    if not p.exists(): continue
    lines = [ln.strip().split()[0].lstrip('/') for ln in p.read_text(encoding='utf-8').splitlines() if ln.strip()]
    present = sum((root / rel).exists() for rel in lines)
    print(f'{split_name:18s}: {present:6d} / {len(lines):6d} images ({100.0*present/max(1,len(lines)):5.1f}%)')
"@
