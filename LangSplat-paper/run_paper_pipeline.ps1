param([switch]$SkipControl)
$ErrorActionPreference='Stop'
$env:MKL_THREADING_LAYER='SEQUENTIAL'
$env:OMP_NUM_THREADS='1'
$env:PYTHONUNBUFFERED='1'
$python='E:/langsplat-envs/official-runtime/Scripts/python.exe'
Set-Location -LiteralPath $PSScriptRoot
$rgbStatus='E:/langsplat-data/official/teatime-rgb30000-fixed/reproduction-status.json'
while ($true) {
    $record=Get-Content -LiteralPath $rgbStatus -Raw | ConvertFrom-Json
    if ($record.status -eq 'completed') {break}
    if ($record.status -eq 'failed') {throw 'RGB prerequisite failed; inspect original-config log'}
    Start-Sleep -Seconds 5
}
Start-Sleep -Seconds 2
if (-not $SkipControl) {
& $python render_official_control.py -s E:/langsplat-data/lerf_ovs/teatime `
    -m E:/langsplat-data/official/author-control/teatime-latents `
    --checkpoint_root E:/langsplat-data/official/author-reference/teatime `
    --annotations E:/langsplat-data/lerf_ovs/label/teatime
if ($LASTEXITCODE -ne 0) {throw 'Author model rendering failed'}
Push-Location -LiteralPath (Join-Path $PSScriptRoot 'eval')
try {
    & $python evaluate_streamed.py --features E:/langsplat-data/official/author-control/teatime-latents `
        --annotations E:/langsplat-data/lerf_ovs/label/teatime `
        --ae_checkpoint E:/langsplat-data/official/author-reference/best_ckpt.pth `
        --output E:/langsplat-data/official/author-control/teatime-eval
    if ($LASTEXITCODE -ne 0) {throw 'Author model original-metric control failed'}
} finally {Pop-Location}
} elseif (-not (Test-Path -LiteralPath 'E:/langsplat-data/official/author-control/teatime-eval/metrics.json')) {throw 'No completed control to reuse'}
foreach ($level in @(1,2,3)) {
    $completed="E:/langsplat-data/official/trained/sofa_$level/reproduction-status.json"
    if ((Test-Path -LiteralPath $completed) -and ((Get-Content -LiteralPath $completed -Raw | ConvertFrom-Json).status -eq 'completed')) {continue}
    & $python reproduce_official.py --stage language --cache_language_targets -s E:/langsplat-data/official/preprocessed/sofa `
        -m "E:/langsplat-data/official/trained/sofa_$level" --feature_level $level `
        --language_features_name language_features_dim3_retrained `
        --start_checkpoint E:/langsplat-data/official/preprocessed/sofa/sofa/chkpnt30000.pth
    if ($LASTEXITCODE -ne 0) {throw "Sofa original language training failed at level $level"}
}

& $python verify_language_geometry.py
if ($LASTEXITCODE -ne 0) {throw 'Frozen geometry verification failed'}
& $python render_sofa_trained.py -s E:/langsplat-data/official/preprocessed/sofa `
    -m E:/langsplat-data/official/trained/sofa-latents --checkpoints E:/langsplat-data/official/trained
if ($LASTEXITCODE -ne 0) {throw 'Trained sofa rendering failed'}
Push-Location -LiteralPath (Join-Path $PSScriptRoot 'eval')
try {
    & $python evaluate_3dovs_original.py --features E:/langsplat-data/official/trained/sofa-latents `
        --annotations E:/langsplat-data/official/preprocessed/sofa/segmentations `
        --ae_checkpoint ../autoencoder/ckpt/sofa-original-retrain/best_ckpt.pth `
        --output E:/langsplat-data/official/trained/sofa-eval
    if ($LASTEXITCODE -ne 0) {throw 'Trained sofa metric evaluation failed'}
} finally {Pop-Location}
