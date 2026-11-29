$ErrorActionPreference='Stop'
Add-Type -TypeDefinition 'using System.Runtime.InteropServices; public static class LangSplatRunPower { [DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags); }'
# Process-scoped idle-sleep prevention; critical-battery safety and lid policy stay intact.
$null=[LangSplatRunPower]::SetThreadExecutionState([uint32]2147483649)
$env:MKL_THREADING_LAYER='SEQUENTIAL'
$env:OMP_NUM_THREADS='1'
$env:PYTHONUNBUFFERED='1'
Set-Location -LiteralPath $PSScriptRoot
$python='E:/langsplat-envs/official-runtime/Scripts/python.exe'
$source='E:/langsplat-data/lerf_ovs/teatime'
$trained='E:/langsplat-data/official/trained'
$rgb='E:/langsplat-data/official/teatime-rgb30000-fixed/chkpnt30000.pth'
if (Test-Path "$trained/teatime-eval-original/metrics.json") {
    Write-Output 'Completed teatime result already exists; preserving matched AE, features and language models.'
    exit 0
}
$status='E:/langsplat-data/official/teatime-preprocess-status.json'
$control=Get-Content 'E:/langsplat-data/official/author-control/teatime-recheck-20261117/metrics.json' -Raw | ConvertFrom-Json
if ($control.query_view_pairs -ne 59 -or [math]::Abs($control.mean_iou-.649841748933648) -gt .000001) {throw 'Author recheck prerequisite did not match frozen control'}
while ($true) {
    try {$state=Get-Content -LiteralPath $status -Raw | ConvertFrom-Json} catch {Start-Sleep -Seconds 1; continue}
    if ($null -eq $state) {Start-Sleep -Seconds 1; continue}
    if ($state.status -eq 'failed') {throw 'Preprocessing failed; inspect its log before proceeding'}
    if ($state.status -eq 'completed') {break}
    Start-Sleep -Seconds 5
}
if ($state.completed.Count -ne 177) {throw 'Incomplete input features'}
& $python validate_teatime_features.py
if ($LASTEXITCODE -ne 0) {throw 'Invalid raw CLIP/SAM inputs'}
if ((Test-Path "$trained/teatime_1/reproduction-status.json") -or (Test-Path "$trained/teatime_2/reproduction-status.json") -or (Test-Path "$trained/teatime_3/reproduction-status.json")) {
    if (-not (Test-Path 'autoencoder/ckpt/teatime-original-177/best_ckpt.pth')) {throw 'Language models exist but matching AE is missing; do not retrain it silently'}
    & $python validate_teatime_features.py --encoded
    if ($LASTEXITCODE -ne 0) {throw 'Language models exist but encoded targets are invalid'}
} else {
& $python run_autoencoder_original.py --dataset_path $source --dataset_name teatime-original-177 --disable_anomaly_debug
if ($LASTEXITCODE -ne 0) {throw 'Teatime AE training failed'}
Push-Location autoencoder
try {
    & $python test.py --dataset_path $source --dataset_name teatime-original-177 --output_dir "$source/language_features_dim3_retrained177"
    if ($LASTEXITCODE -ne 0) {throw 'Teatime AE encoding failed'}
} finally {Pop-Location}
& $python validate_teatime_features.py --encoded
if ($LASTEXITCODE -ne 0) {throw 'Invalid encoded CLIP/SAM inputs'}
}
foreach ($level in @(1,2,3)) {
    $path="$trained/teatime_$level/reproduction-status.json"
    if ((Test-Path $path) -and ((Get-Content $path -Raw | ConvertFrom-Json).status -eq 'completed')) {continue}
    & $python reproduce_official.py --stage language --cache_language_targets -s $source -m "$trained/teatime_$level" `
        --feature_level $level --language_features_name language_features_dim3_retrained177 --start_checkpoint $rgb
    if ($LASTEXITCODE -ne 0) {throw "Teatime language training failed at level $level"}
}
& $python verify_language_geometry.py --rgb $rgb --trained $trained --scene teatime
if ($LASTEXITCODE -ne 0) {throw 'Teatime frozen geometry verification failed'}
& $python render_official_control.py -s $source -m "$trained/teatime-latents" --checkpoint_root $trained `
    --annotations E:/langsplat-data/lerf_ovs/label/teatime --scope self-trained
if ($LASTEXITCODE -ne 0) {throw 'Teatime rendering failed'}
Push-Location eval
try {
    & $python evaluate_streamed.py --features "$trained/teatime-latents" --annotations E:/langsplat-data/lerf_ovs/label/teatime `
        --ae_checkpoint ../autoencoder/ckpt/teatime-original-177/best_ckpt.pth --output "$trained/teatime-eval-original" --scope self-trained
    if ($LASTEXITCODE -ne 0) {throw 'Teatime evaluation failed'}
} finally {Pop-Location}
