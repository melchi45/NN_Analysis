# Runs the training settings of chapters 6.1, 6.3, 6.4 and 6.9 with the CPU
# and with the CUDA backend and writes one CSV log per run, for
# tools/plot_cpu_vs_cuda.py (chapter 6.12).
#
#   pwsh tools/run_cpu_vs_cuda.ps1 -Build build-cuda -Out build-cuda/cpu_vs_cuda `
#        -Shakespeare data/tinyshakespeare.txt
#
# Needs a build with -DNN_USE_CUDA=ON. Modes: "cpu" (NN_CUDA=0), "cuda"
# (default threshold 2^22) and "cuda_all" (NN_CUDA_MIN_WORK=0: every product
# on the GPU). Runs are sequential so they do not compete for the CPU.
param(
    [string]$Build = "build-cuda",
    [string]$Out = "build-cuda/cpu_vs_cuda",
    [string]$Shakespeare = "",
    [string[]]$Only = @()
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$bin = Join-Path $Build "bin"
New-Item -ItemType Directory -Force $Out | Out-Null
if ($IsWindows -or $env:OS -eq "Windows_NT") {
    if ($env:CUDA_PATH) { $env:Path = (Join-Path $env:CUDA_PATH "bin") + ";" + $env:Path }
}
$sample = Join-Path $root "data/sample.txt"

$runs = @(
    @{ name = "iris_mlp"; exe = "mlp_train"; modes = "cpu", "cuda", "cuda_all"; args = @(
        "--data", (Join-Path $root "data/iris.dat"), "--layers", "4,16,3", "--act", "relu", "--loss", "ce",
        "--optim", "adamw", "--lr", "0.01", "--batch", "16", "--epochs", "200", "--standardize", "--seed", "1") },
    @{ name = "charlm"; exe = "charlm_train"; modes = "cpu", "cuda", "cuda_all"; args = @(
        "--text", $sample, "--sample-tokens", "0", "--seed", "1") },
    @{ name = "gpt_sample"; exe = "gpt_train"; modes = "cpu", "cuda", "cuda_all"; args = @(
        "--text", $sample, "--sample-tokens", "0", "--seed", "1") }
)
if ($Shakespeare) {
    $runs += @{ name = "gpt_shakespeare"; exe = "gpt_train"; modes = "cpu", "cuda"; args = @(
        "--text", $Shakespeare, "--block", "128", "--layers", "4", "--heads", "4", "--embd", "128",
        "--batch", "16", "--steps", "2000", "--eval-every", "200", "--sample-tokens", "0", "--seed", "1") }
}

foreach ($r in $runs) {
    if ($Only.Count -gt 0 -and $Only -notcontains $r.name) { continue }
    foreach ($m in $r.modes) {
        Remove-Item env:NN_CUDA, env:NN_CUDA_MIN_WORK -ErrorAction SilentlyContinue
        if ($m -eq "cpu") { $env:NN_CUDA = "0" }
        if ($m -eq "cuda_all") { $env:NN_CUDA_MIN_WORK = "0" }
        $tag = "$($r.name)_$m"
        $log = Join-Path $Out "$tag.csv"
        $extra = @("--log", $log)
        if ($r.exe -ne "mlp_train") { $extra += @("--save", (Join-Path $Out "$tag.ckpt")) }
        Write-Host "== $tag"
        $sw = [Diagnostics.Stopwatch]::StartNew()
        & (Join-Path $bin $r.exe) @($r.args + $extra) | Out-File -Encoding utf8 (Join-Path $Out "$tag.txt")
        if ($LASTEXITCODE -ne 0) { throw "$tag failed with exit code $LASTEXITCODE" }
        Write-Host ("   {0:N1} s (process)" -f $sw.Elapsed.TotalSeconds)
    }
}
Remove-Item env:NN_CUDA, env:NN_CUDA_MIN_WORK -ErrorAction SilentlyContinue
