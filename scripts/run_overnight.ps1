# OncoEval overnight run on the T400 desktop. Resumable: finished items are skipped on re-run.
# Order: five GPU arms -> 1.5B FP32 CPU reference -> optional 3B NF4 -> analyze.
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$S = "C:\Users\karthik.s\oncoeval-venv\Scripts\oncoeval.exe"
Set-Location C:\Users\karthik.s\oncoeval
New-Item -ItemType Directory -Force logs | Out-Null
$log = "logs\overnight.log"
function Log($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Tee-Object -FilePath $log -Append }
function RunArm($model, $name, $extra) {
  Log "== ARM $name start"
  $args = @("score", "--model", $model, "--name", $name) + $extra
  & $S @args 2>&1 | Where-Object { $_ -notmatch "triton|symlink|Developer Mode|warnings.warn|^Warning" } | Tee-Object -FilePath $log -Append
  Log "== ARM $name exit $LASTEXITCODE"
}
Log "START overnight"
RunArm "Qwen/Qwen2.5-0.5B-Instruct" "qwen2.5-0.5b-fp16" @()
RunArm "Qwen/Qwen2.5-0.5B-Instruct" "qwen2.5-0.5b-nf4"  @("--load-in-4bit")
RunArm "Qwen/Qwen2.5-0.5B-Instruct" "qwen2.5-0.5b-int8" @("--load-in-8bit")
RunArm "Qwen/Qwen2.5-1.5B-Instruct" "qwen2.5-1.5b-nf4"  @("--load-in-4bit")
RunArm "Qwen/Qwen2.5-1.5B-Instruct" "qwen2.5-1.5b-int8" @("--load-in-8bit")

$freeGB = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)
Log "Free RAM before CPU reference: $freeGB GB (needs ~6-7 GB; will page if less)"
RunArm "Qwen/Qwen2.5-1.5B-Instruct" "qwen2.5-1.5b-fp32cpu" @("--device", "cpu")

$vramUsed = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
Log "VRAM in use before optional 3B arm: $vramUsed MiB"
if ($vramUsed -lt 900) {
  RunArm "Qwen/Qwen2.5-3B-Instruct" "qwen2.5-3b-nf4" @("--load-in-4bit")
} else {
  Log "Skipped optional 3B arm (VRAM in use >= 900 MiB)"
}

Log "== ANALYZE start"
$files = Get-ChildItem results\*.jsonl | ForEach-Object { $_.FullName }
& $S analyze @files --out report 2>&1 | Tee-Object -FilePath $log -Append
Log "== ANALYZE exit $LASTEXITCODE"
Log "END overnight"
