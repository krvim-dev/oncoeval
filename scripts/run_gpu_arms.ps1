# OncoEval: the five GPU arms on the T400, one after another. Resumable: re-run to continue.
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$S = "C:\Users\karthik.s\oncoeval-venv\Scripts\oncoeval.exe"
Set-Location C:\Users\karthik.s\oncoeval
$arms = @(
  @("Qwen/Qwen2.5-0.5B-Instruct", "qwen2.5-0.5b-fp16"),
  @("Qwen/Qwen2.5-0.5B-Instruct", "qwen2.5-0.5b-nf4", "--load-in-4bit"),
  @("Qwen/Qwen2.5-0.5B-Instruct", "qwen2.5-0.5b-int8", "--load-in-8bit"),
  @("Qwen/Qwen2.5-1.5B-Instruct", "qwen2.5-1.5b-nf4", "--load-in-4bit"),
  @("Qwen/Qwen2.5-1.5B-Instruct", "qwen2.5-1.5b-int8", "--load-in-8bit")
)
"START $(Get-Date)" | Tee-Object -FilePath logs\gpu_arms.log -Append
foreach ($a in $arms) {
  "== $($a[1]) $(Get-Date -Format HH:mm)" | Tee-Object -FilePath logs\gpu_arms.log -Append
  & $S score --model $a[0] --name $a[1] $a[2..($a.Length-1)] 2>&1 | Where-Object { $_ -notmatch "triton|symlink|Developer Mode|warnings.warn|Warning" } | Tee-Object -FilePath logs\gpu_arms.log -Append
  "exit $LASTEXITCODE" | Tee-Object -FilePath logs\gpu_arms.log -Append
}
"END $(Get-Date)" | Tee-Object -FilePath logs\gpu_arms.log -Append
