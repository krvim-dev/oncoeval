# Running OncoEval on a Windows 11 desktop with an NVIDIA T400 (4 GB)

Target machine (verified from `nvidia-smi` / `msinfo32` on 4 Dec 2026): NVIDIA T400 4 GB (Turing,
compute capability 7.5, no tensor cores, WDDM driver 596.36, CUDA 13.2 driver), Intel i5-12500
(6 cores / 12 threads), 16 GB RAM, Windows 11 Pro 26300. **Only ~3.2 GB of VRAM and, at the time
of the snapshot, 2.6 GB of RAM were free.** Everything below is an estimate unless marked measured.

## 0. Before every run

- Close Tableau, Signal, Comet, the second Chrome window and anything else heavy. You need
  **≥ 8 GB free RAM** for the CPU reference run of the 1.5B model and ≥ 3 GB free VRAM for the GPU arms.
- Check free VRAM: `nvidia-smi` → "Memory-Usage" should read well under 1000 MiB before you start.
- Do not run two scoring jobs at once.

## 1. One-time setup (PowerShell, ~15 min + downloads)

```powershell
# 1. Python 3.11 or 3.12 from python.org (tick "Add to PATH"). 3.13 also works with current PyTorch.
python --version

# 2. Unzip oncoeval.zip, then:
cd C:\Users\<you>\oncoeval
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 3. PyTorch with CUDA (driver 13.2 runs CUDA 12.x wheels). cu126 is the safe choice.
pip install torch --index-url https://download.pytorch.org/whl/cu126
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# expected:  2.x.x+cu126 True NVIDIA T400 4GB

# 4. The package and its scoring dependencies
pip install -e ".[score,dev]"
pip install bitsandbytes          # Windows wheels exist for recent versions; if this fails see §5
python -c "import bitsandbytes, transformers; print(bitsandbytes.__version__, transformers.__version__)"

# 5. Tests (no model, no internet needed) — expected: "24 passed, 1 skipped" or "25 passed"
pytest -q
```

If PowerShell refuses to run `Activate.ps1`:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then retry.

## 2. Data (needs internet; ~2 min)

```powershell
oncoeval prepare
# prints JSON with n_source_rows (4183 for the validation split) and n_selected (the oncology subset).
# Writes data\medmcqa_onc.jsonl and data\medmcqa_onc.stats.json

oncoeval audit --n 100
# Writes data\audit_sample.csv. Open in Excel, fill Y/N per row, keep the file.
```

Record `n_selected` in `docs/RESULTS.md`. If it is below ~250, say so in the write-up: CIs will be ±6 pp.

## 3. Smoke test (~2 min)

```powershell
oncoeval score --model Qwen/Qwen2.5-0.5B-Instruct --name smoke --limit 10 --permutations 1
# expected: "Loading Qwen/Qwen2.5-0.5B-Instruct ..." then "Scored 10 prompts in Ns -> results/smoke.jsonl"
python -c "import json;r=[json.loads(l) for l in open('results/smoke.jsonl')];print(sum(x['letter_mass'] for x in r)/len(r))"
# letter_mass should be > 0.9. If it is < 0.5 the model is not following the A–D format: stop and report.
```

Delete `results\smoke.jsonl` afterwards so it is not picked up by `analyze`.

## 4. The pre-registered runs (model × precision)

Model names (`--name`) are what appear in the report. Keep them exactly as below.

| Arm | Command | Where it runs | Est. memory | Est. time for ~300 items × 4 rotations |
|---|---|---|---|---|
| A-fp16 | `oncoeval score --model Qwen/Qwen2.5-0.5B-Instruct --name qwen2.5-0.5b-fp16` | GPU | ~1.2 GB VRAM | 5–10 min |
| A-int8 | `oncoeval score --model Qwen/Qwen2.5-0.5B-Instruct --name qwen2.5-0.5b-int8 --load-in-8bit` | GPU | ~0.8 GB | 15–30 min (LLM.int8 is slow) |
| A-nf4 | `oncoeval score --model Qwen/Qwen2.5-0.5B-Instruct --name qwen2.5-0.5b-nf4 --load-in-4bit` | GPU | ~0.6 GB | 10–20 min |
| B-ref | `oncoeval score --model Qwen/Qwen2.5-1.5B-Instruct --name qwen2.5-1.5b-fp32cpu --device cpu` | **CPU** (FP16 weights ≈ 3.1 GB do not fit the T400) | ~6–7 GB RAM | 1–3 h |
| B-int8 | `oncoeval score --model Qwen/Qwen2.5-1.5B-Instruct --name qwen2.5-1.5b-int8 --load-in-8bit` | GPU | ~1.9 GB | 45–90 min |
| B-nf4 | `oncoeval score --model Qwen/Qwen2.5-1.5B-Instruct --name qwen2.5-1.5b-nf4 --load-in-4bit` | GPU | ~1.3 GB | 30–60 min |
| C-nf4 (optional) | `oncoeval score --model Qwen/Qwen2.5-3B-Instruct --name qwen2.5-3b-nf4 --load-in-4bit` | GPU | ~2.3 GB — borderline | 1–2 h |

Notes
- Arm B's reference is FP32 on CPU, not FP16 on GPU. Log this in the protocol's deviations table
  ("FP16 weights of the 1.5B model exceed free VRAM on a 4 GB T400; FP32 CPU used as the full-precision reference").
- The scorer **resumes**: if a run is interrupted, re-run the same command and it continues.
- Progress prints every 25 items. Leave the machine alone during GPU runs.
- 4B models (MedGemma-4B, Qwen3-4B) in NF4 need ~2.5–2.8 GB plus CUDA context; with ~3.2 GB free this
  is likely to fail with an out-of-memory error. Try only after everything else is done, and only if
  `nvidia-smi` shows < 500 MiB in use.

## 5. If something breaks

| Symptom | Likely cause | Fix |
|---|---|---|
| `torch.cuda.is_available()` is False | CPU-only torch installed | `pip uninstall torch` then reinstall with the `--index-url .../cu126` line |
| `pip install bitsandbytes` fails or `import bitsandbytes` errors on Windows | no wheel for your Python/torch combo | run only the fp16 / fp32cpu arms; mark INT8/NF4 as "not run (bitsandbytes unavailable on Windows)" in the deviations log. Do not spend more than 30 min on this. |
| `CUDA out of memory` | not enough free VRAM | close GPU-using apps (Chrome uses the GPU); retry; drop to the next smaller arm |
| Model download hangs | network / proxy at work | set `HF_HUB_ENABLE_HF_TRANSFER=0`; retry; or download at home |
| `letter_mass` < 0.5 in the smoke test | prompt/template mismatch | stop; inspect the first 3 rows of the smoke file and check the chat template |
| App Control / antivirus blocks a DLL | enterprise policy (App Control for Business was *enforced* on the hospital workstation, user-mode policy *off*) | if torch's CUDA DLLs are blocked you will see "DLL load failed"; this needs IT, not a workaround |

## 6. Analysis and figures

```powershell
oncoeval analyze results\qwen2.5-0.5b-*.jsonl results\qwen2.5-1.5b-*.jsonl --out report
# Writes report\report.md, report\summary.json, and four PNGs.
```

Open `report\report.md`. Then, before reading anything else, write down for each hypothesis in
`docs/PROTOCOL.md` whether it held. Anything you look at afterwards is **exploratory** and must be labelled so.

## 7. Push to GitHub (from this folder, after creating an empty repo `oncoeval`)

```powershell
git config user.name  "<your name>"
git config user.email "<your GitHub noreply email>"
git commit --amend --reset-author --no-edit        # makes the scaffold commit yours
git remote add origin https://github.com/<you>/oncoeval.git
git push -u origin main
```

Commit `docs/PROTOCOL.md` **before** the first `oncoeval score`.
Commit the result files and the report after the runs; never edit result files by hand.

## 8. Windows notes added on the first real run (4 Dec 2026, measured)

- torch 2.11.0+cu128, transformers 5.26.0, bitsandbytes 0.50.2 all import and see the T400.
  The cu128 wheels work with driver 596.36; cu126 was not needed.
- transformers 5 pulls `kernels-community/liger-kernels` from the Hub on first load and fails with a Triton
  import error. The scorer passes `use_kernels=False`; no action needed.
- The 0.5B model scores 10 prompts in 10 s on the T400 (FP16), so a 102-item × 4-rotation arm is ~7 min.
- `scripts\run_gpu_arms.ps1` runs the five GPU arms in order and appends to `logs\gpu_arms.log`. It is
  resumable: run it again after an interruption and finished items are skipped.
- The venv used here lives at `C:\Users\karthik.s\oncoeval-venv` (outside the repo and outside OneDrive).
