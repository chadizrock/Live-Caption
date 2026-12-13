# Builds dist\LiveCaptionTranslator\LiveCaptionTranslator.exe (no Python needed to run it)
# Local use:  pip install -r requirements.txt pyinstaller ; powershell -File installer\build.ps1
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

python -m PyInstaller --noconfirm --clean --windowed --name LiveCaptionTranslator `
  --collect-all faster_whisper `
  --collect-all ctranslate2 `
  --collect-all onnxruntime `
  --collect-all av `
  --collect-all tokenizers `
  --collect-all pyaudiowpatch `
  --collect-submodules deep_translator `
  --hidden-import scipy.signal `
  windows_app.py

if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
Write-Host "Built dist\LiveCaptionTranslator"
