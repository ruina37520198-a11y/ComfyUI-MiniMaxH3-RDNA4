@echo off
cd /d "%~dp0"
REM Place this file in your ComfyUI_windows_portable root directory (beside run_amd_gpu.bat).
REM --use-ck-attention  : Enables native AMD RDNA 4 HIP Sage INT8 Attention (~3.2x faster, cos=0.99988)
REM --reserve-vram 4.0  : Keeps permanent VRAM allocations strictly below Windows WDDM's ~12.5 GiB
REM                       dedicated GDDR6 threshold on 16 GB cards, eliminating 10x PCIe GTT spill!
set TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
set HF_HUB_DISABLE_TELEMETRY=1
.\python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build --use-ck-attention --reserve-vram 4.0 %*
pause
