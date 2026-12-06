# ComfyUI-MiniMaxH3-RDNA4

**Native AMD RDNA 4 (Radeon RX 9070 / RX 9070 XT, 16 GB VRAM / 32 GB RAM, Windows ROCm) accelerator for [MiniMax H3 FL2VA](https://huggingface.co/Comfy-Org/MiniMax-H3) (joint 24fps Video + 32 kHz Stereo Audio) in ComfyUI.**

Drop-in standard ComfyUI custom node (`ComfyUI/custom_nodes/ComfyUI-MiniMaxH3-RDNA4`) — **zero modifications to ComfyUI core files**. Removes the 6 bottlenecks that previously made MiniMax H3 crawl or crash on 16 GB AMD Windows systems, achieving **6.76 s/it on 5.17s 480p** (27s pure sampling, **11.9× faster** than stock), **8.08 s/it even while background 3D/Unity apps hold ~4 GB VRAM** (vs `63.17 s/it` without dynamic WDDM reserve), and **23.7 s/it on full 5.17s native 768p (`1344×768`)** while preserving `W6A8` temporal fidelity (`cos = 0.99982`, `relL2 = 0.0198`, temporal L1 `2.11–3.10`)!

---

## Verified Benchmarks (AMD Radeon RX 9070 16 GB + 32 GB RAM, Windows 11, ROCm 7.2)

| Workload | Setup | Stage 1 (Qwen3-VL-32B) | Stage 2 (DiT Sampling) | Steady `s/it` | Stage 3 (VAEs) | Temporal L1 (lower = smoother) |
|---|---|---:|---:|---:|---:|---:|
| `640×384` `56f` (2.33s) 4-step T2VA | Stock `W6A8 + LoRA + SDPA` | `142.1s` | `61.0s` | `7.38 s/it` | `4.1s` | `3.40` |
| `640×384` `56f` (2.33s) 4-step T2VA | **This Pack (`W6A8 Fused + Sage INT8`)** | **`18.2s`** (`7.8×`) | **`19.8s`** (`6s` pure) | **`1.53 s/it`** (`4.8×`) | `4.2s` | `3.90` |
| **`864×480` `124f` (5.17s) 4-step T2VA** | Stock `W6A8 + LoRA + SDPA` | `142.1s` | `348.2s` | `80.7 s/it` | `6.2s` | `3.26` |
| **`864×480` `124f` (5.17s) 4-step T2VA** | Stock `W6A8 + Runtime LoRA` (`resv 4.0`) | `18.2s` | `>800s` | `246.5 s/it` | — | — |
| **`864×480` `124f` (5.17s) 4-step T2VA** | **This Pack (`W6A8 Fused + Sage INT8 + resv 4.0`)** | **`18.2s`** (`7.8×`) | **`43.7s`** (`27.1s` pure) | **`6.76 s/it`** (**`11.9×`**) | `6.3s` | **`2.11`** (silky smooth!) |
| **`864×480` `124f` w/ 3.9 GB bg GPU apps (Unity)** | Before v1.1 (`resv 4.0` + `RAMPressureCache` leak) | `21s` | `>240s` (timeout) | `63.17 s/it` | — | — |
| **`864×480` `124f` w/ 3.9 GB bg GPU apps (Unity)** | **v1.1 (`RAM-Cache GC + Dynamic WDDM Reserve`)** | **`21s`** | **`24.8s`** (3-step) | **`8.08 s/it`** (**`7.8×`**) | **`6.3s`** | Zero WDDM spill (`13.32G` peak) |
| **Native 768p `1344×768` `124f` (5.17s) 4-step** | **This Pack (`W6A8 Fused + Sage INT8 + resv 4.0`)** | **`18.2s`** | **`110.1s`** (`95s` pure) | **`23.73 s/it`** | `10.4s` | **`3.10`** (silky smooth!) |
| **I2VA `640×640` `73f` (3.04s) 8-step Anime** | Stock `NVFP4 + W6A8 + LoRA` | `>360s` (timeout) | — | — | — | — |
| **I2VA `640×640` `73f` (3.04s) 8-step Anime** | **This Pack (`W6A8 8-step Fused + Sage INT8 + resv 4.0`)** | **`19.7s`** (**`>18×`**) | **`47.3s`** | **`~4.0 s/it`** | `5.2s` | Smooth natural motion |

---

## What This Pack Fixes (6 Root-Cause Breakthroughs)

1. **Qwen3-VL-32B Native RDNA 4 W4A8 + Bypassing ComfyUI's Forced FP32 Dequant Lock (`142s → 18.2s`, I2V `>360s → 19.7s`)**
   - Stock `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` uses emulated NVFP4 on AMD + 100 AWQ `pre_quant_scale` tensors.
   - Even after converting to native RDNA 4 `asym_w4a8_int8` (with all 100 `pre_quant_scale` tensors folded in FP32, `cos=0.99980` after 50 layers), stock ComfyUI `sd1_clip` sets `_full_precision_mm = True` and `model_patcher` sets `comfy_force_cast_weights = True`, forcing every linear layer to dequantize to FP32 on every forward pass.
   - Our non-invasive class-level `MiniMaxQwen3VL.forward` hook (serialized per encoder, respecting each layer's `_disabled_formats` and patch functions, and restoring every flag in `finally`) lifts both flags strictly during eligible `MiniMaxQwen3VL` forward passes and runs hidden states in BF16, dispatching directly to `comfy_kitchen.backends.hip.w4a8_int8_linear`.

2. **Offline Turbo LoRA Fusion into `W6A8_g32` (`246 s/it → 6.76 s/it`, Eliminates 4-bit Temporal Jitter)**
   - Why **not** 4-bit DiT (`W4A8`)? In our A/B tests, 4-bit DiT quantization (`7.4%` weight relL2 across 48 blocks) caused visible temporal shimmer (`mean_L1: 10.2–14.7` vs `2.1–3.1` in `W6A8`), AND `W6A8_g32` is actually **faster** on RDNA 4 HIP (`8.28 ms` vs `10.02 ms`, no codebook LUT!).
   - Why offline fusion? When `comfy_aimdo` streams a few blocks on a 16 GB GPU, a runtime LoRA forces per-step `W6A8 dequant → B@A add → W6A8 requant` (**246.5 s/it**). Pre-fusing the Turbo LoRA offline (`cos = 0.99982`, `relL2 = 0.0198`) removes 100% of runtime LoRA cost.

3. **Windows WDDM 16 GB Dedicated-GDDR6 Ceiling (`--reserve-vram 4.0` + `--use-ck-attention`)**
   - On Windows 11 WDDM with 16 GB AMD GPUs, permanent VRAM allocations exceeding **~12.5 GiB** silently spill into PCIe GTT shared memory, slowing single-layer `W6A8` GEMMs **10×** (`8.6 ms → 86.4 ms`).
   - Setting `--reserve-vram 4.0` caps active allocations strictly below `~12.5 GiB` dedicated GDDR6 while `comfy_aimdo`'s async PCIe 4.0 x16 prefetch overlaps the remaining ~4 GB of streamed weights completely behind GPU compute (`6.76 s/it` on 5.17s 480p!).
   - Passing `--use-ck-attention` activates `comfy_kitchen`'s native RDNA 4 HIP Sage INT8 attention (**3.19×** faster than AOTriton SDPA, `cos=0.99988`, zero external SageAttention compilation required).

4. **Calibrated `MiniMaxH3` Packed-AV Activation Memory Estimation**
   - Stock `comfy.sampler_helpers.estimate_memory` always probes with `batch_size * 2` (even for single-condition Turbo `BasicGuider`, CFG=1) and overestimates packed AV activation memory by ~2×. Our hook fixes single-cond probing and calibrates the activation estimate to `0.60×` strictly for `MiniMaxH3` models (multi-cond CFG>1 remains safely accounted for).

5. **`RAMPressureCache` 6.84 GiB Cyclic-VRAM Leak Guard (ComfyUI 0.46+ on 32 GB RAM)**
   - When 32 GB system RAM tightens during Stage 2 DiT loads, ComfyUI's default `RAMPressureCache.ram_release()` deletes the 32B `CLIPLoader` cache entry without running `gc.collect()` or `soft_empty_cache()`. Because `comfy.ops._combined_linear` (`q/k/v` + `gate/up`, 65% of Qwen3-VL-32B weights) holds Python reference cycles, **`~6.84 GiB` of live GPU tensors stay leaked on the GPU**, starving `MiniMaxH3` from `9.29 GiB` down to `3.12 GiB` loaded (`43–80 s/it`).
   - Our `RAMPressureCache.ram_release` guard + zero-overhead `pre_load_models_gpu` orphan-tensor safety belt runs `gc.collect()` + `cleanup_models()` + `soft_empty_cache()` right on cache eviction, reclaiming 100% of leaked cyclic GPU tensors while keeping system RAM eviction intact.

6. **Windows ROCm Dynamic WDDM Reserve (`63.17 s/it → 8.08 s/it` with Background GPU Apps)**
   - Unlike NVIDIA `cudaMemGetInfo()`, AMD ROCm's `hipMemGetInfo()` on Windows WDDM does **not** subtract VRAM dedicated to other running apps (Unity, Blender, browsers, local LLMs). ComfyUI therefore assumes all 16 GiB are free and breaches Windows WDDM's `~14.5 GiB` dedicated GDDR6 wall, demoting active tensors to PCIe GTT (`8×–10×` slowdown).
   - A zero-subprocess Windows PDH reader (`<0.2 ms`, strictly filtered to the active discrete GPU LUID) automatically adds only the excess background VRAM above the normal `~0.55 GiB` desktop baseline to `extra_reserved_memory()` — and drops right back to `+0.00 GiB` as soon as background apps close (no ComfyUI restart needed, zero double-patching alongside `ComfyUI-QwenImage21-RDNA4`).

---

## Installation (Standard ComfyUI Custom Node)

### 1. Install the Custom Node

Clone into your `ComfyUI/custom_nodes/` folder (or install via ComfyUI Manager -> **Install via Git URL**):

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/ruina37520198-a11y/ComfyUI-MiniMaxH3-RDNA4.git
```

No extra `pip` dependencies are needed — it uses ComfyUI's bundled ROCm PyTorch (`2.9+rocm7.2+`), `comfy_kitchen`, and `safetensors`.

### 2. Get the RDNA 4 Pre-Converted Weights (Two Options)

**Option A — Download Ready-to-Use Weights from Hugging Face:**
- **[Roland2531/MiniMax-H3-RDNA4-RX9070](https://huggingface.co/Roland2531/MiniMax-H3-RDNA4-RX9070)**
  - `text_encoders/qwen3vl_32b_minimax_h3_w4a8_rdna4.safetensors` (`14.16 GB`) → place in `ComfyUI/models/text_encoders/`
  - `diffusion_models/minimax_h3_fl2va_turbo4_w6a8_fused.safetensors` (`14.89 GB`) → place in `ComfyUI/models/diffusion_models/`
  - `diffusion_models/minimax_h3_fl2va_turbo8_w6a8_fused.safetensors` (`14.89 GB`) → place in `ComfyUI/models/diffusion_models/`
- Also download the two official VAEs from [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3):
  - `minimax_h3_sol_vae_int8_convrot.safetensors` (`1.85 GB`) → `ComfyUI/models/vae/`
  - `minimax_h3_audio_vae_fp32.safetensors` (`0.56 GB`) → `ComfyUI/models/vae/`

**Option B — Convert Locally from Official `Comfy-Org/MiniMax-H3` Weights (layer-by-layer streaming to disk):**

```powershell
# 1. Convert Qwen3-VL-32B NVFP4 AWQ -> Native RDNA 4 W4A8 (folds 100 AWQ pre_quant_scale tensors)
python ComfyUI\custom_nodes\ComfyUI-MiniMaxH3-RDNA4\scripts\convert_qwen3vl_w4a8.py `
  --src path\to\qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors `
  --dst path\to\text_encoders\qwen3vl_32b_minimax_h3_w4a8_rdna4.safetensors

# 2. Offline-fuse DiT W6A8 + Turbo 4-step (or 8-step) LoRA -> Near-lossless W6A8 (cos=0.99982, relL2=0.0198)
python ComfyUI\custom_nodes\ComfyUI-MiniMaxH3-RDNA4\scripts\fuse_dit_w6a8.py `
  --src path\to\minimax_h3_fl2va_pruned_w6a8.safetensors `
  --lora path\to\minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors `
  --dst path\to\diffusion_models\minimax_h3_fl2va_turbo4_w6a8_fused.safetensors
```

### 3. Launch ComfyUI with WDDM-Safe RX 9070 Flags

Copy [`scripts/run_amd_gpu_minimax_fast.bat`](scripts/run_amd_gpu_minimax_fast.bat) to your `ComfyUI_windows_portable\` folder and double-click it, or launch with:

```bat
set TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
.\python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build --use-ck-attention --reserve-vram 4.0
```

### 4. Load Included Workflows

Drag and drop either flat, self-contained workflow from `workflows/` into ComfyUI (no external LoRA file required — the fused `UNETLoader` connects directly to `BasicGuider` and `BasicScheduler`):
- `workflows/MiniMaxH3_T2VA_RX9070_4step_W6A8.json` (5.17s `864×480` 4-step T2VA)
- `workflows/MiniMaxH3_I2VA_RX9070_8step_W6A8.json` (3.04s `640×640` 8-step I2VA)

An optional read-only **`MiniMax H3 RDNA 4 Status`** node (under `MiniMax H3 / RDNA4`) reports active hooks, VRAM headroom, `--reserve-vram`, live dynamic WDDM reserve, and attention backend. Control hooks via environment variables:
- `MINIMAX_H3_RDNA4_DISABLE=1` — disables all hooks cleanly
- `MINIMAX_H3_RDNA4_DISABLE_CLIP=1` — disables only the `MiniMaxQwen3VL` W4A8 hook
- `MINIMAX_H3_RDNA4_DISABLE_MEM=1` — disables only the `MiniMaxH3` VRAM calibration hook
- `MINIMAX_H3_RDNA4_DISABLE_WDDM_GUARD=1` (or `RDNA_VRAM_DISABLE_DYNAMIC_RESERVE=1`) — disables Windows ROCm dynamic WDDM reserve live
- `MINIMAX_H3_RDNA4_DISABLE_RAM_CACHE_GC=1` (or `RDNA_VRAM_DISABLE_RAM_CACHE_GC=1`) — disables `RAMPressureCache` cyclic-VRAM GC guard live
- `MINIMAX_H3_RDNA4_ACT_SCALE=0.60` — overrides single-condition activation calibration (`0.35..1.00`)

Run the zero-GPU pure-CPU verification suite anytime:

```powershell
.\python_embeded\python.exe ComfyUI\custom_nodes\ComfyUI-MiniMaxH3-RDNA4\tests\test_minimax_rdna4_cpu.py
```

---

## 繁體中文快速安裝說明（RX 9070 16 GB / Windows）

1. **像一般節點一樣安裝**：把本倉庫放到 `ComfyUI/custom_nodes/ComfyUI-MiniMaxH3-RDNA4`（或透過 ComfyUI Manager 貼上 Git 網址安裝），無須安裝額外套件、不修改任何 ComfyUI 原檔。
2. **下載權重或自行轉檔**：
   - 直接從 Hugging Face [Roland2531/MiniMax-H3-RDNA4-RX9070](https://huggingface.co/Roland2531/MiniMax-H3-RDNA4-RX9070) 下載預轉好的 `qwen3vl_32b_minimax_h3_w4a8_rdna4.safetensors` 與 `minimax_h3_fl2va_turbo{4|8}_w6a8_fused.safetensors`（或用 `scripts/` 內附的逐層串流腳本自行從官方原檔轉出）。
   - 另由 [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) 下載兩個 VAE（`minimax_h3_sol_vae_int8_convrot.safetensors` 與 `minimax_h3_audio_vae_fp32.safetensors`）。
3. **關鍵啟動參數**：Windows 16 GB 卡務必帶 **`--use-ck-attention --reserve-vram 4.0`**（避開 Windows WDDM ~12.5 GiB GTT 換頁牆，5.17 秒 480p 實測 **`6.76 s/it`**、原生 768p 5.17 秒實測 **`23.7 s/it`**，保留 `W6A8` 時序平滑度、`cos=0.99982`）。v1.1 內建 **`RAMPressureCache` 6.84 GB 循環顯存外洩回收**與 **Windows ROCm 動態 WDDM 補償**，即使背景開著 Unity／Blender 佔用近 4 GB 顯存，也能自動從 `63.17 s/it` 穩回 **`8.08 s/it`**，關掉背景程式後免重啟自動恢復滿速。
4. 拖入 `workflows/` 內建精簡直連工作流即可開跑（已直接把融合後的 `UNETLoader` 接到 `BasicGuider` 與 `BasicScheduler`，無須下載或掛載額外 LoRA 檔）。

---

## License & Attribution

- Code and scripts in this repository are released under the **MIT License**.
- MiniMax H3 weights and derivative quantized/fused weights are governed by the upstream **[MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)** (original model by **MiniMaxAI**, ComfyUI packaging by **Comfy-Org**).
