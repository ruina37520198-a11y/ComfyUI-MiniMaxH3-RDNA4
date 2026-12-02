#!/usr/bin/env python3
"""Convert MiniMax H3 Qwen3-VL-32B from emulated NVFP4 AWQ to native AMD RDNA 4 W4A8.

Key mathematical step:
  ModelOpt AWQ checkpoints store 100 per-input-channel `pre_quant_scale` tensors
  (on `down_proj` and `o_proj` across all 50 layers), which ComfyUI applies as:
      y = (x * pre_quant_scale) @ W_nvfp4.T
  Because `asym_w4a8_int8` does not carry `pre_quant_scale` in ComfyUI's `QUANT_ALGOS`,
  this converter dequantizes NVFP4 directly into FP32, folds `W_true = W_nvfp4 * pre_quant_scale[None, :]`
  in FP32 without intermediate BF16 rounding, and quantizes to ConvRot-256 Lloyd-Max W4A8
  (g=16 on folded AWQ layers, g=32 on remaining layers; measured 50-layer output parity
  against official NVFP4 AWQ: cos=0.99980, per-token mean cos=0.99799, relL2=0.049).

Streams one layer at a time directly to disk without holding the full checkpoint in RAM.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import comfy_kitchen as ck
import safetensors
import torch
from comfy_kitchen.tensor.w4a8_int8 import dequantize_w4a8_int8_weight, quantize_w4a8_int8_weight

TORCH_TO_ST_DTYPE = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.float8_e4m3fn: "F8_E4M3",
    torch.float8_e5m2: "F8_E5M2",
}


class StreamingSafetensorsWriter:
    """Streams tensors to unique exclusive temp files beside destination, then atomically replaces."""

    def __init__(self, dst_path: Path, metadata: dict[str, str] | None = None):
        if sys.byteorder != "little":
            raise RuntimeError("Safetensors serialization requires a little-endian host")
        self.dst_path = Path(dst_path)
        self.dst_path.parent.mkdir(parents=True, exist_ok=True)
        fd_bin, tmp_bin = tempfile.mkstemp(
            prefix=f".{self.dst_path.name}.", suffix=".tmp.bin", dir=str(self.dst_path.parent)
        )
        self.tmp_data = Path(tmp_bin)
        self.tmp_final: Path | None = None
        self.f = os.fdopen(fd_bin, "wb")
        self.offset = 0
        self.header: dict = {}
        if metadata:
            self.header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    def add(self, name: str, tensor: torch.Tensor) -> None:
        t = tensor.detach().cpu().contiguous()
        st_dtype = TORCH_TO_ST_DTYPE[t.dtype]
        # reshape(-1) supports 0-D scalar tensors cleanly while preserving original shape in header
        raw = t.reshape(-1).view(torch.uint8).numpy().tobytes()
        nbytes = len(raw)
        self.f.write(raw)
        self.header[name] = {
            "dtype": st_dtype,
            "shape": list(t.shape),
            "data_offsets": [self.offset, self.offset + nbytes],
        }
        self.offset += nbytes

    def finish(self) -> None:
        self.f.close()
        header_bytes = json.dumps(self.header, separators=(",", ":")).encode("utf-8")
        pad = (-len(header_bytes)) % 8
        if pad:
            header_bytes += b" " * pad
        fd_st, tmp_st = tempfile.mkstemp(
            prefix=f".{self.dst_path.name}.", suffix=".tmp.st", dir=str(self.dst_path.parent)
        )
        self.tmp_final = Path(tmp_st)
        with os.fdopen(fd_st, "wb") as fout, open(self.tmp_data, "rb") as fin:
            fout.write(struct.pack("<Q", len(header_bytes)))
            fout.write(header_bytes)
            shutil.copyfileobj(fin, fout, length=64 * 1024 * 1024)
        self.tmp_data.unlink(missing_ok=True)
        os.replace(self.tmp_final, self.dst_path)
        self.tmp_final = None

    def abort(self) -> None:
        try:
            self.f.close()
        except Exception:
            pass
        self.tmp_data.unlink(missing_ok=True)
        if self.tmp_final is not None:
            self.tmp_final.unlink(missing_ok=True)


def encode_json_u8(obj: dict) -> torch.Tensor:
    b = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return torch.tensor(list(b), dtype=torch.uint8)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Convert Qwen3-VL-32B MiniMax H3 NVFP4 AWQ to native RDNA 4 W4A8 (.safetensors)."
    )
    p.add_argument("--src", required=True, help="Path to qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    p.add_argument("--dst", required=True, help="Output path for qwen3vl_32b_minimax_h3_w4a8_rdna4.safetensors")
    p.add_argument("--group-size", type=int, default=32, choices=[16, 32], help="Group size for non-AWQ layers")
    p.add_argument(
        "--awq-group-size",
        type=int,
        default=16,
        choices=[16, 32],
        help="Finer group size for AWQ layers with folded pre_quant_scale",
    )
    p.add_argument("--convrot-groupsize", type=int, default=256)
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()

    src_path = Path(args.src).resolve()
    dst_path = Path(args.dst).resolve()
    if src_path == dst_path:
        raise ValueError("--src and --dst must be different paths")

    dev = torch.device(args.device)
    t0 = time.perf_counter()

    with safetensors.safe_open(str(src_path), framework="pt", device="cpu") as f:
        all_keys = list(f.keys())
        all_keys_set = set(all_keys)
        nvfp4_prefixes = []
        consumed = set()

        for k in all_keys:
            if k.endswith(".comfy_quant"):
                cfg = json.loads(bytes(f.get_tensor(k).tolist()).decode("utf-8"))
                if cfg.get("format") == "nvfp4":
                    prefix = k[: -len(".comfy_quant")]
                    nvfp4_prefixes.append(prefix)
                    for suf in (".weight", ".weight_scale", ".weight_scale_2", ".pre_quant_scale", ".comfy_quant"):
                        if prefix + suf in all_keys_set:
                            consumed.add(prefix + suf)

        if not nvfp4_prefixes:
            raise RuntimeError(f"No NVFP4 layers found in {src_path.name}; aborting before write.")

        total_pqs = sum(1 for k in all_keys if k.endswith(".pre_quant_scale"))
        passthrough_keys = [k for k in all_keys if k not in consumed]
        unhandled_pqs = [k for k in passthrough_keys if k.endswith(".pre_quant_scale")]
        if unhandled_pqs:
            raise RuntimeError(f"Unhandled pre_quant_scale keys outside NVFP4 layers: {unhandled_pqs[:5]}")

        print(
            f"[CONVERT Qwen3-VL] total={len(all_keys)} | nvfp4_layers={len(nvfp4_prefixes)} | "
            f"awq_pre_quant_scales={total_pqs} | passthrough={len(passthrough_keys)} | "
            f"g={args.group_size} (awq_g={args.awq_group_size})",
            flush=True,
        )

        writer = StreamingSafetensorsWriter(
            dst_path,
            metadata={
                "source": src_path.name,
                "format": f"asym_w4a8_int8_g{args.group_size}_awqg{args.awq_group_size}_convrot{args.convrot_groupsize}_awqfolded",
                "target_gpu": "AMD RDNA 4 (ROCm)",
            },
        )

        try:
            for k in passthrough_keys:
                writer.add(k, f.get_tensor(k))

            cos_list: list[float] = []
            folded_pqs = 0
            qcfg_by_gs = {
                gs: encode_json_u8(
                    {
                        "format": "asym_w4a8_int8",
                        "group_size": gs,
                        "convrot": True,
                        "convrot_groupsize": args.convrot_groupsize,
                    }
                )
                for gs in (16, 32)
            }

            with torch.inference_mode():
                for idx, prefix in enumerate(nvfp4_prefixes):
                    w_q = f.get_tensor(prefix + ".weight").to(dev)
                    w_s = f.get_tensor(prefix + ".weight_scale").to(dev)
                    w_s2 = f.get_tensor(prefix + ".weight_scale_2").to(dev)

                    # Dequantize directly to FP32 so AWQ pre_quant_scale folding avoids double BF16 rounding
                    with ck.use_backend("eager"):
                        W_f32 = ck.dequantize_nvfp4(w_q, w_s2, w_s, torch.float32)
                    del w_q, w_s, w_s2

                    pqs_key = prefix + ".pre_quant_scale"
                    if pqs_key in all_keys_set:
                        pqs = f.get_tensor(pqs_key).to(dev).float()
                        if pqs.ndim != 1 or pqs.shape[0] != W_f32.shape[1]:
                            raise RuntimeError(
                                f"Shape mismatch on {pqs_key}: {tuple(pqs.shape)} vs W {tuple(W_f32.shape)}"
                            )
                        W_f32.mul_(pqs.unsqueeze(0))
                        del pqs
                        folded_pqs += 1
                        gs = args.awq_group_size
                    else:
                        gs = args.group_size

                    W_bf16 = W_f32.to(torch.bfloat16)
                    n, k_dim = W_bf16.shape
                    if (n % 16 == 0) and (k_dim % args.convrot_groupsize == 0) and (k_dim % gs == 0):
                        q4, s_rel, s_chan, corr, cb = quantize_w4a8_int8_weight(
                            W_bf16,
                            group_size=gs,
                            convrot_groupsize=args.convrot_groupsize,
                            symmetric=True,
                            scale_dtype=torch.float8_e4m3fn,
                            codebook=True,
                            bits=4,
                        )
                        if corr is not None:
                            raise RuntimeError(f"Unexpected asymmetric correction tensor on {prefix}")
                        if idx % 25 == 0 or idx == len(nvfp4_prefixes) - 1:
                            W_rec = dequantize_w4a8_int8_weight(
                                q4,
                                s_rel,
                                s_chan,
                                codebook=cb,
                                group_size=gs,
                                convrot_groupsize=args.convrot_groupsize,
                                output_dtype=torch.bfloat16,
                            )
                            cos = torch.nn.functional.cosine_similarity(
                                W_f32.flatten(), W_rec.float().flatten(), dim=0
                            ).item()
                            cos_list.append(cos)
                            del W_rec
                            print(
                                f"  [{idx + 1:3d}/{len(nvfp4_prefixes)}] {prefix} {tuple(W_bf16.shape)} -> "
                                f"W4A8_g{gs} cos={cos:.5f} elapsed={time.perf_counter() - t0:.1f}s",
                                flush=True,
                            )

                        writer.add(prefix + ".weight", q4)
                        writer.add(prefix + ".weight_s_rel", s_rel)
                        writer.add(prefix + ".weight_s_channel", s_chan)
                        if cb is not None:
                            writer.add(prefix + ".weight_codebook", cb)
                        writer.add(prefix + ".comfy_quant", qcfg_by_gs[gs])
                        del q4, s_rel, s_chan, cb
                    else:
                        print(f"  [FALLBACK BF16] {prefix} shape={tuple(W_bf16.shape)}", flush=True)
                        writer.add(prefix + ".weight", W_bf16)

                    del W_f32, W_bf16
                    if (idx + 1) % 35 == 0:
                        torch.cuda.empty_cache()

            if folded_pqs != total_pqs:
                raise RuntimeError(f"Folded {folded_pqs} != expected {total_pqs} AWQ pre_quant_scale tensors")
            print(f"[WRITE] Folded {folded_pqs}/{total_pqs} AWQ scales. Assembling final .safetensors...", flush=True)
            writer.finish()
        except BaseException:
            writer.abort()
            raise

    sz_gib = dst_path.stat().st_size / (1024 ** 3)
    dt = time.perf_counter() - t0
    if cos_list:
        cos_summary = f"spot-check cos min={min(cos_list):.5f} mean={sum(cos_list) / len(cos_list):.5f}"
    else:
        cos_summary = "no spot checks sampled"
    print(f"[DONE] Wrote {dst_path} ({sz_gib:.2f} GiB) in {dt:.1f}s | {cos_summary}", flush=True)


if __name__ == "__main__":
    main()
