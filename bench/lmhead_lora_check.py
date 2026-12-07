#!/usr/bin/env python3
"""Offline FP32 check of the lm_head LoRA merge (PICKLE_LMHEAD_LORA, sup-lmhead-lora). CPU only.

  python3 bench/lmhead_lora_check.py DUMP MODEL_DIR LORA_DIR

DUMP is what PICKLE_LMHEAD_HDUMP=<path> wrote: per row the lm_head input hidden (BF16 [2048]) and
the engine's full-head FP32 logits ([248320]). For every row it computes on the CPU, in FP32:
  ref   = W'·h with W' = W + (alpha/r)·B·A in FP32 (W = the checkpoint's BF16 lm_head)
  qref  = deq(Q8(bf16(W')))·h, the engine's FP8 row quantization of the merged weights reproduced
  base  = deq(Q8(W))·h and W·h, the same for the head without the LoRA (the FP8 noise it already has)
and prints how close the engine is to each (max |diff|, argmax and top-5 agreement)."""
import json, struct, sys
from pathlib import Path
import numpy as np

V, H = 248320, 2048


def st_tensor(path, name):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        t = h[name]
        a, b = t["data_offsets"]
        f.seek(8 + n + a)
        raw = f.read(b - a)
    assert t["dtype"] == "BF16", t["dtype"]
    return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(t["shape"])


def bf16_round(x):
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return (u.astype(np.uint32) << 16).view(np.float32)


def e4m3_round(x):
    """Round-to-nearest-even to FP8 E4M3FN (saturating at 448), as __nv_fp8_e4m3(float)."""
    ax = np.abs(x)
    e = np.floor(np.log2(np.maximum(ax, 1e-38)))
    e = np.clip(e, -6, 8)
    step = np.exp2(e - 3)
    q = np.rint(ax / step) * step
    q = np.minimum(q, 448.0)
    return np.sign(x) * q


def fp8_rows(w):
    amax = np.abs(w).max(axis=1)
    scale = bf16_round(np.where(amax > 0, amax / 448.0, 1.0).astype(np.float32))
    scale = np.where(scale == 0, 1e-30, scale).astype(np.float32)
    codes = e4m3_round(w * (1.0 / scale)[:, None])
    out_scale = np.where(amax > 0, scale, 0.0).astype(np.float32)
    return codes.astype(np.float32) * out_scale[:, None]


def main():
    dump, model_dir, lora_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    raw = np.fromfile(dump, np.uint8)
    rb = H * 2 + V * 4
    rows = raw.size // rb
    assert rows * rb == raw.size, "dump size is not a whole number of rows"
    raw = raw.reshape(rows, rb)
    hid = (raw[:, : H * 2].copy().view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    eng = raw[:, H * 2:].copy().view(np.float32)
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    W = st_tensor(model_dir / idx["lm_head.weight"], "lm_head.weight")
    p = lora_dir / "peft" if (lora_dir / "peft").is_dir() else lora_dir
    cfg = json.loads((p / "adapter_config.json").read_text())
    s = cfg["lora_alpha"] / cfg["r"]
    A = st_tensor(p / "adapter_model.safetensors", "base_model.model.lm_head.lora_A.weight")
    B = st_tensor(p / "adapter_model.safetensors", "base_model.model.lm_head.lora_B.weight")
    print(f"rows {rows}; lora r={cfg['r']} alpha={cfg['lora_alpha']} scale={s}")
    ref = np.zeros((rows, V), np.float32); qref = np.zeros_like(ref)
    base = np.zeros_like(ref); qbase = np.zeros_like(ref)
    CH = 16384
    for r0 in range(0, V, CH):
        w = W[r0:r0 + CH]
        d = (B[r0:r0 + CH] @ A).astype(np.float32) * np.float32(s)
        wm = w + d
        ref[:, r0:r0 + CH] = hid @ wm.T
        qref[:, r0:r0 + CH] = hid @ fp8_rows(bf16_round(wm)).T
        base[:, r0:r0 + CH] = hid @ w.T
        qbase[:, r0:r0 + CH] = hid @ fp8_rows(w).T

    def cmp(name, a, b):
        diff = np.abs(a - b)
        am = (a.argmax(1) == b.argmax(1)).mean()
        t5a = np.argsort(-a, 1)[:, :5]; t5b = np.argsort(-b, 1)[:, :5]
        t5 = np.mean([len(set(x) & set(y)) / 5 for x, y in zip(t5a, t5b)])
        # error relative to each row's logit spread
        rel = (diff.max(1) / (b.max(1) - b.min(1))).max()
        print(f"  {name:38s} max|d| {diff.max():.3e}  mean|d| {diff.mean():.3e}  rel-to-range {rel:.2e}  "
              f"argmax {am:.4f}  top5 {t5:.4f}")

    print("engine (switch on) against:")
    cmp("Q8(bf16(W'))·h  [same arithmetic]", eng, qref)
    cmp("W'·h FP32  [exact merged head]", eng, ref)
    print("for scale, the head without the LoRA on the same h (CPU):")
    cmp("Q8(W)·h vs W·h  [FP8 noise, off]", qbase, base)
    cmp("Q8(W')·h vs W'·h [FP8 noise, on]", qref, ref)
    act = hid @ (A.T * np.float32(s))   # detector activations a_k·h per row [rows, r]
    top = np.abs(act).max(1)
    print(f"detector activations |A h| per row: median of row max {np.median(top):.3f}, p90 {np.quantile(top, .9):.3f}, "
          f"max {top.max():.3f}; most active detector per row (counts): "
          f"{dict(zip(*np.unique(np.abs(act).argmax(1), return_counts=True)))}")
    eff = ref - base
    print(f"size of the LoRA term (B·A)h: max |.| {np.abs(eff).max():.3f}, rows where it moves the argmax "
          f"(FP32): {(ref.argmax(1) != base.argmax(1)).sum()}/{rows}")


if __name__ == "__main__":
    main()
