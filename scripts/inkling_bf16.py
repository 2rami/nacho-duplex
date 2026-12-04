"""Inkling 2 Mini 원본(전문가만 NVFP4·MXFP8)을 bf16 HF 체크포인트로 푼다 — transformers 가 이미 양자화된 NVFP4 를 못 읽어서.

    python inkling_bf16.py SRC_DIR DST_DIR

공식은 llama.cpp conversion/inkling2.py 와 같다. 다만 GGUF 처럼 gate/up 행을 갈라 놓지 않고 원래 배치 그대로 둔다
(transformers 모델 코드가 원본 체크포인트의 배치를 그대로 읽으므로).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)


def e4m3_table() -> torch.Tensor:
    codes = torch.arange(256, dtype=torch.int32)
    exp = (codes & 0x7F) >> 3
    man = (codes & 7).float()
    v = torch.where(exp == 0, torch.ldexp(man, torch.tensor(-9)), torch.ldexp(1 + man / 8, exp - 7))
    v = torch.where(codes & 0x80 > 0, -v, v)
    v[(codes & 0x7F) == 0x7F] = float("nan")
    return v


E4M3 = e4m3_table()


def dequant(w: torch.Tensor, scale: torch.Tensor, amax: torch.Tensor | None, denom: torch.Tensor | None) -> torch.Tensor:
    if w.dtype == torch.uint8:  # NVFP4: 바이트 하나에 값 둘(아래 니블이 짝수 열), 16열마다 E4M3 비율, 전문가마다 amax/분모
        e, r, c2 = w.shape
        vals = torch.empty((e, r, c2 * 2), dtype=torch.float32)
        vals[..., 0::2] = E2M1[(w & 15).long()]
        vals[..., 1::2] = E2M1[(w >> 4).long()]
        bs = E4M3[scale.view(torch.uint8).long()]
        vals = (vals.view(e, r, -1, 16) * bs[..., None]).view(e, r, -1)
        vals *= (amax.float() / denom.float()).view(e, 1, 1)
    else:  # MXFP8: E4M3 값, 32열마다 UE8M0 지수
        e, r, c = w.shape
        vals = w.to(torch.float32)
        bs = torch.ldexp(torch.ones(scale.shape), scale.view(torch.uint8).to(torch.int32) - 127)
        vals = (vals.view(e, r, -1, 32) * bs[..., None]).view(e, r, c)
    if not torch.isfinite(vals).all():
        raise ValueError("non-finite dequantized weight")
    return vals.to(torch.bfloat16)


SUFFIXES = ("_scale", "_amax", "_outer_scale_denominator")


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    wmap = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    files = {shard: safe_open(src / shard, framework="pt") for shard in set(wmap.values())}
    get = lambda k: files[wmap[k]].get_tensor(k)
    experts = [k for k in wmap if k.endswith((".w13_weight", ".w2_weight"))]
    companions = {k + s for k in experts for s in SUFFIXES if k + s in wmap}
    new_map = {}
    out, size, n = {}, 0, 0

    def flush() -> None:  # 원본은 19GB 한 파일이라 통째로 풀면 53GB 를 메모리에 든다 — 4GB 마다 끊어 쓴다
        nonlocal out, size, n
        if not out:
            return
        n += 1
        name = f"model-{n:05d}.safetensors"
        save_file(out, dst / name, metadata={"format": "pt"})
        new_map.update({k: name for k in out})
        print(name, len(out), "tensors", round(size / 1e9, 1), "GB", flush=True)
        out, size = {}, 0

    for k in sorted(k for k in wmap if k not in companions):
        t = get(k)
        if k in experts and t.element_size() == 1:
            t = dequant(t, get(k + "_scale"), get(k + "_amax") if k + "_amax" in wmap else None,
                        get(k + "_outer_scale_denominator") if k + "_outer_scale_denominator" in wmap else None)
        out[k] = t.contiguous()
        size += t.numel() * t.element_size()
        if size > 4e9:
            flush()
    flush()
    (dst / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": new_map}, indent=1))
    cfg = json.loads((src / "config.json").read_text())
    cfg.pop("quantization_config", None)
    (dst / "config.json").write_text(json.dumps(cfg, indent=1))
    for p in src.iterdir():
        if p.name not in ("config.json", "model.safetensors.index.json", "hf_quant_config.json") and not p.name.endswith(".safetensors"):
            if p.is_dir():
                shutil.copytree(p, dst / p.name, dirs_exist_ok=True)
            else:
                shutil.copy(p, dst / p.name)
    print("done", dst)


if __name__ == "__main__":
    main()
