"""Inkling LoRA 를 원본 체크포인트 형식(model.llm.…·wq_du 같은 이름)의 bf16 무게에 직접 더한다.
transformers 의 save_pretrained 는 자기 이름(q_proj.linear …)으로 저장해 llama.cpp 변환기가 못 읽으므로,
transformers 의 이름 바꾸기 규칙을 원본 이름에 적용해 「transformers 이름 → 원본 이름」 표를 만든다.

    python lora_to_orig.py BASE_DIR ADAPTER_DIR OUT_DIR [--dry-run]

이름만 바꾸는 규칙(WeightRenaming)으로 닿는 층만 다룬다 — 모양을 바꾸는 규칙(WeightConverter)을 거치는 층이 LoRA 대상이면 멈춘다.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForImageTextToText
from transformers.conversion_mapping import get_model_conversion_mapping
from transformers.core_model_loading import WeightRenaming, rename_source_key


def name_table(base: Path, keys) -> dict[str, str]:
    """transformers 가 실제로 불러올 때 쓰는 규칙(하위 모델 범위 포함)으로 원본 이름을 바꿔 본다."""
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(AutoConfig.from_pretrained(base))
    rules = get_model_conversion_mapping(model)
    renamings = [r for r in rules if isinstance(r, WeightRenaming)]
    converters = [r for r in rules if not isinstance(r, WeightRenaming)]
    meta = model.state_dict()
    table = {}
    for k in keys:
        h, conv = rename_source_key(k, renamings, converters, model.base_model_prefix, meta)
        if conv is None:  # 모양을 바꾸는 규칙(전문가 등)을 거치는 텐서는 빼 둔다
            table[h] = k
    return table


def main() -> None:
    base, adapter, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    dry = "--dry-run" in sys.argv
    wmap = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    to_orig = name_table(base, wmap)
    acfg = json.loads((adapter / "adapter_config.json").read_text())
    scale = acfg["lora_alpha"] / acfg["r"]
    lora = {}
    with safe_open(adapter / "adapter_model.safetensors", framework="pt") as f:
        for k in f.keys():
            m = re.match(r"base_model\.model\.(.+)\.lora_([AB])\.weight$", k)
            if m:
                lora.setdefault(m.group(1), {})[m.group(2)] = f.get_tensor(k)
    missing = [n for n in lora if n + ".weight" not in to_orig]
    print(f"LoRA 층 {len(lora)} · 원본 이름 찾음 {len(lora) - len(missing)} · 못 찾음 {len(missing)}", flush=True)
    for n in missing[:10]:
        print("  못 찾음:", n)
    if missing:
        sys.exit(1)
    if dry:
        for n in list(lora)[:5]:
            print(" ", n, "→", to_orig[n + ".weight"])
        return
    deltas = {to_orig[n + ".weight"]: (ab["B"].float() @ ab["A"].float()) * scale for n, ab in lora.items()}
    out.mkdir(parents=True, exist_ok=True)
    for shard in sorted(set(wmap.values())):
        tensors = {}
        with safe_open(base / shard, framework="pt") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                if k in deltas:
                    t = (t.float() + deltas[k]).to(t.dtype)
                tensors[k] = t
        save_file(tensors, out / shard, metadata={"format": "pt"})
        print(shard, flush=True)
    for p in base.iterdir():
        if not p.name.endswith(".safetensors"):
            (shutil.copytree if p.is_dir() else shutil.copy)(p, out / p.name)
    print("done", out, "더한 층", len(deltas))


if __name__ == "__main__":
    main()
