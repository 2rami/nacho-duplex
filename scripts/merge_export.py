"""LoRA 를 바탕에 합쳐 HF 폴더로 저장한다(adapter 를 안 주면 바탕 그대로). GGUF 변환은 llama.cpp 스크립트로 이어서 한다.

    python merge_export.py --model BASE --out DIR [--adapter DIR]
"""

from __future__ import annotations

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--adapter")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16)
    except ValueError:  # Inkling 처럼 CausalLM 으로 안 묶인 다중모달 모델
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16)
    if a.adapter:
        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.save_pretrained(a.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(a.model).save_pretrained(a.out)
    import shutil
    from pathlib import Path
    for f in ("chat_template.jinja", "processor_config.json", "tiktoken", "special_tokens_map.json"):  # 변환기가 원본 옆 파일을 찾는다
        src = Path(a.model) / f
        if src.is_file() and not (Path(a.out) / f).exists():
            shutil.copy(src, Path(a.out) / f)
        elif src.is_dir() and not (Path(a.out) / f).exists():
            shutil.copytree(src, Path(a.out) / f)
    print("saved", a.out, type(model).__name__)


if __name__ == "__main__":
    main()
