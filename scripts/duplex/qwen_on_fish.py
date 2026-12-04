"""Qwen3.5-35B-A3B 원본 가중치를 우리 엔진의 뼈대(fish_omni 본체)에 그대로 얹어 본다.

    FISH_SPEECH=…/fish-speech python qwen_on_fish.py [--keep 128 --order logs/qwen-usage.pt]

drama-3 의 글 본체는 Qwen3.5-35B-A3B 와 뼈대가 같고(40층·전문가 256개 중 8개·선형 30층 + full 10층), fish_omni 의 올리는 코드는
허깅페이스 꼴 전문가 표(256개를 한 표에 쌓은 것)도 받는다. 여기서 되면 생각 쪽을 Qwen 전문가로 바꿀 때 지금 엔진의 캐시·빠른 계산
길을 그대로 쓸 수 있다. 확인은 qwen_probe.py(허깅페이스 구현)와 같은 물음에 같은 글이 나오는지로 한다.
--keep N 이면 통화 글에 많이 불린 전문가 N개만 남긴다 — 흉내가 아니라 표를 실제로 잘라 메모리가 주는지도 본다.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.environ["FISH_SPEECH"])
from fish_speech.models.text2semantic.fish_omni.backbone import FishOmniBackbone, load_backbone_weights  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.config import FishOmniTextConfig  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.model import iter_checkpoint_tensors  # noqa: E402

from qwen_prompt import CALLS, RESULT, SYSTEM, TOOLS  # noqa: E402

HUB = "/data/cache/huggingface/hub/"
p = argparse.ArgumentParser()
p.add_argument("--qwen", default=HUB + "models--Qwen--Qwen3.5-35B-A3B/snapshots/2508b2437e382c605eb0fc52b83f5545960f6b4a")
p.add_argument("--drama", default=HUB + "models--fishaudio--drama-3/snapshots/b2b5ee998034b2975720906c815e7fb0e9f007bd")
p.add_argument("--keep", type=int, default=0)
p.add_argument("--order", default="logs/qwen-usage.pt")
p.add_argument("--calls", nargs="*", default=["이어 묻기와 끊기", "이름 기억과 전하기"])
a = p.parse_args()

# 뼈대 설정은 drama-3 것을 쓰고 토큰 수만 Qwen 것으로 — 나머지 칸은 두 설정 파일이 같다
text = json.load(open(Path(a.drama) / "config.json"))["text_config"]
text["vocab_size"] = json.load(open(Path(a.qwen) / "config.json"))["text_config"]["vocab_size"]
t0 = time.time()
with torch.device("meta"):
    body = FishOmniBackbone(FishOmniTextConfig.from_dict(text), fp8_experts=False, dtype=torch.bfloat16)
body.materialize(["cuda"])
# 그림 입력(model.visual)과 여러 토큰 미리 맞히기 머리(mtp)는 글 본체가 아니다
load_backbone_weights(body, iter_checkpoint_tensors(Path(a.qwen), skip_prefixes=("model.visual", "mtp.")))
body.eval()
print(f"얹음 {time.time() - t0:.0f}초 · GPU {torch.cuda.memory_allocated() / 2**30:.1f}GB", flush=True)

if a.keep:
    order = torch.load(a.order)["order"]
    for i, layer in enumerate(body.model.layers):
        keep = order[i, : a.keep].sort().values.to("cuda")
        mlp, ex = layer.mlp, layer.mlp.experts
        mlp.gate.weight = torch.nn.Parameter(mlp.gate.weight[keep].clone(), requires_grad=False)
        ex.w13_weight = torch.nn.Parameter(ex.w13_weight[keep].clone(), requires_grad=False)
        ex.w2_weight = torch.nn.Parameter(ex.w2_weight[keep].clone(), requires_grad=False)
        ex.num_experts = a.keep
    torch.cuda.empty_cache()
    print(f"전문가 {a.keep}개만 남김 · GPU {torch.cuda.memory_allocated() / 2**30:.1f}GB", flush=True)

tok = AutoTokenizer.from_pretrained(a.qwen)
END = tok.convert_tokens_to_ids("<|im_end|>")
body.setup_caches(1, 4096)


@torch.inference_mode()
def say(msgs: list[dict]) -> tuple[str, float]:
    """캐시를 쓰는 길로 탐욕 풀이 — 엔진이 도는 길과 같다. 돌려주는 속도는 프롬프트를 넣은 뒤 토큰/초"""
    ids = tok.apply_chat_template(msgs, tools=TOOLS, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True)["input_ids"].to("cuda")
    n = ids.shape[1]
    hidden = body(input_ids=ids, input_pos=torch.arange(n, device="cuda"))
    out, t = [], time.time()
    for k in range(160):
        nxt = int(body.compute_logits(hidden[:, -1]).argmax(-1))
        if nxt == END:
            break
        out.append(nxt)
        hidden = body(input_ids=torch.tensor([[nxt]], device="cuda"), input_pos=torch.tensor([n + k], device="cuda"))
    return tok.decode(out, skip_special_tokens=False).strip(), len(out) / max(time.time() - t, 1e-6)


for title in a.calls:
    print(f"--- {title}", flush=True)
    msgs = [{"role": "system", "content": SYSTEM}]
    for ask in CALLS[title]:
        msgs.append({"role": "user", "content": ask})
        print(f"  사람: {ask}", flush=True)
        for _ in range(3):
            text_out, speed = say(msgs)
            print(f"  나쵸({speed:.0f}토큰/초): {' '.join(text_out.split())}", flush=True)
            msgs.append({"role": "assistant", "content": text_out})
            called = re.search(r"<tool_call>(.*?)(</tool_call>|$)", text_out, flags=re.S)
            if not called:
                break
            name = next((n for n in RESULT if n in called.group(1)), None)
            result = RESULT[name](called.group(1)) if name else "그런 도구는 없음"
            print(f"  결과: {result}", flush=True)
            msgs.append({"role": "tool", "content": json.dumps({"result": result}, ensure_ascii=False)})
print("FISH-DONE", flush=True)
