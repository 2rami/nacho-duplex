"""Qwen3.5-35B-A3B 를 통화 비서 자리에 앉혀 본다 — 전문가를 통화 글에 많이 불린 N개만 남겨도(qwen_usage.py 의 순서)
도구 부르기·이어 묻기·이름 기억·연기 지시(대괄호)·처음 보는 도구가 남는지.

    python qwen_probe.py logs/qwen-usage.pt [--keep 256 128 96]

전이중 모델의 지금 약점(이어 묻기에 다시 안 찾음, 통화 중 들은 이름·호칭을 못 지킴, 끊기·번호 누르기 없음, 태그를 안 씀)을
그대로 물어, 글용 전문가로 Qwen 것을 옮겨 심을 값이 있는지 본다. 도구 결과는 정해 둔 글을 돌려준다(바깥을 안 부른다).
"""
import argparse
import json
import re
import time

import torch
from transformers import AutoTokenizer, Qwen3_5MoeForConditionalGeneration

from qwen_prompt import CALLS, RESULT, SYSTEM, TOOLS

p = argparse.ArgumentParser()
p.add_argument("order")
p.add_argument("--model", default="/data/cache/huggingface/hub/models--Qwen--Qwen3.5-35B-A3B/snapshots/2508b2437e382c605eb0fc52b83f5545960f6b4a")
p.add_argument("--keep", type=int, nargs="*", default=[256, 128, 96])
a = p.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
model = Qwen3_5MoeForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda").eval()
layers = model.model.language_model.layers
order = torch.load(a.order)["order"]
drop: list[torch.Tensor | None] = [None] * len(layers)


def routed(gate, i: int):
    def forward(hidden):
        hidden = hidden.reshape(-1, gate.hidden_dim)
        logits = torch.nn.functional.linear(hidden, gate.weight)
        if drop[i] is not None:
            logits = logits.masked_fill(drop[i], float("-inf"))
        w, idx = torch.softmax(logits, dtype=torch.float, dim=-1).topk(gate.top_k, dim=-1)
        return logits, (w / w.sum(-1, keepdim=True)).to(logits.dtype), idx
    return forward


for i, layer in enumerate(layers):
    layer.mlp.gate.forward = routed(layer.mlp.gate, i)


@torch.inference_mode()
def say(msgs: list[dict]) -> str:
    ids = tok.apply_chat_template(msgs, tools=TOOLS, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True).to("cuda")
    out = model.generate(**ids, max_new_tokens=160, do_sample=False)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=False).replace("<|im_end|>", "").strip()


for keep in a.keep:
    for i in range(len(layers)):
        m = torch.ones(order.shape[1], dtype=torch.bool, device="cuda")
        m[order[i, :keep].to("cuda")] = False
        drop[i] = m if keep < order.shape[1] else None
    print(f"\n===== 전문가 {keep}개 =====", flush=True)
    for title, asks in CALLS.items():
        print(f"--- {title}", flush=True)
        msgs = [{"role": "system", "content": SYSTEM}]
        for ask in asks:
            msgs.append({"role": "user", "content": ask})
            print(f"  사람: {ask}", flush=True)
            for _ in range(3):
                t = time.time()
                text = say(msgs)
                print(f"  나쵸({time.time() - t:.1f}초): {' '.join(text.split())}", flush=True)
                msgs.append({"role": "assistant", "content": text})
                called = re.search(r"<tool_call>(.*?)(</tool_call>|$)", text, flags=re.S)
                if not called:
                    break
                name = next((n for n in RESULT if n in called.group(1)), None)
                result = RESULT[name](called.group(1)) if name else "그런 도구는 없음"
                print(f"  결과: {result}", flush=True)
                msgs.append({"role": "tool", "content": json.dumps({"result": result}, ensure_ascii=False)})
print("PROBE-DONE", flush=True)
