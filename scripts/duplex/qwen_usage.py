"""Qwen3.5-35B-A3B 가 우리 통화 대본을 읽을 때 층마다 어떤 전문가를 얼마나 부르는지 센다.

    python qwen_usage.py OUT.json [--calls 40] [--device cpu] [--threads 32] [--keep 128 96 64]

drama-3 의 글 본체는 Qwen3.5-35B-A3B 와 뼈대가 같다(40층·전문가 256개 중 8개). 글용 전문가로 Qwen 것을 옮겨 심을 때 256개를
다 넣으면 모델이 두 배가 되니, 통화 글과 도구 부르기에 실제로 불리는 것만 골라 넣으려 한다 — 그 몫이 몇 개에 몰려 있는지가 갈림이다.
대본(data/sec4·sec5)을 Qwen 채팅 꼴로 엮어 통째로 읽히고, 라우터(mlp.gate) 출력에서 top-8 과 그 몫을 다시 계산해 센다.
앞 절반 통화로 세고, --keep N 을 주면 많이 불린 N개만 남긴 흉내(버릴 칸에 -inf)로 뒤 절반의 비서 말 손실이 얼마나 나빠지는지 잰다.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5MoeForConditionalGeneration

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--model", default="/data/cache/huggingface/hub/models--Qwen--Qwen3.5-35B-A3B/snapshots/2508b2437e382c605eb0fc52b83f5545960f6b4a")
p.add_argument("--calls", type=int, default=40)
p.add_argument("--device", default="cpu")
p.add_argument("--threads", type=int, default=32)
p.add_argument("--keep", type=int, nargs="*", default=[])
a = p.parse_args()
torch.set_num_threads(a.threads)


def messages(d: dict) -> list[dict]:
    """대본 한 통을 채팅 꼴로 — 도구 부르기와 결과는 전이중 모델이 쓰는 표시(<ask>·<result>) 그대로 둔다."""
    out = [{"role": "system", "content": d["system"]}]
    for t in d["turns"]:
        out.append({"role": "user", "content": t["user"]})
        if "ask" in t:
            out.append({"role": "assistant", "content": f"{t.get('filler', '')} <ask>{t['ask']}</ask>".strip()})
            out.append({"role": "user", "content": f"<result>{t['result']}</result>"})
        out.append({"role": "assistant", "content": t["assistant"]})
        if "barge" in t:
            out.append({"role": "user", "content": t["barge"]})
            out.append({"role": "assistant", "content": t["barge_reply"]})
    return out


rows = [json.loads(line) for sec in ("sec4", "sec5") for line in open(f"data/{sec}/dialogues.jsonl")]
random.Random(0).shuffle(rows)
rows = rows[: a.calls]
tok = AutoTokenizer.from_pretrained(a.model)


def encode(d: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """토큰과, 그 가운데 비서가 쓴 말인 자리(손실은 여기서만 잰다)"""
    msgs = messages(d)
    ids = tok.apply_chat_template(msgs, tokenize=True, return_dict=False)
    mine = torch.zeros(len(ids), dtype=torch.bool)
    for i, m in enumerate(msgs):
        if m["role"] == "assistant":
            before = len(tok.apply_chat_template(msgs[:i], tokenize=True, add_generation_prompt=True, return_dict=False))
            upto = len(tok.apply_chat_template(msgs[: i + 1], tokenize=True, return_dict=False))
            mine[before:upto] = True
    return torch.tensor(ids), mine


data = [encode(d) for d in rows]
print(f"통화 {len(data)} · 토큰 {sum(len(x) for x, _ in data)} · 비서 말 토큰 {sum(int(m.sum()) for _, m in data)}", flush=True)

t0 = time.time()
model = Qwen3_5MoeForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32 if a.device == "cpu" else torch.bfloat16, low_cpu_mem_usage=True)
model = model.to(a.device).eval()
layers = model.model.language_model.layers
n_exp = layers[0].mlp.gate.num_experts
print(f"올림 {time.time() - t0:.0f}초 · 층 {len(layers)} · 전문가 {n_exp}", flush=True)

counts = torch.zeros(len(layers), n_exp, dtype=torch.float64)
mass = torch.zeros(len(layers), n_exp, dtype=torch.float64)
drop: list[torch.Tensor | None] = [None] * len(layers)
counting = True


def routed(gate, i: int):
    """라우터(Qwen3_5MoeTopKRouter.forward)와 같은 계산 — 고르기 전에 버릴 전문가를 막고, 고른 것을 센다."""
    def forward(hidden):
        hidden = hidden.reshape(-1, gate.hidden_dim)
        logits = torch.nn.functional.linear(hidden, gate.weight)
        if drop[i] is not None:
            logits = logits.masked_fill(drop[i].to(logits.device), float("-inf"))
        w, idx = torch.softmax(logits, dtype=torch.float, dim=-1).topk(gate.top_k, dim=-1)
        w = w / w.sum(-1, keepdim=True)
        if counting:
            flat = idx.reshape(-1).cpu()
            counts[i].index_add_(0, flat, torch.ones(len(flat), dtype=torch.float64))
            mass[i].index_add_(0, flat, w.reshape(-1).double().cpu())
        return logits, w.to(logits.dtype), idx
    return forward


for i, layer in enumerate(layers):
    layer.mlp.gate.forward = routed(layer.mlp.gate, i)


@torch.inference_mode()
def read(part: list) -> float:
    """비서 말 토큰의 평균 손실"""
    loss = n = 0.0
    for k, (ids, mine) in enumerate(part):
        t = time.time()
        logits = model(input_ids=ids[None].to(a.device)).logits[0, :-1].float().cpu()
        ce = torch.nn.functional.cross_entropy(logits, ids[1:], reduction="none")
        loss += float(ce[mine[1:]].sum())
        n += int(mine[1:].sum())
        if k < 3 or k % 10 == 0:
            print(f"  {k + 1}/{len(part)} · {len(ids)}토큰 {time.time() - t:.1f}초", flush=True)
    return loss / max(n, 1)


half = len(data) // 2
base_count = read(data[:half])
counting = False
total = mass.sum(1, keepdim=True)
order = mass.argsort(1, descending=True)
cover = {n: float((mass.gather(1, order[:, :n]).sum(1) / total[:, 0]).mean()) for n in (32, 64, 96, 128, 160, 192)}
unused = float((counts == 0).sum(1).double().mean())
need = {q: float(((mass.gather(1, order).cumsum(1) / total) < q).sum(1).double().mean() + 1) for q in (0.9, 0.95, 0.99)}
print("불린 몫 — 많이 불린 N개가 차지하는 몫(층 평균): " + " · ".join(f"{n}개 {v:.3f}" for n, v in cover.items()), flush=True)
print("몫을 채우는 데 드는 전문가 수(층 평균): " + " · ".join(f"{int(q * 100)}% {v:.0f}개" for q, v in need.items()) + f" · 한 번도 안 불린 것 {unused:.0f}개", flush=True)
result = {"calls": len(data), "cover": cover, "need": need, "unused": unused, "loss": {}}
if a.keep:
    result["loss"][n_exp] = read(data[half:])
    print(f"손실(뒤 절반, 전문가 {n_exp}개 전부): {result['loss'][n_exp]:.4f}", flush=True)
    for n in a.keep:
        for i in range(len(layers)):
            m = torch.ones(n_exp, dtype=torch.bool)
            m[order[i, :n]] = False
            drop[i] = m
        result["loss"][n] = read(data[half:])
        print(f"손실(뒤 절반, {n}개만 남김): {result['loss'][n]:.4f}", flush=True)
Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=1))
torch.save({"order": order, "mass": mass, "counts": counts}, Path(a.out).with_suffix(".pt"))
print("USAGE-DONE", flush=True)
