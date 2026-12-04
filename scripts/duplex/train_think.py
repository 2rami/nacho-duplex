"""생각 쪽을 Qwen3.5-35B-A3B(전문가 N개) + LoRA 로 — 틱 줄(build_ticks.py)에서 「언제 말할지」와 짧은 해요체를 가르친다.

    FISH_SPEECH=…/fish-speech python train_think.py TICKS.pt RUN_DIR [--keep 128] [--steps 6000] [--lr 5e-5]

drama-3 의 글 본체는 통째로 다시 배워 LLM 능력이 없다(Qwen 과 코사인 0.1~0.7). 그래서 약점마다 대본으로 가르치던 LoRA 대신,
뼈대가 같은 Qwen 의 전문가를 통화 글에 많이 불린 N개만 골라 생각 쪽에 쓴다 — 도구·이어 묻기·이름 기억은 Qwen 이 이미 한다.
여기서 가르치는 건 Qwen 이 모르는 것뿐이다: 틱이 흐르는 통화 줄에서 사람 차례를 언제 닫을지(말 열기)와 전화에 맞는 짧은 말투.
LoRA 자리는 전이중 학습과 같다(어텐션 투영 + 공유 전문가). 전문가·라우터·임베딩은 얼린다.
결과: RUN_DIR/lora.safetensors(키마다 A·B) + think.json(남긴 전문가 순서·틱 토큰) — 잴 때마다 step-N/ 에도 남긴다.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer

sys.path.insert(0, os.environ["FISH_SPEECH"])
from fish_speech.models.text2semantic.fish_omni.backbone import DecoderLayer, FishOmniBackbone, load_backbone_weights  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.config import FishOmniTextConfig  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.model import iter_checkpoint_tensors  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import moe_grouped  # noqa: E402
from build_ticks import DRAMA, GIVEN, OPEN, QWEN, TEXT, TICK_TOKEN, WAIT  # noqa: E402
from lora import wrap_backbone  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("data")
p.add_argument("out")
p.add_argument("--keep", type=int, default=128, help="층마다 남길 전문가 수(--order 의 많이 불린 순)")
p.add_argument("--order", default="logs/qwen-usage.pt")
p.add_argument("--rank", type=int, default=32)
p.add_argument("--steps", type=int, default=6000)
p.add_argument("--lr", type=float, default=5e-5)
p.add_argument("--open-w", type=float, default=6.0, help="말 열기 손실 무게 — 통화 하나에 여남은 번뿐이라 틱·글에 묻히지 않게")
p.add_argument("--wait-w", type=float, default=0.2, help="틱(기다리기) 손실 무게 — 통화 하나에 천 개쯤이다")
p.add_argument("--eval-every", type=int, default=500)
p.add_argument("--eval-max", type=int, default=60)
args = p.parse_args()

moe_grouped.patch()
# 층마다 다시 계산한다 — 층 40개의 중간값을 다 쥐면 메모리가 넘친다(train_duplex 와 같은 까닭)
_layer_forward = DecoderLayer.forward
DecoderLayer.forward = lambda self, x, ctx: (
    checkpoint(_layer_forward, self, x, ctx, use_reentrant=False) if torch.is_grad_enabled() else _layer_forward(self, x, ctx))

t0 = time.time()
text = json.load(open(Path(DRAMA) / "config.json"))["text_config"]
text["vocab_size"] = json.load(open(Path(QWEN) / "config.json"))["text_config"]["vocab_size"]
with torch.device("meta"):
    body = FishOmniBackbone(FishOmniTextConfig.from_dict(text), fp8_experts=False, dtype=torch.bfloat16)
body.materialize(["cpu"])
load_backbone_weights(body, iter_checkpoint_tensors(Path(QWEN), skip_prefixes=("model.visual", "mtp.")))
body.requires_grad_(False)
order = torch.load(args.order)["order"][:, : args.keep]
for i, layer in enumerate(body.model.layers):
    keep = order[i].sort().values
    mlp, ex = layer.mlp, layer.mlp.experts
    mlp.gate.weight = torch.nn.Parameter(mlp.gate.weight[keep].clone(), requires_grad=False)
    ex.w13_weight = torch.nn.Parameter(ex.w13_weight[keep].clone(), requires_grad=False)
    ex.w2_weight = torch.nn.Parameter(ex.w2_weight[keep].clone(), requires_grad=False)
    ex.num_experts = args.keep
# 256개를 다 GPU 에 올렸다 자르면 64GB 가 잠깐 필요하다 — 같은 카드에 다른 학습이 돌면 못 올린다. 자른 뒤에 옮긴다
body.to("cuda")
loras: dict = {}
wrap_backbone(body.model.layers, args.rank, loras)
params = [q for m in loras.values() for q in (m.A, m.B)]
print(f"올림 {time.time() - t0:.0f}초 · 전문가 {args.keep}개 · LoRA {len(loras)}곳 {sum(q.numel() for q in params) / 1e6:.1f}M · GPU {torch.cuda.memory_allocated() / 2**30:.1f}GB", flush=True)

rows = torch.load(args.data)
# 시험 통화는 번호가 20의 배수인 것 — 판을 고를 때 쓰는 통화와 같은 규칙
test = lambda r: int("".join(c for c in r["name"] if c.isdigit()) or 1) % 20 == 0  # noqa: E731
train, held = [r for r in rows if not test(r)], [r for r in rows if test(r)][: args.eval_max]
print(f"학습 {len(train)}통화 · 시험 {len(held)}통화", flush=True)
WEIGHT = torch.tensor([0.0, 1.0, args.open_w, args.wait_w], device="cuda")
END = AutoTokenizer.from_pretrained(QWEN).convert_tokens_to_ids("<|im_end|>")
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
(out / "think.json").write_text(json.dumps({"base": QWEN, "keep": args.keep, "order": args.order, "tick": TICK_TOKEN, "rank": args.rank, "args": vars(args)}, ensure_ascii=False, indent=1))
torch.save(order, out / "experts.pt")


def losses(row: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """맞힐 자리(주어진 글이 아닌 토큰)마다의 손실, 그 갈래, 그 자리에서 「닫는 표시」에 준 확률"""
    ids = row["ids"].long().to("cuda")
    what = row["what"].long().to("cuda")[1:]
    hidden = body(input_ids=ids[None])[0, :-1]
    at = (what != GIVEN).nonzero()[:, 0]
    logits = body.compute_logits(hidden[at]).float()
    return F.cross_entropy(logits, ids[1:][at], reduction="none"), what[at], logits.softmax(-1)[:, END]


def save(to: Path) -> None:
    to.mkdir(parents=True, exist_ok=True)
    save_file({f"{k}.{ab}": getattr(m, ab).detach().float().contiguous().cpu() for k, m in loras.items() for ab in ("A", "B")}, str(to / "lora.safetensors"))


@torch.no_grad()
def evaluate() -> dict:
    """글 손실, 말 열기 손실, 그리고 말 열기를 얼마나 맞히나 — 열 자리에서 닫는 표시에 준 확률과, 기다릴 자리(틱)에서 0.5 넘게 준 몫"""
    text, opened, waited, early, n = [], [], [], 0, 0
    for row in held:
        ce, what, p_end = losses(row)
        text.append(ce[what == TEXT])
        opened.append(p_end[what == OPEN])
        waited.append(ce[what == WAIT])
        early += int((p_end[what == WAIT] > 0.5).sum())
        n += int((what == WAIT).sum())
    cat = torch.cat
    return {"text": round(float(cat(text).mean()), 4), "open_p": round(float(cat(opened).mean()), 4),
            "open_hit": round(float((cat(opened) > 0.5).float().mean()), 4), "wait": round(float(cat(waited).mean()), 4), "early": round(early / max(n, 1), 5)}


for q in params:
    q.requires_grad_(True)
opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
print(f"eval before: {evaluate()}", flush=True)
rng, seen, t0 = random.Random(0), 0.0, time.time()
order_ids: list[int] = []
for step in range(1, args.steps + 1):
    if not order_ids:
        order_ids = rng.sample(range(len(train)), len(train))
    row = train[order_ids.pop()]
    ce, what, _ = losses(row)
    w = WEIGHT[what]
    loss = (ce * w).sum() / w.sum()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    seen += loss.item()
    if step % 20 == 0:
        print(f"step {step} loss {seen / 20:.4f} · {(time.time() - t0) / step:.2f}초/걸음 · GPU {torch.cuda.max_memory_allocated() / 2**30:.0f}GB", flush=True)
        seen = 0.0
    if step % args.eval_every == 0 or step == args.steps:
        print(f"eval step {step}: {evaluate()}", flush=True)
        save(out / f"step-{step}")
save(out)
print(f"THINK-DONE {out}", flush=True)
