"""말하기 쪽(drama-3 나쵸)을 전문가 K개로 줄인 뒤 되살린다 — 줄이기 전 모델이 내던 소리 분포를 본보기로(자기 증류).

    FISH_SPEECH=… python train_talk_prune.py CKPT NACHO TEACH_DIR OUT --order private/prune-2/usage.pt [--keep 128] [--steps 3000]

2단계(한 엔진에 생각 전문가 128 + 억양 전문가 128)의 억양 쪽. 글 칸·소리 칸의 쓰임을 함께 보고 128개를 남기면 학습 없이도
읽기는 한다(24문장 글자 오류율 0.059 → 0.071, 끝없이 이어짐 0). 다만 같은 줄에서 다음 소리 토큰 손실이 +16.6%, 가장 높은
토큰이 256개 때와 같은 몫이 60%다 — 그 틈을 메운다.
- 본보기: 줄이기 전 모델이 읽은 줄(talk_prune.py --teach — 글 줄 + 나온 소리 줄). 학습 중에 같은 줄을 줄이기 전 모델(가림·LoRA 끔)에
  한 번 더 넣어 소리 칸마다의 다음 토큰 분포(끝 표시 + 소리 어휘)와 끝 숨은 상태를 얻는다.
- 학생: 안 남긴 전문가를 가리고(라우터 점수에 큰 음수 = 전문가 표를 잘라 낸 것과 같은 계산) LoRA 를 켠다. 분포는 KL, 숨은 상태는
  MSE 로 맞춘다 — 소리 디코더가 그 숨은 상태를 읽어 나머지 코드북을 뽑으니, 분포만 맞추면 디코더 입력이 틀어진다.
- 고치는 자리: 라우터(남은 전문가로 다시 나누게)·어텐션 투영·공유 전문가의 LoRA. 전문가·임베딩·소리 디코더는 얼린다.
결과: OUT/lora.safetensors(키마다 A·B) + prune.json(남긴 수·순서 파일) — 잴 때마다 step-N/ 에도.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("FISH_DRAMA3_FP8_EXPERTS", "0")
sys.path.insert(0, os.environ["FISH_SPEECH"])
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.backbone import DecoderLayer, backbone_name  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.tower import TOWER_CHECKPOINT_PREFIXES  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import moe_grouped  # noqa: E402
from lora import LoRA, wrap_backbone  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("ckpt"), p.add_argument("nacho"), p.add_argument("teach"), p.add_argument("out")
p.add_argument("--order", required=True, help="talk_prune.py 가 남긴 usage.pt(층마다 전문가 순서)")
p.add_argument("--keep", type=int, default=128)
p.add_argument("--rank", type=int, default=32)
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--hidden-w", type=float, default=1.0, help="숨은 상태 MSE 의 무게(분산으로 나눈 값에 곱한다)")
p.add_argument("--eval-every", type=int, default=250)
p.add_argument("--eval-max", type=int, default=60)
args = p.parse_args()

moe_grouped.patch()
# 층마다 다시 계산한다 — 층 40개의 중간값을 다 쥐면 메모리가 넘친다(train_duplex 와 같은 까닭)
_layer_forward = DecoderLayer.forward
DecoderLayer.forward = lambda self, x, ctx: (
    checkpoint(_layer_forward, self, x, ctx, use_reentrant=False) if torch.is_grad_enabled() else _layer_forward(self, x, ctx))

t0 = time.time()
model = FishOmniModel.from_pretrained(args.ckpt, devices=["cuda"], tower_device="cuda", dtype=torch.bfloat16)
model.requires_grad_(False)
backbone, tower, cfg = model.backbone, model.audio_decoder, model.config
bb_params, tw_params = dict(backbone.named_parameters()), dict(tower.named_parameters())


def param(key):
    if key.startswith("audio_decoder"):
        old, new = next((o, n) for o, n in TOWER_CHECKPOINT_PREFIXES.items() if key.startswith(o))
        return tw_params[new + key[len(old):]]
    return bb_params[backbone_name(key)]


with torch.no_grad():
    for key, value in load_file(args.nacho).items():
        param(key).copy_(value.to(param(key).device, param(key).dtype))
del bb_params, tw_params


class Student(LoRA):
    """본보기(줄이기 전 모델)를 같은 무게로 돌리려고 켜고 끈다 — 꺼지면 LoRA 도 가림도 없다"""

    on = False

    def forward(self, x):
        return super().forward(x) if Student.on else self.base(x)


class Gate(nn.Module):
    """라우터 — 학생일 때 안 남긴 전문가의 점수에 큰 음수를 더한다"""

    def __init__(self, gate: Student, drop: torch.Tensor):
        super().__init__()
        self.gate = gate
        self.mask = torch.zeros(gate.out_features, device="cuda", dtype=torch.bfloat16)
        self.mask[drop] = -1e4

    def forward(self, x):
        y = self.gate(x)
        return y + self.mask if Student.on else y


order = torch.load(args.order)["order"]
loras: dict = {}
wrap_backbone(backbone.model.layers, args.rank, loras, Student)
for i, layer in enumerate(backbone.model.layers):
    key = f"model.language_model.layers.{i}.mlp.gate.weight"
    loras[key] = Student(layer.mlp.gate, args.rank)
    layer.mlp.gate = Gate(loras[key], order[i, args.keep:].cuda())
params = [q for m in loras.values() for q in (m.A, m.B)]
S, EOS = cfg.semantic_start_token_id, cfg.eos_token_id
# 끝 표시 + 소리 어휘만 본다 — 말 패스는 그 밖의 토큰을 안 낸다
HEAD = backbone.lm_head.weight[torch.tensor([EOS] + list(range(S, S + cfg.audio_decoder.vocab_size)), device="cuda")]
print(f"올림 {time.time() - t0:.0f}초 · 전문가 {args.keep}개 · LoRA {len(loras)}곳 {sum(q.numel() for q in params) / 1e6:.1f}M · GPU {torch.cuda.memory_allocated() / 2**30:.1f}GB", flush=True)

rows = [r for f in sorted(Path(args.teach).glob("teach-*.pt")) for r in torch.load(f)]
random.Random(0).shuffle(rows)
held, train = rows[: args.eval_max], rows[args.eval_max:]
print(f"학습 {len(train)}줄 · 시험 {len(held)}줄", flush=True)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
(out / "prune.json").write_text(json.dumps({"keep": args.keep, "order": args.order, "rank": args.rank, "args": vars(args)}, ensure_ascii=False, indent=1))


def states(row: dict) -> torch.Tensor:
    """줄 하나를 넣은 끝 숨은 상태 가운데 소리 칸을 내는 자리들 — 글 줄의 마지막 칸부터 줄 끝까지 [칸, H]"""
    line = torch.cat((row["prompt"], row["rows"])).cuda()
    emb = tower.embed_backbone(line, backbone.embed(line[:, 0]))
    return backbone(inputs_embeds=emb[None])[0, len(row["prompt"]) - 1:]


def both(row: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """본보기와 학생의 (숨은 상태, 다음 토큰 점수)"""
    with torch.no_grad():
        Student.on = False
        h_t = states(row)
        log_t = F.linear(h_t, HEAD).float()
    Student.on = True
    h_s = states(row)
    return h_t.float(), log_t, h_s.float(), F.linear(h_s, HEAD).float()


def losses(row: dict) -> tuple[torch.Tensor, torch.Tensor, float]:
    h_t, log_t, h_s, log_s = both(row)
    kl = F.kl_div(log_s.log_softmax(-1), log_t.softmax(-1), reduction="batchmean")
    return kl, F.mse_loss(h_s, h_t) / h_t.var(), float((log_s.argmax(-1) == log_t.argmax(-1)).float().mean())


def save(to: Path) -> None:
    to.mkdir(parents=True, exist_ok=True)
    save_file({f"{k}.{ab}": getattr(m, ab).detach().float().contiguous().cpu() for k, m in loras.items() for ab in ("A", "B")}, str(to / "lora.safetensors"))


@torch.no_grad()
def evaluate() -> dict:
    got = [losses(row) for row in held]
    return {"kl": round(float(sum(g[0] for g in got) / len(got)), 4), "hidden": round(float(sum(g[1] for g in got) / len(got)), 4),
            "same": round(sum(g[2] for g in got) / len(got), 4)}


for q in params:
    q.requires_grad_(True)
opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
print(f"eval before: {evaluate()}", flush=True)
rng, seen, t0 = random.Random(0), [0.0, 0.0], time.time()
todo: list[int] = []
for step in range(1, args.steps + 1):
    if not todo:
        todo = rng.sample(range(len(train)), len(train))
    kl, hidden, _ = losses(train[todo.pop()])
    loss = kl + args.hidden_w * hidden
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    seen[0] += kl.item()
    seen[1] += hidden.item()
    if step % 20 == 0:
        print(f"step {step} kl {seen[0] / 20:.4f} hidden {seen[1] / 20:.4f} · {(time.time() - t0) / step:.2f}초/걸음 · GPU {torch.cuda.max_memory_allocated() / 2**30:.0f}GB", flush=True)
        seen = [0.0, 0.0]
    if step % args.eval_every == 0 or step == args.steps:
        print(f"eval step {step}: {evaluate()}", flush=True)
        save(out / f"step-{step}")
save(out)
print(f"TALK-PRUNE-DONE {out}", flush=True)
