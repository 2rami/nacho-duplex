"""관문 시험 — drama-3 나쵸판 본체에 글 대화(맡기기 <ask> 포함)를 짧게 가르쳐 글로 생각하는 힘이 되살아나는지 본다.

    python text_sft.py CKPT_DIR NACHO_MERGED DIALOGUES.jsonl OUT [--steps 300] [--tts 나쵸줄.pt ...]

--tts 를 주면 나쵸 소리 줄((글, 코드) 목록)을 걸음마다 같이 가르친다(글 손실 + 의미·코드북 손실, 나쵸 목소리 LoRA 학습 스크립트와 같은 꼴) —
글만 가르치면 목소리가 무너졌다(2026-11-24 첫 관문: 학습 뒤 나쵸 줄이 첫 칸에서 끝남).

통화 대본(gen_dialogues 꼴)을 ChatML 글 대화로 바꿔 assistant 차례에만 손실을 건다. 맡기기 장면은
assistant 「잠깐만요… <ask>요청</ask>」 → user 「<result>결과</result>」 → assistant 전하기 꼴이다.
학습 전후에 대본에 없는 질문(일반 지식·셈·위로)을 탐욕 디코드로 물어, 지식이 묻혀 있던 것인지 지워진 것인지 가른다.
나쵸 목소리가 상하지 않았는지 보려고 학습 뒤 같은 씨앗으로 나쵸 줄 셋을 읽혀 wav 로 남긴다.
B300 에선 전문가를 bf16 으로 풀어(70GB) 역전파가 바로 돈다.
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
sys.path.insert(0, os.environ.get("FISH_SPEECH", "/workspace/drama3-lab/fish-speech"))
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.backbone import DecoderLayer, backbone_name  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.generate import (  # noqa: E402
    DRAMA3_MESSAGE_END, build_drama3_prompt, generate_drama3)
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.tower import TOWER_CHECKPOINT_PREFIXES  # noqa: E402
from fish_speech.models.text2semantic.inference import decode_to_audio, load_codec_model  # noqa: E402

SYSTEM = "너는 지호님의 AI 비서 나쵸야. 전화로 짧고 따뜻하게 해요체로 답해. 모르는 것·찾아봐야 하는 것은 <ask>요청</ask> 으로 맡겨."
PROBES = [
    "오늘 점심 뭐 먹을지 하나만 추천해 줘.",
    "서울에서 부산까지 KTX로 보통 얼마나 걸려?",
    "열두 곱하기 일곱은 얼마야?",
    "나 요즘 회사 일이 너무 힘들어.",
    "내일 오후 세 시에 일정 있는지 봐 줄래?",
    "한국의 수도가 어디야?",
]
VOICE_LINES = ["안녕하세요, 지호님의 AI 비서 나쵸예요.", "잠깐만요, 일정 한번 볼게요.", "아 그러셨구나, 많이 힘드셨겠어요."]

p = argparse.ArgumentParser()
p.add_argument("ckpt"), p.add_argument("nacho"), p.add_argument("dialogues"), p.add_argument("out")
p.add_argument("--steps", type=int, default=300)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--rank", type=int, default=32)
p.add_argument("--tts", nargs="*", default=[])
p.add_argument("--tts-batch", type=int, default=8)
args = p.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
log = open(out / "log.jsonl", "a")


def say(rec):
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    log.write(json.dumps(rec, ensure_ascii=False) + "\n"), log.flush()


sys.path.insert(0, str(Path(__file__).parent))
import moe_grouped  # noqa: E402

moe_grouped.patch()
_layer_forward = DecoderLayer.forward
DecoderLayer.forward = lambda self, x, ctx: (
    checkpoint(_layer_forward, self, x, ctx, use_reentrant=False) if torch.is_grad_enabled() else _layer_forward(self, x, ctx))


class LoRA(nn.Module):
    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))

    @property
    def weight(self):
        return self.base.weight

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x):
        y = self.base(x)
        return y + F.linear(F.linear(x.float(), self.A), self.B).to(y.dtype)

    def merged(self):
        return (self.base.weight.float() + self.B @ self.A).to(self.base.weight.dtype)


t0 = time.time()
model = FishOmniModel.from_pretrained(args.ckpt, devices=["cuda"], tower_device="cuda", dtype=torch.bfloat16)
model.requires_grad_(False)
backbone, tower, cfg, tok = model.backbone, model.audio_decoder, model.config, model.tokenizer
bb, tw = dict(backbone.named_parameters()), dict(model.audio_decoder.named_parameters())


def param(key):
    if key.startswith("audio_decoder"):
        old, new = next((o, n) for o, n in TOWER_CHECKPOINT_PREFIXES.items() if key.startswith(o))
        return tw[new + key[len(old):]]
    return bb[backbone_name(key)]


with torch.no_grad():
    for key, value in load_file(args.nacho).items():
        param(key).copy_(value.to(param(key).device, param(key).dtype))
del bb, tw
say({"loaded_s": round(time.time() - t0), "gpu_gb": round(torch.cuda.memory_allocated() / 1e9, 1)})


def turns_of(d: dict) -> list[tuple[str, str]]:
    msgs = []
    for t in d["turns"]:
        k, u, a = t["kind"], t["user"], t.get("assistant") or ""
        if k == "barge_in":
            msgs += [("user", u), ("assistant", " ".join(a.split()[: t["barge_after_words"]]) + "…"),
                     ("user", t["barge"]), ("assistant", t["barge_reply"])]
        elif k == "delegate":
            msgs += [("user", u), ("assistant", f"{t['filler']} <ask>{t['ask']}</ask>")]
            if t.get("wait_chat"):
                msgs += [("user", t["wait_chat"]), ("assistant", "네네.")]
            msgs += [("user", f"<result>{t['result']}</result>"), ("assistant", a)]
        elif k == "hazard":
            msgs += [("user", t["cut_after"]), ("assistant", f"{t['interjection']} {a}")]
        elif k == "story" and not a:
            msgs += [("user", u), ("assistant", "응.")]
        else:
            msgs += [("user", u), ("assistant", a)]
    return msgs


def encode(msgs: list[tuple[str, str]]) -> tuple[torch.Tensor, torch.Tensor]:
    ids, mask = [], []
    for role, text in [("system", SYSTEM)] + msgs:
        head = tok.encode(f"<|im_start|>{role}\n").ids
        body = tok.encode(f"{text}<|im_end|>\n").ids
        ids += head + body
        mask += [0] * len(head) + [int(role == "assistant")] * len(body)
    return torch.tensor(ids), torch.tensor(mask, dtype=torch.bool)


rows = [json.loads(l) for l in open(args.dialogues)]
random.Random(0).shuffle(rows)
held = rows[:20]
data = [encode(turns_of(d)) for d in rows[20:]]
tts = []
for path in args.tts:
    for d in torch.load(path):
        if d.get("kind", "train") == "train" and 10 <= d["codes"].shape[1] <= 700:
            tts.append({"text": d["text"], "codes": d["codes"]})
say({"dialogues": len(data), "tokens": sum(len(i) for i, _ in data), "tts_lines": len(tts)})


@torch.inference_mode()
def answer(q: str, max_tokens: int = 80) -> str:
    ids = tok.encode(f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n").ids
    backbone.setup_caches(1, len(ids) + max_tokens + 8)
    model.cache_capacity, model.decode_graphs = 0, None
    h = backbone(torch.tensor(ids, device="cuda")[None], input_pos=torch.arange(len(ids), device="cuda"))[0, -1:]
    out = []
    for i in range(max_tokens):
        nxt = int(backbone.compute_logits(h).float().argmax(-1))
        if nxt == cfg.eos_token_id or nxt >= cfg.semantic_start_token_id:
            break
        out.append(nxt)
        h = backbone(torch.tensor([[nxt]], device="cuda"), input_pos=torch.tensor([len(ids) + i], device="cuda"))[0, -1:]
    return tok.decode(out, skip_special_tokens=False)


def probe(tag: str):
    model.eval()
    for q in PROBES:
        say({"probe": tag, "q": q, "a": answer(q)})
    for d in held[:3]:
        msgs = turns_of(d)
        q = msgs[0][1]
        say({"probe": tag, "held": d["topic"], "q": q, "a": answer(q), "ref": msgs[1][1]})


def speak(tag: str):
    codec = load_codec_model(Path(args.ckpt) / "codec.pth", "cuda", torch.bfloat16)
    for i, line in enumerate(VOICE_LINES):
        torch.manual_seed(1234 + i)
        frames, finish = generate_drama3(model, build_drama3_prompt(line, tok, cfg), max_new_tokens=400)
        if not len(frames):
            say({"voice": tag, "line": line, "seconds": 0, "finish": finish})
            continue
        wav = decode_to_audio(frames[:, 1:].T.contiguous().cuda(), codec).float().cpu().numpy()
        sf.write(out / f"voice-{tag}-{i}.wav", wav, codec.sample_rate)
        say({"voice": tag, "line": line, "seconds": round(len(wav) / codec.sample_rate, 2), "finish": finish})
    del codec
    torch.cuda.empty_cache()


probe("before")
speak("before")

loras = {}
for i, layer in enumerate(backbone.model.layers):
    pre = f"model.language_model.layers.{i}"
    targets = [(layer.mlp.shared_expert, n, f"{pre}.mlp.shared_expert.{n}.weight") for n in ("gate_proj", "up_proj", "down_proj")]
    if layer.layer_type == "full_attention":
        targets += [(layer.self_attn, n, f"{pre}.self_attn.{n}.weight") for n in ("q_proj", "k_proj", "v_proj", "o_proj")]
    else:
        targets += [(layer.linear_attn, n, f"{pre}.linear_attn.{n}.weight") for n in ("in_proj_qkv", "in_proj_z", "out_proj")]
    for parent, name, key in targets:
        m = LoRA(getattr(parent, name), args.rank)
        setattr(parent, name, m)
        loras[key] = m
if tts:
    for group, prefix in ((tower.shared_layers, "audio_decoder_mtp_shared.layers"), (tower.residual_layers, "audio_decoder_mtp.layers")):
        for i, tl in enumerate(group):
            att, ff = tl.transformer_layer.attention, tl.transformer_layer.feed_forward
            for parent, name, key in [(tl, "eh_proj", f"{prefix}.{i}.eh_proj.weight")] + \
                    [(att, n, f"{prefix}.{i}.transformer_layer.attention.{n}.weight") for n in ("wqkv", "wo")] + \
                    [(ff, n, f"{prefix}.{i}.transformer_layer.feed_forward.{n}.weight") for n in ("w1", "w2", "w3")]:
                m = LoRA(getattr(parent, name), args.rank)
                setattr(parent, name, m)
                loras[key] = m
    for i in range(len(tower.codebook_heads)):
        m = LoRA(tower.codebook_heads[i], args.rank)
        tower.codebook_heads[i] = m
        loras[f"audio_decoder_mtp.heads.{i}.weight"] = m
params = [q for m in loras.values() for q in (m.A, m.B)]
say({"lora_modules": len(loras), "params_m": round(sum(q.numel() for q in params) / 1e6, 1)})
opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
rng = random.Random(1)
model.train()
# 탐침·읽기가 잡아 둔 캐시 길이를 넘는 대화도 통째로 돌게 — max_seq_len 0 이면 캐시를 안 쓴다.
# 타워는 캐시가 있으면 학습 중에도 거기에 써 넣어(index_copy_) 그래프가 엉키니 걷는다 — 다음 읽기 때 다시 잡힌다
backbone.max_seq_len = 0
for layer in (*tower.shared_layers, *tower.residual_layers):
    layer.transformer_layer.attention.k_cache = layer.transformer_layer.attention.v_cache = None
model.cache_capacity, model.decode_graphs = 0, None
W = 1 + cfg.audio_decoder.num_codebooks
end_ids = torch.tensor(tok.encode(DRAMA3_MESSAGE_END).ids)


def tts_loss(sample) -> tuple[torch.Tensor, float, float]:
    """나쵸판을 만든 학습과 같은 꼴: 본체는 다음 칸 주 토큰(끝은 eos), 타워는 소리 칸의 코드 1..9."""
    prompt = build_drama3_prompt(sample["text"], tok, cfg)
    codes = sample["codes"].long()
    end = torch.zeros((len(end_ids), W), dtype=torch.long)
    end[:, 0] = end_ids
    rows = torch.cat((prompt, torch.cat((codes[:1] + cfg.semantic_start_token_id, codes)).T, end)).cuda()
    P, nf = len(prompt), codes.shape[1]
    hidden = backbone(inputs_embeds=tower.embed_backbone(rows, backbone.embed(rows[:, 0]))[None])[0]
    idx = torch.arange(P - 1, P + nf, device="cuda")
    sem = F.cross_entropy(backbone.compute_logits(hidden[idx]).float(), rows[idx + 1, 0])
    L = P + nf
    pos = torch.arange(L - 1, device="cuda")
    cur, nxt = rows[: L - 1], rows[1:L]
    semantic = tower.is_semantic(nxt[:, 0])
    h = tower.run_shared(hidden[: L - 1], nxt[:, 1], semantic, pos, cur)
    mask = semantic & (pos >= P - 1)
    per = []
    for i, (layer, head) in enumerate(zip(tower.residual_layers, tower.codebook_heads)):
        h = layer(h, nxt[:, i + 1], semantic, pos)
        per.append(F.cross_entropy(head(h)[mask].float(), nxt[mask, i + 2]))
    cb = torch.stack(per).mean()
    return sem + cb, sem.item(), cb.item()
for step in range(1, args.steps + 1):
    t = time.time()
    batch = rng.sample(data, args.batch)
    loss_sum, n_tok = 0.0, 0
    opt.zero_grad(set_to_none=True)
    for ids, mask in batch:
        ids, mask = ids.cuda(), mask.cuda()
        hidden = backbone(ids[None])[0]
        pos = torch.nonzero(mask[1:]).flatten()
        logits = backbone.compute_logits(hidden[pos]).float()
        loss = F.cross_entropy(logits, ids[pos + 1], reduction="sum")
        (loss / (args.batch * 200)).backward()
        loss_sum, n_tok = loss_sum + loss.item(), n_tok + len(pos)
    sems, cbs = [], []
    for sample in rng.sample(tts, min(args.tts_batch, len(tts))) if tts else []:
        loss, sem, cb = tts_loss(sample)
        (loss / args.tts_batch).backward()
        sems.append(sem), cbs.append(cb)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(), sched.step()
    if step % 10 == 0 or step == 1:
        say({"step": step, "loss": round(loss_sum / n_tok, 4), "sem": round(float(np.mean(sems)), 4) if sems else None,
             "cb": round(float(np.mean(cbs)), 4) if cbs else None, "sec": round(time.time() - t, 2),
             "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)})

save_file({k: m.merged().contiguous().cpu() for k, m in loras.items()}, str(out / "lora_merged.safetensors"))
probe("after")
speak("after")
say({"done": str(out)})
