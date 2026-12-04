"""속말 덩이를 끝까지 소리로 읽는지만 따로 잰다 — 듣기 시험에서 속말은 맞는데 소리가 「네」「함」 조각으로 끊겼다.

    FISH_SPEECH=… python read_test.py CKPT_DIR NACHO_MERGED RUN_DIR SAMPLES.pt NAME OUT_DIR [--extra …] [--asr URL] [--turns 4]

평가용 통화 NAME 의 나쵸 차례마다: 그 속말 덩이까지는 정답 줄(train_duplex.interleave 와 같은 줄 짜기)을 그대로 넣고,
그 뒤로는 칸마다 정답 사람 소리 줄만 주며 나쵸 소리를 혼자 이어 낸다(글은 막는다). 다음 속말 덩이 전까지(최대 MAX_FRAMES).
받아쓰기로 덩이 글과의 오류율을 재고, 같은 구간의 정답 소리(코덱으로 풀기만 한 것)도 같이 재 받아쓰기·코덱 몫을 가른다.
"""
import argparse
import base64
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

os.environ.setdefault("FISH_DRAMA3_FP8_EXPERTS", "1")
sys.path.insert(0, os.environ.get("FISH_SPEECH", "/workspace/drama3-lab/fish-speech"))
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.backbone import backbone_name  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.generate import ensure_drama3_caches  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.tower import RAS_WINDOW_FRAMES, TOWER_CHECKPOINT_PREFIXES  # noqa: E402
from fish_speech.models.text2semantic.inference import decode_to_audio, load_codec_model  # noqa: E402
from fish_speech.models.text2semantic.sampling import DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_TOP_P  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from textnorm import cer  # noqa: E402

SYSTEM = "<|im_start|>system\nfull-duplex phone call. speaker 0 is 나쵸, the assistant.<|im_end|>\n<|im_start|>assistant\n<|voice|>"
MAX_FRAMES = 260
CHUNK = 128

p = argparse.ArgumentParser()
p.add_argument("ckpt"), p.add_argument("nacho"), p.add_argument("run"), p.add_argument("samples"), p.add_argument("name"), p.add_argument("out")
p.add_argument("--extra", nargs="*", default=[])
p.add_argument("--asr", default="http://127.0.0.1:9303")
p.add_argument("--turns", type=int, default=4)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--parts", default="lora,adapter", help="학습판에서 얹을 것 — 비우면 학습 안 한 판으로 같은 시험(시험 틀 대조군)")
a = p.parse_args()
PARTS = set(filter(None, a.parts.split(",")))
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

model = FishOmniModel.from_pretrained(a.ckpt, devices=["cuda"], tower_device="cuda", dtype=torch.bfloat16)
model.requires_grad_(False)
backbone, tower, cfg, tok = model.backbone, model.audio_decoder, model.config, model.tokenizer
bb, tw = dict(backbone.named_parameters()), dict(tower.named_parameters())


def param(key):
    if key.startswith("audio_decoder"):
        old, new = next((o, n) for o, n in TOWER_CHECKPOINT_PREFIXES.items() if key.startswith(o))
        return tw[new + key[len(old):]]
    return bb[backbone_name(key)]


run = Path(a.run)
with torch.no_grad():
    for path in [a.nacho, *a.extra] + ([run / "merged.safetensors"] if "lora" in PARTS else []):
        for key, value in load_file(str(path)).items():
            param(key).copy_(value.to(param(key).device, param(key).dtype))
del bb, tw
ad = {k: v.cuda().float() for k, v in load_file(str(run / "adapters.safetensors")).items()}
codec = load_codec_model(Path(a.ckpt) / "codec.pth", "cuda", torch.bfloat16)
SR = codec.sample_rate
W = 1 + cfg.audio_decoder.num_codebooks
PREFIX = torch.tensor(tok.encode(SYSTEM).ids)
P = len(PREFIX)
TURN_ID = tok.encode("<|im_end|>\n").ids[0]
sample = next(d for d in torch.load(a.samples) if d["name"] == a.name)


def rows_of(codes: torch.Tensor) -> torch.Tensor:
    codes = codes.long()
    return torch.cat((codes[:1] + cfg.semantic_start_token_id, codes)).T


def embed_rows(rows: torch.Tensor) -> torch.Tensor:
    return tower.embed_backbone(rows, backbone.embed(rows[:, 0]))


def adapter(x: torch.Tensor) -> torch.Tensor:
    if "adapter" not in PARTS:
        return torch.zeros_like(x, dtype=torch.float)
    x = x.float() - ad["user.mean"]
    return ad["user.g"] * x + F.linear(F.linear(x, ad["user.A"]), ad["user.B"])


def context(f: int) -> tuple[torch.Tensor, torch.Tensor]:
    """칸 0..f 를 train_duplex.interleave 와 같이 펴되 칸 f 의 나쵸 소리 줄은 뺀다 — (줄들, 나쵸 소리 줄마다 같은 칸 사람 소리 줄)."""
    events = {}
    for key in ("inject_events", "heard_events", "text_events"):
        for fr, ids in sample[key]:
            if fr <= f:
                events.setdefault(fr, []).extend(ids)
    self_rows, user_rows = rows_of(sample["self"][:, : f + 1]), rows_of(sample["user"][:, : f + 1])
    seq, heard = [], torch.full((P,), -1, dtype=torch.long).tolist()
    for k in range(f + 1):
        for i in events.get(k, []):
            seq.append(torch.tensor([i] + [0] * (W - 1)))
            heard.append(-1)
        if k < f:
            seq.append(self_rows[k])
            heard.append(k)
    pre = torch.zeros((P, W), dtype=torch.long)
    pre[:, 0] = PREFIX
    return torch.cat((pre, torch.stack(seq))), torch.tensor(heard)


@torch.inference_mode()
def read_on(f: int, n: int) -> np.ndarray:
    rows, at = context(f)
    rows = rows.cuda()
    users = rows_of(sample["user"][:, : f + n]).cuda()
    L = len(rows)
    capacity = L + n + 4
    ensure_drama3_caches(model, capacity)
    frames = torch.zeros((capacity, W), dtype=torch.long, device="cuda")
    frames[:L] = rows
    positions = torch.arange(capacity, device="cuda")
    is_self = at >= 0
    for s0 in range(0, L, CHUNK):
        e = min(s0 + CHUNK, L)
        emb = embed_rows(frames[s0:e]).float()
        m = is_self[s0:e]
        if m.any():
            emb[m.cuda()] += adapter(embed_rows(users[at[s0:e][m].cuda()]))
        hidden = backbone(inputs_embeds=emb.to(torch.bfloat16)[None], input_pos=positions[s0:e])[0]
        pe = min(e, L - 1)
        if pe > s0:
            tower.prefill(hidden[: pe - s0], positions[s0:pe], frames[s0:pe], frames[s0 + 1: pe + 1])
    hidden = hidden[-1:]
    pos = L - 1
    history = frames[max(0, L - RAS_WINDOW_FRAMES):L, 0].clone()
    audio = []
    for k in range(n):
        logits = backbone.compute_logits(hidden).float()
        logits[:, : cfg.semantic_start_token_id] = -1e9
        row = tower.decode_step(logits, hidden, positions[pos: pos + 1], frames[pos: pos + 1], history,
                                temperature=DEFAULT_TEMPERATURE, top_k=DEFAULT_TOP_K, top_p=DEFAULT_TOP_P)
        audio.append(row[0])
        frames[pos + 1] = row[0]
        history = torch.cat((history[1:], row[0, :1]))
        emb = embed_rows(row).float() + adapter(embed_rows(users[f + k: f + k + 1]))
        hidden = backbone(inputs_embeds=emb.to(torch.bfloat16)[None], input_pos=positions[pos + 1: pos + 2])[0]
        pos += 1
    codes = torch.stack(audio)[:, 1:].T.contiguous()
    return decode_to_audio(codes, codec).float().cpu().numpy()


@torch.inference_mode()
def truth(f: int, n: int) -> np.ndarray:
    return decode_to_audio(sample["self"][:, f: f + n].long().cuda(), codec).float().cpu().numpy()


def asr(x: np.ndarray) -> str:
    pcm = base64.b64encode((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()).decode()
    req = urllib.request.Request(a.asr + "/asr", json.dumps({"wav": pcm, "sr": SR}).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300)).get("text", "")


torch.manual_seed(a.seed)
bursts = sorted((f, ids) for f, ids in sample["text_events"] if ids and ids[0] == TURN_ID and f > 20)[: a.turns]
starts = sorted(f for f, _ in sample["text_events"]) + [sample["self"].shape[1]]
lines, gen_c, ref_c = [], [], []
for f, ids in bursts:
    n = min(MAX_FRAMES, next(s for s in starts if s > f) - f, sample["self"].shape[1] - f)
    # 덩이 가운데 <|speaker:0|> 뒤 글만(앞뒤 틀 토큰 빼고)
    want = re.sub(r"<\|[^|]*\|>", "", tok.decode(ids).split("user\n", 1)[-1].split("assistant\n", 1)[0]).strip()
    gen, ref = read_on(f, n), truth(f, n)
    sf.write(out / f"read_{f}.wav", gen, SR)
    sf.write(out / f"truth_{f}.wav", ref, SR)
    g, r = asr(gen), asr(ref)
    gen_c.append(cer(want, g))
    ref_c.append(cer(want, r))
    lines += [f"== 칸 {f} ({n / 21.5:.1f}초) 속말: {want}", f"   혼자 읽기 [{gen_c[-1]:.2f}] {g}", f"   정답 소리 [{ref_c[-1]:.2f}] {r}"]
lines.append(f"오류율 평균 — 혼자 읽기 {np.mean(gen_c):.2f} · 정답 소리 {np.mean(ref_c):.2f}")
(out / "read.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines), flush=True)
