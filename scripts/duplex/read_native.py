"""학습 안 한 나쵸판이 drama-3 본디 TTS 꼴(user 글 → assistant <|voice|>)로 읽을 때, 나쵸 소리 줄 사이에 사람 소리 줄을
끼워도 글을 끝까지 읽는지 잰다 — 전이중 학습판이 속말 덩이를 못 읽은(오류율 0.95) 까닭이 「덩이 자리」인지 「사람 소리 줄 끼우기」인지 가른다.

    FISH_SPEECH=… python read_native.py CKPT_DIR NACHO_MERGED SAMPLES.pt NAME OUT_DIR [--asr URL] [--turns 4]

평가용 통화 NAME 의 나쵸 속말 덩이마다 소리를 혼자 이어 낸다:
  plain = build_drama3_prompt(글)(본디 TTS), user = 그 뒤 칸마다 정답 사람 소리 줄을 끼움(2026-11-25: 0.01 → 0.98 로 무너짐),
  mid = 전이중 프롬프트 + 앞 MID 칸 나쵸 소리 줄 + 본디 꼴 덩이(<|im_end|> user 글 <|im_end|> assistant <|voice|>),
  inline = 전이중 프롬프트 + 앞 MID 칸 나쵸 소리 줄 + 맨 덩이(<|speaker:0|> 글) — duplex-12 까지의 꼴.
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
from safetensors.torch import load_file  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.backbone import backbone_name  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.generate import build_drama3_prompt, ensure_drama3_caches  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.tower import RAS_WINDOW_FRAMES, TOWER_CHECKPOINT_PREFIXES  # noqa: E402
from fish_speech.models.text2semantic.inference import decode_to_audio, load_codec_model  # noqa: E402
from fish_speech.models.text2semantic.sampling import DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_TOP_P  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from textnorm import cer  # noqa: E402

MAX_FRAMES = 260
MID = 300
SYSTEM = "<|im_start|>system\nfull-duplex phone call. speaker 0 is 나쵸, the assistant.<|im_end|>\n<|im_start|>assistant\n<|voice|>"

p = argparse.ArgumentParser()
p.add_argument("ckpt"), p.add_argument("nacho"), p.add_argument("samples"), p.add_argument("name"), p.add_argument("out")
p.add_argument("--asr", default="http://127.0.0.1:9303")
p.add_argument("--turns", type=int, default=4)
p.add_argument("--extra", nargs="*", default=[], help="나쵸판 위에 덮을 합친 무게(글 되살림 LoRA 등) — 학습 출발점과 같게")
p.add_argument("--modes", default="plain,mid,inline")
a = p.parse_args()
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


with torch.no_grad():
    for path in [a.nacho, *a.extra]:
        for key, value in load_file(path).items():
            param(key).copy_(value.to(param(key).device, param(key).dtype))
del bb, tw
codec = load_codec_model(Path(a.ckpt) / "codec.pth", "cuda", torch.bfloat16)
SR = codec.sample_rate
# 재료(build_duplex)의 속말 덩이 첫 토큰 — 본디 꼴 덩이는 <|im_end|> 로 연다
TURN_ID = tok.encode("<|im_end|>\n").ids[0]
sample = next(d for d in torch.load(a.samples) if d["name"] == a.name)


def rows_of(codes: torch.Tensor) -> torch.Tensor:
    codes = codes.long()
    return torch.cat((codes[:1] + cfg.semantic_start_token_id, codes)).T


def embed_rows(rows: torch.Tensor) -> torch.Tensor:
    return tower.embed_backbone(rows, backbone.embed(rows[:, 0]))


def text_rows(*parts: str) -> torch.Tensor:
    """글 조각마다 따로 토큰으로 — 이어 붙여 토큰화하면 이음매 토큰이 바뀐다(build_drama3_prompt 와 같다)."""
    ids = [i for part in parts for i in tok.encode(part).ids]
    rows = torch.zeros((len(ids), 1 + cfg.audio_decoder.num_codebooks), dtype=torch.long)
    rows[:, 0] = torch.tensor(ids)
    return rows


def prompt_of(mode: str, text: str, f: int) -> torch.Tensor:
    if mode in ("plain", "user"):
        return build_drama3_prompt(text, tok, cfg)
    before = rows_of(sample["self"][:, max(0, f - MID): f])
    if mode == "mid":
        burst = text_rows("<|im_end|>\n", "<|im_start|>user\n", "<|speaker:0|> " + text, "<|im_end|>\n", "<|im_start|>assistant\n<|voice|>")
    else:
        burst = text_rows("<|speaker:0|>", text)
    return torch.cat((text_rows(SYSTEM), before, burst))


@torch.inference_mode()
def speak(prompt: torch.Tensor, user: torch.Tensor | None, n: int) -> np.ndarray:
    prompt = prompt.cuda()
    L, W = prompt.shape
    capacity = L + 2 * n + 4
    ensure_drama3_caches(model, capacity)
    frames = torch.zeros((capacity, W), dtype=torch.long, device="cuda")
    frames[:L] = prompt
    positions = torch.arange(capacity, device="cuda")
    hidden = backbone(inputs_embeds=embed_rows(frames[:L])[None], input_pos=positions[:L])[0]
    tower.prefill(hidden[: L - 1], positions[: L - 1], frames[: L - 1], frames[1:L])
    hidden, pos = hidden[-1:], L - 1
    history = frames[max(0, L - RAS_WINDOW_FRAMES):L, 0].clone()
    audio = []

    def feed(row: torch.Tensor) -> None:
        nonlocal hidden, history, pos
        frames[pos + 1] = row[0]
        history = torch.cat((history[1:], row[0, :1]))
        hidden = backbone(inputs_embeds=embed_rows(row)[None], input_pos=positions[pos + 1: pos + 2])[0]
        pos += 1

    for k in range(n):
        if user is not None and k:
            row = user[k: k + 1]
            tower.prefill(hidden, positions[pos: pos + 1], frames[pos: pos + 1], row)
            feed(row)
        logits = backbone.compute_logits(hidden).float()
        row = tower.decode_step(logits, hidden, positions[pos: pos + 1], frames[pos: pos + 1], history,
                                temperature=DEFAULT_TEMPERATURE, top_k=DEFAULT_TOP_K, top_p=DEFAULT_TOP_P)
        if row[0, 0].item() == cfg.eos_token_id:
            break
        audio.append(row[0])
        feed(row)
    if not audio:
        # 첫 칸부터 끝 표시 — 읽기를 시작조차 못 한 것(글 되살림 LoRA 를 덮은 판에서 나왔다)
        return np.zeros(0, np.float32)
    codes = torch.stack(audio)[:, 1:].T.contiguous()
    return decode_to_audio(codes, codec).float().cpu().numpy()


def asr(x: np.ndarray) -> str:
    pcm = base64.b64encode((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()).decode()
    req = urllib.request.Request(a.asr + "/asr", json.dumps({"wav": pcm, "sr": SR}).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300)).get("text", "")


torch.manual_seed(0)
bursts = sorted((f, ids) for f, ids in sample["text_events"] if ids and ids[0] == TURN_ID and f > 20)[: a.turns]
starts = sorted(f for f, _ in sample["text_events"]) + [sample["self"].shape[1]]
MODES = tuple(a.modes.split(","))
lines, score = [], {m: [] for m in MODES}
for f, ids in bursts:
    n = min(MAX_FRAMES, next(s for s in starts if s > f) - f + 40, sample["self"].shape[1] - f)
    # 덩이 가운데 <|speaker:0|> 뒤 말만(앞뒤 틀 토큰 빼고)
    text = re.sub(r"<\|[^|]*\|>", "", tok.decode(ids).split("user\n", 1)[-1].split("assistant\n", 1)[0]).strip()
    lines.append(f"== 칸 {f} 글: {text}")
    for mode in MODES:
        user = rows_of(sample["user"][:, f: f + n]).cuda() if mode == "user" else None
        x = speak(prompt_of(mode, text, f), user, n)
        sf.write(out / f"{mode}_{f}.wav", x, SR)
        heard = asr(x)
        score[mode].append(cer(text, heard))
        lines.append(f"   {mode:5} [{score[mode][-1]:.2f}] {len(x) / SR:.1f}초 {heard}")
lines.append("오류율 평균 — " + " · ".join(f"{m} {np.mean(score[m]):.2f}" for m in MODES))
(out / "read_native.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines), flush=True)
