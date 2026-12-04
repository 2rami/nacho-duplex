"""학습한 전이중 나쵸를 통화에 굴려 본다 — 사람 채널을 칸마다 들려주고, 나쵸가 칸마다 내는 속말 글과 소리를 받아 적는다.

    FISH_SPEECH=… python duplex_listen.py CKPT_DIR NACHO_MERGED RUN_DIR OUT_DIR USER.wav [USER.wav …] \
        [--extra 글되살림.safetensors] [--seconds 60] [--asr http://127.0.0.1:9303] [--control]

USER.wav 가 두 채널(구운 통화)이면 0번(사람)만 쓰고, 옆에 같은 이름 .json 이 있으면 원래 대본을 같이 보여 준다.
줄 짜기는 train_duplex.interleave 와 같다: 칸마다 [사람 말 글?]을 넣고 나쵸가 글(말 시작)을 열지 정한다(--start-p 문턱).
열면 본디 TTS 꼴 덩이를 <|voice|> 가 나올 때까지 쓰고, 그 칸의 나쵸 소리 줄을 낸다.
생각/말 두 패스를 한 묶음(batch 2)으로 돌린다: 0번 = 생각(전이중 LoRA·사람 소리 어댑터, 말 열기와 속말 글),
1번 = 말(LoRA 를 끈 나쵸판, 소리 줄) — 둘이 같은 줄을 본다. 한 패스로 LoRA 를 합치면 소리 줄이 덩이를 못 읽었다
(duplex-14 읽기 0.99, LoRA 를 끄면 0.01).
통화마다 세 갈래를 돌린다: heard(옆 .json 의 사람 어절로 받아쓰기 글 줄을 학습 때와 같은 늦음으로 끼움) · 소리만 ·
mute(--control, 사람 채널 무음·글 없음 — 결과가 같으면 듣고 있지 않은 것이다).
결과: OUT_DIR/<통화>-{heard,audio,mute}/{stereo.wav(왼쪽 사람·오른쪽 나쵸), nacho.wav, timeline.txt}
"""
import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("FISH_DRAMA3_FP8_EXPERTS", "1")
sys.path.insert(0, os.environ.get("FISH_SPEECH", "/workspace/drama3-lab/fish-speech"))
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.backbone import backbone_name  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.generate import build_drama3_prompt  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.tower import (  # noqa: E402
    RAS_WINDOW_FRAMES, TOWER_CHECKPOINT_PREFIXES, sample_top_k_top_p)
from fish_speech.models.text2semantic.inference import decode_to_audio, load_codec_model  # noqa: E402
from fish_speech.models.text2semantic.sampling import DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_TOP_P  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from build_duplex import encode, heard_events, heard_phrases, system_prompt, turn_burst  # noqa: E402
from hearing import Hearing  # noqa: E402

# 속말 글 묶음을 나누는 빈 칸 수(0.5초) — build_duplex 는 어절마다 제 시각에 놓아 어절 사이에 빈 칸이 낀다
GROUP_GAP = 11
# 속말 덩이는 차례 하나의 말이라 길어도 이 안쪽 — 넘게 이어지면 고장 난 것이라 소리로 돌린다
MAX_TEXT_RUN = 120

p = argparse.ArgumentParser()
p.add_argument("ckpt"), p.add_argument("nacho"), p.add_argument("run"), p.add_argument("out")
p.add_argument("users", nargs="+")
p.add_argument("--extra", nargs="*", default=[])
p.add_argument("--think-extra", nargs="*", default=[],
               help="생각 패스에만 더할 합친 무게(글 되살림 LoRA, 학습 때 --extra) — 말 패스까지 덮으면 대화 중간 읽기가 0.19 → 0.99")
p.add_argument("--seconds", type=float, default=60)
p.add_argument("--start", type=float, default=0)
p.add_argument("--asr", default="")
p.add_argument("--control", action="store_true")
p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
p.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
p.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--ear-feats", default="", help="ear_features.py 가 듣기 구간 사람 소리(16kHz)에서 뽑은 토큰 폴더(<통화 이름>.feat.npy) — 귀가 있는 판")
p.add_argument("--hear-self", action="store_true",
               help="스스로 받아적는 판(train_duplex --hear-self) — self 갈래에서 사람 말 글을 모델이 적고, 말 열기는 <|im_end|> 몫으로 뽑는다")
p.add_argument("--hear-phrase", type=float, default=0.0, help="숨마다 덩이로 받아적는 판(train_duplex --hear-phrase 와 같은 초)")
p.add_argument("--hear-margin", type=float, default=1.0, help="받아적기 몫이 다음 칸 몫보다 이만큼(로그) 커야 적는다")
p.add_argument("--barge", type=float, default=0.3, help="사람 소리가 이만큼(초) 이어지면 나쵸가 하던 말을 멈추고 남은 문장을 버린다 — 0 이면 안 멈춘다. "
                    "실시간 엔진(duplex_rt)은 소리만으로는 안 멈추고, 그만큼 소리가 난 뒤 귀가 받아쓴 말이 와야 멈춘다")
p.add_argument("--start-p", type=float, default=0.5,
               help="사람 소리 줄 다음에 글(말 시작)을 열 확률 문턱 — 칸마다(초당 21번) 뽑으면 2%%만 돼도 2초에 한 번 새 말을 열어 "
                    "앞 말을 읽다 끊었다(duplex-12 첫 듣기)")
p.add_argument("--start-sample", action="store_true",
               help="문턱 대신 칸마다 그 확률로 뽑는다 — 생각 LoRA 는 말 열기를 칸마다의 확률(dec)로 배워 한 칸에서 0.5 를 넘지 않았다(duplex-15)")
args = p.parse_args()

t0 = time.time()
ckpt = Path(args.ckpt)
model = FishOmniModel.from_pretrained(args.ckpt, devices=["cuda"], tower_device="cuda", dtype=torch.bfloat16)
model.requires_grad_(False)
backbone, tower, cfg, tok = model.backbone, model.audio_decoder, model.config, model.tokenizer
bb_params, tw_params = dict(backbone.named_parameters()), dict(tower.named_parameters())


def param(key):
    if key.startswith("audio_decoder"):
        old, new = next((o, n) for o, n in TOWER_CHECKPOINT_PREFIXES.items() if key.startswith(o))
        return tw_params[new + key[len(old):]]
    return bb_params[backbone_name(key)]


run = Path(args.run)
with torch.no_grad():
    for path in [args.nacho, *args.extra]:
        for key, value in load_file(str(path)).items():
            q = param(key)
            q.copy_(value.to(q.device, q.dtype))
del bb_params, tw_params
# 생각 패스가 덮어쓸 본체 키(타워는 말 패스만 쓴다)와 그 파일 — 학습(--extra)도 나쵸판 위에 값을 그대로 덮었다.
# 파일을 통째로 읽어 차이를 한꺼번에 들고 있던 판은 올리는 동안 10GB 가 더 떠 DGX Spark 가용이 15GB 아래로 내려갔다(12-01)
think_files = [safe_open(str(path), "pt", device="cuda") for path in args.think_extra]
think_src = {key: f for f in think_files for key in f.keys() if not key.startswith("audio_decoder")}


class Think(nn.Module):
    """생각 패스에서만(on) 생각 무게(나쵸판 + 글 되살림 차이 + LoRA 를 미리 합친 것)로 곱한다 — 말 패스는 같은 자리의 나쵸판 무게다.
    차이와 LoRA 를 걸음마다 따로 곱해 더하던 판은 같은 층을 두세 번 계산해 생각 패스가 칸당 92ms(말 패스 22ms)였다."""

    on = False

    def __init__(self, base: nn.Module, W: torch.Tensor):
        super().__init__()
        self.base, self.W, self.hit = base, W, False

    def forward(self, x):
        if not Think.on:
            return self.base(x)
        self.hit = True
        # 실시간 엔진은 W 를 FP8 층으로 바꿔 끼운다(나쵸 목소리 서버의 빠른 길)
        return self.W(x) if isinstance(self.W, nn.Module) else F.linear(x, self.W, self.base.bias)


lora = load_file(str(run / "lora.safetensors"))
thinks = []
with torch.no_grad():
    for key in sorted({k.rsplit(".", 1)[0] for k in lora} | set(think_src)):
        parent, attr = backbone_name(key).removesuffix(".weight").rsplit(".", 1)
        mod = backbone.get_submodule(parent)
        base = getattr(mod, attr)
        assert isinstance(base, nn.Linear) and base.weight.dtype == torch.bfloat16, (key, type(base), base.weight.dtype)
        W = (think_src[key].get_tensor(key) if key in think_src else base.weight).float()
        if f"{key}.A" in lora:
            W += lora[f"{key}.B"].cuda().float() @ lora[f"{key}.A"].cuda().float()
        thinks.append(Think(base, W.to(base.weight.dtype)))
        setattr(mod, attr, thinks[-1])
        del W
del think_src, think_files
ad = {k: v.cuda().float() for k, v in load_file(str(run / "adapters.safetensors")).items()}
# 속말 덩이 첫 토큰(<|im_end|>) — 「말 시작」, 학습처럼 모든 줄에서 배운 숫자를 더한다
TURN_ID = tok.encode("<|im_end|>\n").ids[0]
VOICE_ID = tok.token_to_id("<|voice|>")
# 덩이 여는 틀(build_duplex.turn_burst 의 앞 조각들) — 생각 LoRA 는 여는 것을 글 몫 대 소리 몫으로만 배워(dec 0.03)
# 글 가운데 어느 토큰으로 열지는 안 배운다(duplex-15 txt_turn 7.5). 틀은 늘 같으니 그대로 넣고 말만 쓰게 한다
OPEN = [i for part in ("<|im_end|>\n", "<|im_start|>user\n", "<|speaker:0|>") for i in tok.encode(part).ids]
# 닫는 틀도 같다 — 말을 다 쓰면(<|im_end|>) 넣는다. 생각 LoRA 가 assistant 뒤에 <|voice|> 대신 아무 토큰이나 이어 써 덩이가 120 토큰까지 갔다
CLOSE = [i for part in ("<|im_end|>\n", "<|im_start|>assistant\n<|voice|>") for i in tok.encode(part).ids]
# 말 토큰 하나를 읽는 데 드는 칸 수의 아래쪽(보통 6칸 안팎) — 이만큼 읽기 전에는 끝 표시가 나와도 쉬지 않는다
MIN_FRAMES_PER_TOKEN = 3
# 사람 소리로 칠 칸 크기(RMS) — 합성 통화의 말은 0.2 안팎, 쉴 때는 0 이다
BARGE_RMS = 0.02
CACHE_ATTRS = ("k_cache", "v_cache", "conv_state", "recurrent_state")
turn_bias = float(ad["turn.bias"])
hearing = (Hearing(tok, cfg.semantic_start_token_id, tok.token_to_id("<|speaker:1|>"), TURN_ID, args.hear_margin, args.hear_phrase > 0)
           if args.hear_self else None)


def sentences(text: str) -> list[str]:
    """말 패스에 하나씩 넣을 문장들 — 네 글자 안쪽 토막(「네.」)은 다음 문장에 붙인다(한 음절 덩이는 본디 TTS 도 잘못 읽는다)."""
    out = []
    for s in re.split(r"(?<=[.?!…~])\s+", text.strip()):
        if out and len(re.sub(r"\W", "", out[-1])) < 4:
            out[-1] += " " + s
        elif s:
            out.append(s)
    return out or [text]


def adapter(x: torch.Tensor) -> torch.Tensor:
    x = x.float() - ad["user.mean"]
    return ad["user.g"] * x + F.linear(F.linear(x, ad["user.A"]), ad["user.B"])
codec = load_codec_model(ckpt / "codec.pth", "cuda", torch.bfloat16)
SR = codec.sample_rate
FPS = SR / codec.frame_length
PREFIX = torch.tensor(tok.encode(system_prompt()).ids)


def prefix_ids(system: str = "") -> list[int]:
    """통화의 시스템 프롬프트(비우면 기본 한 줄)를 줄 맨 앞 글 토큰으로."""
    return tok.encode(system_prompt(system)).ids
W = 1 + cfg.audio_decoder.num_codebooks
POSITIONS = torch.arange(1 << 15, device="cuda")
print(f"loaded {time.time() - t0:.0f}s", flush=True)



def rows_of(codes: torch.Tensor) -> torch.Tensor:
    codes = codes.long()
    return torch.cat((codes[:1] + cfg.semantic_start_token_id, codes)).T


def embed_rows(rows: torch.Tensor) -> torch.Tensor:
    return tower.embed_backbone(rows, backbone.embed(rows[:, 0]))


# 나쵸 침묵 칸 하나(1초 무음을 코덱으로 — 가운데 칸)
SILENT = rows_of(encode(codec, np.zeros(SR, np.float32), SR))[10:11].cuda()


class Pass:
    """한 패스의 본체 기억(캐시)과 자리 — 두 패스가 무게는 같이 쓰고 기억은 따로 쥔다(돌 때마다 바꿔 끼운다).
    말 패스가 사람 말 글 줄까지 보면 학습 안 한 나쵸판이라 그 글을 소리 내어 읽었다(duplex-15 「너무 너무 잠깐」)."""

    def __init__(self, think: bool, capacity: int):
        self.think, self.pos, self.hidden = think, 0, None
        backbone.setup_caches(max_batch_size=1, max_seq_len=capacity)
        self.cache = [(m, a, getattr(m, a)) for m in backbone.modules() for a in CACHE_ATTRS
                      if isinstance(getattr(m, a, None), torch.Tensor)]

    def run(self, emb: torch.Tensor) -> torch.Tensor:
        """emb [T, H] 을 이어 넣고 그 숨은 상태 [T, H] 를 돌려준다."""
        for m, a, t in self.cache:
            setattr(m, a, t)
        Think.on = self.think
        T = len(emb)
        self.hidden = backbone(inputs_embeds=emb.to(torch.bfloat16)[None], input_pos=POSITIONS[self.pos: self.pos + T])[0]
        self.cache = [(m, a, getattr(m, a)) for m, a, _ in self.cache]
        self.pos += T
        return self.hidden

    def logits(self) -> torch.Tensor:
        return backbone.compute_logits(self.hidden[-1:]).float()


def text_rows(ids: list[int]) -> torch.Tensor:
    rows = torch.zeros((len(ids), W), dtype=torch.long, device="cuda")
    rows[:, 0] = torch.tensor(ids)
    return rows


class Talker(Pass):
    """말 패스 — 첫 속말 덩이에서 시작해 자기 소리 줄과 속말 덩이(도구 부름 뺀 말)만 본다. 타워도 이 패스만."""

    def __init__(self, capacity: int, first: str):
        super().__init__(False, capacity)
        tower.setup_caches(capacity)
        self.frames = torch.zeros((capacity, W), dtype=torch.long, device="cuda")
        self.history = torch.full((RAS_WINDOW_FRAMES,), -1, dtype=torch.long, device="cuda")
        # 본디 TTS 는 덩이를 한 마디로 읽어 첫 문장 끝에서 쉬어 버린다(duplex-20 네 문장 중 첫 문장만, 「네, 일 분 반이 …」→「네.」)
        # — 문장마다 따로 넣는다. 새 덩이가 오면 못 읽은 문장은 버린다(새 생각이 앞 생각을 덮는다)
        first, *self.queue = sentences(first)
        self.idle, self.spoken, self.until = False, 0, MIN_FRAMES_PER_TOKEN * len(tok.encode(first).ids)
        # 첫 덩이는 본디 TTS 프롬프트 그대로(학습 안 한 판 0.01) — 전이중 프롬프트 뒤에 덩이를 붙이면 빈 <|voice|> 차례가 끼어
        # 첫 덩이를 두 마디만 읽고 말았다(duplex-17 「그건 좀 … 위험해요」, 「헐」→「팔」)
        rows = build_drama3_prompt(first, tok, cfg).cuda()
        self.frames[: len(rows)] = rows
        h = self.run(embed_rows(rows))
        tower.prefill(h[:-1], POSITIONS[: len(rows) - 1], rows[:-1], rows[1:])
        self.push(rows[:, 0])

    def push(self, tokens: torch.Tensor) -> None:
        self.history = torch.cat((self.history, tokens))[-RAS_WINDOW_FRAMES:]

    def read(self, said: str) -> None:
        self.queue = sentences(said)
        self.next()

    def stop(self) -> None:
        self.queue.clear()
        self.idle = True

    def next(self) -> None:
        said = self.queue.pop(0)
        self.idle, self.until = False, self.spoken + MIN_FRAMES_PER_TOKEN * len(tok.encode(said).ids)
        self.feed(text_rows(turn_burst(tok, said)))

    def feed(self, rows: torch.Tensor) -> None:
        last, prev = self.pos - 1, self.hidden[-1:]
        self.frames[self.pos: self.pos + len(rows)] = rows
        h = self.run(embed_rows(rows))
        tower.prefill(torch.cat((prev, h[:-1])), POSITIONS[last: last + len(rows)], self.frames[last: last + len(rows)], rows)
        self.push(rows[:, 0])

    def speak(self) -> torch.Tensor:
        self.spoken += 1
        logits = None if self.idle else self.logits()
        # 덩이를 다 읽으면(본디 TTS 의 끝 표시) 다음 덩이까지 침묵 줄 — 끝 표시를 막고 계속 뽑으면 빈 칸에 「할」 같은
        # 소리를 지어냈다(duplex-17). 첫 문장 끝에서 끝 표시가 나와 뒤 문장을 버린 적이 있어 마지막 문장은 길이만큼 읽힌다.
        # 남은 문장이 있으면 끝 표시가 곧 문장 끝이라 하한을 기다리지 않고 다음 문장을 넣는다
        if logits is not None and logits.softmax(-1)[0, cfg.eos_token_id].item() >= 0.5:
            if self.queue:
                self.next()
                logits = self.logits()
            elif self.spoken > self.until:
                self.idle = True
        if self.idle:
            self.feed(SILENT)
            return SILENT
        # 글(끝 표시 <|im_end|> 포함)은 막는다. -inf 면 decode_step 의 유한 검사에 걸린다
        logits[:, : cfg.semantic_start_token_id] = -1e9
        last = self.pos - 1
        row = tower.decode_step(logits, self.hidden[-1:], POSITIONS[last: last + 1], self.frames[last: last + 1], self.history,
                                temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
        self.frames[self.pos] = row[0]
        self.run(embed_rows(row))
        self.push(row[0, :1])
        return row


@torch.inference_mode()
def ear_of(stem: str, n: int) -> list[torch.Tensor]:
    """칸마다 그 칸에 쓸 수 있게 되는 소리 인코더 토큰들을 귀 연결층에 통과시킨 줄들 [토큰, H](귀가 없으면 빈 것)."""
    if not args.ear_feats:
        return [torch.zeros((0, 1), device="cuda")] * n
    base = Path(args.ear_feats) / stem
    feats, avail = np.load(f"{base}.feat.npy"), np.load(f"{base}.avail.npy")
    x = torch.from_numpy(feats.astype(np.float32)).cuda()
    x = F.gelu(F.linear(F.layer_norm(x, (x.shape[-1],)), ad["ear.p1.weight"], ad["ear.p1.bias"]))
    x = F.linear(x, ad["ear.p2.weight"], ad["ear.p2.bias"])
    cut = np.searchsorted(avail, np.arange(n + 1) / FPS, side="right")
    return [x[cut[k]: cut[k + 1]] for k in range(n)]


def converse(user: np.ndarray, heard: dict[int, list[int]] | None, ear: list[torch.Tensor],
             hear_self: bool) -> tuple[np.ndarray, list[tuple[int, int]], np.ndarray, list[int], list[tuple[int, list[int]]]]:
    """사람 채널 전체를 칸마다 들려주며 나쵸 소리와 속말 글 토큰(나온 칸, 토큰)들, 사람 소리에 말을 멈춘 칸들, 스스로 받아적은 글을 뽑는다.
    heard 는 칸 → 사람 말 글 덩이(바깥 받아쓰기), hear_self 면 그 자리에 모델이 적는다."""
    user_rows = rows_of(encode(codec, user, SR)).cuda()
    n, P = len(user_rows), len(PREFIX)
    fl = codec.frame_length
    voiced = np.sqrt(np.mean(np.pad(user, (0, max(0, n * fl - len(user))))[: n * fl].reshape(n, fl) ** 2, 1)) > BARGE_RMS
    barge, run, cuts = round(args.barge * FPS), 0, []
    capacity = P + 4 * n + sum(map(len, (heard or {}).values())) + MAX_TEXT_RUN
    for m in thinks:
        m.hit = False
    think = Pass(True, capacity)
    think.run(embed_rows(text_rows(PREFIX.tolist())))
    missed = sum(not m.hit for m in thinks)
    assert not missed, f"생각 LoRA {missed}/{len(thinks)} 곳이 안 불렸다 — 무게를 직접 읽는 길이 있다"
    talker, start, text, audio, p_open, wrote = None, n, [], [], [], []
    if hear_self:
        hearing.reset()

    def think_logits() -> torch.Tensor:
        logits = think.logits()
        logits[:, TURN_ID] += turn_bias
        return logits

    for k in range(n):
        if k < len(ear) and len(ear[k]):
            think.run(ear[k])
        if (heard or {}).get(k):
            think.run(embed_rows(text_rows(heard[k])))
        logits = think_logits()
        if hear_self:
            ids = []
            while (tid := hearing.pick(logits[0], k, len(ids))) is not None:
                ids.append(tid)
                think.run(embed_rows(text_rows([tid])))
                logits = think_logits()
            if ids:
                wrote.append((k, ids))
        p_open.append((hearing.open_prob(logits[0]) if args.hear_self else logits.softmax(-1)[0, : cfg.semantic_start_token_id].sum()).item())
        go = torch.rand(()).item() < p_open[-1] if args.start_sample else p_open[-1] >= args.start_p
        if go:
            think.run(embed_rows(text_rows(OPEN)))
            said = []
            logits = think_logits()
            for _ in range(MAX_TEXT_RUN):
                logits[:, cfg.semantic_start_token_id:] = -1e9
                pick = sample_top_k_top_p(logits, args.temperature, args.top_k, args.top_p).item()
                if pick == TURN_ID:
                    break
                said.append(pick)
                think.run(embed_rows(text_rows([pick])))
                logits = think_logits()
            think.run(embed_rows(text_rows(CLOSE)))
            text += [(k, t) for t in OPEN + said + CLOSE]
            spoken = re.sub(r"<ask>.*?(</ask>|$)", "", tok.decode(said), flags=re.S).strip()
            if talker is None:
                talker, start = Talker(capacity, spoken), k
            else:
                talker.read(spoken)
        # 말 패스는 받은 덩이를 끝까지 읽어 사람이 「잠깐」 하고 고쳐 말하는 위에 8초를 더 읽었다(duplex-20 call0100) —
        # 사람 소리가 이어지면 하던 말을 멈춘다. 생각 패스는 멈춘 뒤의 침묵 줄을 보고, 사람 말이 끝나면 새 덩이를 연다
        run = run + 1 if voiced[k] else 0
        if barge and run >= barge and talker is not None and not talker.idle:
            talker.stop()
            cuts.append(k)
        # 첫 덩이 전에는 나쵸가 말하지 않는다 — 생각 패스에는 침묵 줄을 준다(학습 재료의 나쵸 침묵 칸과 같다)
        row = talker.speak() if talker is not None else SILENT
        if talker is not None:
            audio.append(row[0])
        think.run(embed_rows(row).float() + adapter(embed_rows(user_rows[k: k + 1])))
    wav = np.zeros(start * codec.frame_length, np.float32)
    if audio:
        codes = torch.stack(audio)[:, 1:].T.contiguous()
        wav = np.concatenate((wav, decode_to_audio(codes, codec).float().cpu().numpy()))
    return wav, text, np.array(p_open), cuts, wrote


def asr(x: np.ndarray) -> str:
    pcm = base64.b64encode((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()).decode()
    req = urllib.request.Request(args.asr + "/asr", json.dumps({"wav": pcm, "sr": SR}).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120)).get("text", "")


def speech_regions(x: np.ndarray) -> list[tuple[float, float]]:
    """0.05초 칸 크기로 말한 구간 — 0.6초 안쪽 틈은 잇고 0.3초보다 짧은 것은 버린다."""
    hop = int(0.05 * SR)
    rms = np.sqrt(np.mean(x[: len(x) // hop * hop].reshape(-1, hop) ** 2, 1))
    on = np.append(rms > max(rms.max(initial=0) * 0.05, 1e-3), False)
    regions, s = [], None
    for i, v in enumerate(on):
        if v and s is None:
            s = i
        elif not v and s is not None:
            if regions and (s - regions[-1][1]) * 0.05 < 0.6:
                regions[-1] = (regions[-1][0], i)
            else:
                regions.append((s, i))
            s = None
    return [(a * 0.05, b * 0.05) for a, b in regions if (b - a) * 0.05 >= 0.3]


def timeline(nacho: np.ndarray, text: list[tuple[int, int]], p_open: np.ndarray, cuts: list[int], wrote: list, meta: Path) -> list[str]:
    events, group = [(k / FPS, "멈춤", "사람 소리에 하던 말을 멈춤") for k in cuts], []
    for k, ids in wrote:
        if group and k - group[-1][0] > GROUP_GAP:
            events.append((group[0][0] / FPS, "나쵸 귀", tok.decode([t for _, w in group for t in w]).replace("<|speaker:1|>", "").strip()))
            group = []
        group.append((k, ids))
    if group:
        events.append((group[0][0] / FPS, "나쵸 귀", tok.decode([t for _, w in group for t in w]).replace("<|speaker:1|>", "").strip()))
    group = []
    # 말 열기 확률의 봉우리(앞뒤 0.5초에서 가장 높고 0.05 넘는 칸) — 원래 대본의 차례 바뀜 자리와 맞대 본다
    for k in range(len(p_open)):
        near = p_open[max(0, k - GROUP_GAP): k + GROUP_GAP + 1]
        if p_open[k] >= 0.05 and p_open[k] == near.max():
            events.append((k / FPS, "열기", f"{p_open[k]:.2f}"))
    for k, tid in text + [(None, None)]:
        if group and (k is None or k - group[-1][0] > GROUP_GAP):
            events.append((group[0][0] / FPS, "나쵸 속말", tok.decode([t for _, t in group])))
            group = []
        if k is not None:
            group.append((k, tid))
    if args.asr:
        for a, b in speech_regions(nacho):
            events.append((a, "나쵸 소리", f"{asr(nacho[int(a * SR): int(b * SR)])}  ({b - a:.1f}초)"))
    if meta.exists():
        for s in json.loads(meta.read_text())["segs"]:
            if args.start <= s["start"] < args.start + args.seconds:
                events.append((s["start"] - args.start, "원래 " + ("나쵸" if s["spk"] == "nacho" else "사람"), s["text"]))
    lines = [f"{t:6.1f}s  {who:6}  {what}" for t, who, what in sorted(events, key=lambda e: e[0])]
    lines.append(f"나쵸가 소리 낸 칸 {np.mean(np.abs(nacho) > 0.02):.0%} · 속말 글 토큰 {len(text)} · "
                 f"말 열기 확률 칸마다 평균 {p_open.mean():.3f} 최대 {p_open.max():.2f} 합 {p_open.sum():.1f}")
    return lines


def main() -> None:
    for path in map(Path, args.users):
        wav, sr = sf.read(path, dtype="float32", always_2d=True)
        user = wav[int(args.start * sr): int((args.start + args.seconds) * sr), 0].copy()
        if sr != SR:
            import soxr

            user = soxr.resample(user, sr, SR).astype(np.float32)
        meta = path.with_suffix(".json")
        words = None
        if meta.exists():
            words = {}
            events = heard_events(tok, json.loads(meta.read_text())["segs"], FPS, args.start)
            gap = round(args.hear_phrase * FPS) if args.hear_phrase else -1
            for f, ids, _ in heard_phrases(events, [False] * len(events), tok.token_to_id("<|speaker:1|>"), gap):
                if f >= 0:
                    words.setdefault(f, []).extend(ids)
        variants = [("heard", user, words)] if words is not None else []
        variants += [("self" if args.hear_self else "audio", user, None)] + ([("mute", np.zeros_like(user), None)] if args.control else [])
        ear = ear_of(path.stem, int(len(user) / codec.frame_length) + 2)
        for name, heard, given in variants:
            torch.manual_seed(args.seed)
            out = Path(args.out) / f"{path.stem}-{name}"
            out.mkdir(parents=True, exist_ok=True)
            t1 = time.time()
            nacho, text, p_open, cuts, wrote = converse(heard, given, ear if name != "mute" else [], name == "self")
            np.save(out / "p_open.npy", p_open)
            print(f"== {out.name}: {len(nacho) / SR:.0f}초 생성 {time.time() - t1:.0f}초", flush=True)
            m = min(len(heard), len(nacho))
            sf.write(out / "nacho.wav", nacho, SR)
            sf.write(out / "stereo.wav", np.stack((heard[:m], nacho[:m]), 1), SR)
            lines = timeline(nacho, text, p_open, cuts, wrote, path.with_suffix(".json"))
            (out / "timeline.txt").write_text("\n".join(lines) + "\n")
            print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
