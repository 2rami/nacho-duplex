"""drama 전이중 학습(한 모델) — drama-3 나쵸판이 칸마다 사람 소리를 들으며 자기 속말 글과 나쵸 소리를 함께 낸다.

    python train_duplex.py CKPT_DIR NACHO_MERGED SAMPLES.pt OUT [--extra 글되살림.safetensors] [--steps N] [--window 1000]

나쵸 목소리판을 만든 LoRA 학습 스크립트(이 레포에 없음)를 따르고 이렇게 바꿨다.
- 줄 짜기: 칸(0.046초)마다 [도구 결과 글 덩이][사람 말 받아쓰기 글 덩이][나쵸 속말 덩이][나쵸 소리 줄] — 덩이는 그 칸에 있을 때만.
  속말 덩이는 drama-3 본디 TTS 꼴(<|im_end|> user <|speaker:0|> 말 <|im_end|> assistant <|voice|>, build_duplex)이라 소리 줄이
  원래 실력으로 읽는다(학습 안 한 나쵸판, 대화 중간에서도 오류율 0.19 — 꼴 없는 맨 덩이는 0.99). 첫 토큰 <|im_end|> 가 「말 시작」이다.
  사람 소리는 나쵸 소리 줄에 Adapter_u 로 더한다(평균을 빼고, 0 에서 시작). 사람 소리 줄을 나쵸 소리 줄 사이에 끼우면
  학습 안 한 나쵸판도 읽기가 0.01 → 0.98 로 무너져(duplex-11·12) 속말은 맞는데 소리가 글을 못 읽었다.
- 출력: 줄마다 다음 줄 토큰 하나를 어휘 전체에서 맞힌다(글이냐 소리냐도 모델이 고른다) — 한 자리에 정답이 하나뿐이다.
  도구 결과·사람 말 글 줄은 바깥에서 들어오는 것이라 맞히지 않는다.
- 사람 말 글 줄은 창마다 --heard-drop 확률로 통째로 빼 소리만 듣고도 따라가게 한다(평가도 둘 다 잰다).
- 앞 판들: 소리 줄에 글 임베딩을 더해 넣기는 400걸음 뒤 이어 쓰는 글 토큰 손실 6.5, 글 토큰을 칸마다 하나씩 끼우기는
  200걸음 뒤 글 손실 7 이고 사람 말 글을 줘도 같았다(토큰마다 소리 줄에서 맞혀야 해 앞 글을 안 읽었다).
- 글 되살림(--extra): 관문 시험의 글·소리 섞어 학습 LoRA(text_sft --tts)를 덮어 글로 생각하는 본체에서 시작한다.
- LoRA 자리: 공유 전문가·타워 + 본체 어텐션 투영.
- 생각/말 가르기(--audio-w 0): 글 손실(처음 13.5)을 줄이느라 LoRA 가 본체를 바꿔 소리 줄이 덩이를 못 읽게 됐다(duplex-14:
  학습 안 한 판 0.01 · 어댑터만 0.03 · LoRA 만 0.99, 소리 손실도 3.57 → 4.25 → 3.68). 그래서 LoRA 는 글(속말·도구·말 시작)만
  배우고, 소리는 LoRA 를 끈 나쵸판이 같은 줄을 보고 읽는다(duplex_listen 이 두 패스를 한 묶음으로 돌린다).
  소리 손실이 없으니 「지금 말을 열까」는 칸마다 글 몫 대 소리 몫 두 갈래 손실로 배운다(안 열 칸이 반대 사례).
강화(--init 앞 판 + --prefs + --open-w): 생각 패스가 뽑은 대답을 로컬 모델이 매긴 좋음/나쁨 짝으로 DPO 하고, 말 열기는 차례마다
「사람 말 도중엔 안 열고 다 들은 뒤 원래 차례까지 사이에서 연다」의 확률을 올린다 — 듣기에서 칸마다 뽑는 그 사건이라 기댓값을 바로 잰다.
모델 안 귀(--ear + --hear-self): 바깥 받아쓰기 대신 Qwen3-ASR 소리 인코더 토큰(ear_features.py, 흐름 듣기 꼴)을 토큰마다 줄 하나로
(쓸 수 있게 된 칸의 바깥 글 다음에) 넣고, 사람 말 글 줄은 모델이 스스로 받아적는다(그 줄을 맞힌다). 칸마다 고르기는 말 시작·받아적기·다음 칸 셋.
토큰을 칸마다 하나씩 나쵸 소리 줄에 더하던 판(duplex-22)은 1500걸음 뒤 받아적기 토큰 정답률 31%, 혼자 적으면 원래 말보다 서너 배 긴
엉뚱한 글이었다 — 받아쓰기 모델의 LLM 처럼 토큰을 제 자리를 가진 줄로 받아야 한다. 줄로 받아도 대화 속 받아적기만으로는
250걸음 뒤 정답률 26%(앞뒤 대화로 짐작하는 몫)였다 — 그래서 먼저 귀 맞추기(--align)로 연결층만 배운다: 나쵸 말 없이
[귀 토큰][사람 말 글]만 칸 차례대로 이은 줄에서 글을 맞힌다(본체·LoRA 는 그대로).
결과: merged.safetensors(LoRA 합친 무게, 나쵸 서버처럼 덮어쓰는 키) + lora.safetensors(키마다 A·B) +
adapters.safetensors(user.A/B/g/mean, turn.bias, 귀가 있으면 ear.*).
"""
import argparse
import json
import math
import os
import random
import sys
import threading
import time
from pathlib import Path

# GB10 은 bf16 전문가(70GB)가 안 들어가 FP8 을 풀어 곱하고, B300 은 bf16 으로 올려 묶음 행렬곱(moe_grouped)으로 돈다
os.environ.setdefault("FISH_DRAMA3_FP8_EXPERTS", "1")
sys.path.insert(0, os.environ.get("FISH_SPEECH", os.path.expanduser("~/fish-speech")))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.backbone import DecoderLayer, backbone_name  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.moe import MoEExperts  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.tower import TOWER_CHECKPOINT_PREFIXES  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from build_duplex import heard_phrases, system_prompt  # noqa: E402
from lora import LoRA, wrap_backbone  # noqa: E402


p = argparse.ArgumentParser()
p.add_argument("ckpt"), p.add_argument("nacho"), p.add_argument("samples"), p.add_argument("out")
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--steps", type=int, default=0)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--rank", type=int, default=32)
p.add_argument("--text-w", type=float, default=1.0, help="글 손실 무게(소리 손실 대비)")
p.add_argument("--audio-w", type=float, default=1.0,
               help="소리 손실 무게 — 0 이면 생각 LoRA(글만, 타워 LoRA 없음): 소리는 LoRA 를 끈 나쵸판이 읽는다")
p.add_argument("--turn-w", type=float, default=0.2,
               help="말 시작 표시 손실 무게(따로 평균) — 글 평균에 섞으면 3%% 몫이라 300걸음 뒤에도 13.9, 1 이면 못 듣는 채로 소리 줄마다 "
                    "글 확률을 통째로 올려 소리 손실이 3.3 → 21 로 무너졌다")
p.add_argument("--heard-drop", type=float, default=0.5, help="사람 말 받아쓰기 글 줄을 통째로 빼는 창 비율")
p.add_argument("--user-mute", type=float, default=0.0,
               help="사람 소리 줄을 침묵 코드로 바꾸는 창 비율(글은 둔다) — 실제 목소리는 생각 패스가 말 끝을 못 알아채 실시간에선 사람 소리 대신 "
                    "침묵을 넣고 글만 준다(duplex_rt ?gain=0). 그 꼴을 학습에서도 보게 한다")
p.add_argument("--silent-codes", default="private/silent_codes.pt", help="침묵 한 칸의 코덱 코드 [코드북] — silent_codes.py 가 만든다")
p.add_argument("--eval-every", type=int, default=100)
p.add_argument("--eval-max", type=int, default=0,
               help="잴 통화 수 상한(0 = 전부). 비서·자유 통화를 세 번씩 넣은 묶음은 재는 통화가 300개를 넘어 한 번 재는 데 12분이 걸렸다 "
                    "— 2000스텝 학습(1시간)에 재기가 2시간을 먹었다")
p.add_argument("--keep-evals", action="store_true",
               help="잴 때마다 LoRA·어댑터를 step-N/ 에 남긴다 — duplex-28 은 200스텝 판이 말 열기 균형이 더 좋았는데(eval_open 1.72 대 끝 2.58) 끝 판만 남았다")
p.add_argument("--adapter-rank", type=int, default=256)
p.add_argument("--user-lr", type=float, default=5e-4,
               help="사람 소리 어댑터 학습률 — 1e-4 면 852걸음 뒤에도 출력이 임베딩의 0.7%%였다. 모든 칸에 더해지니 평균을 빼고 넣는다")
p.add_argument("--turn-bias", type=float, default=0.0,
               help="말 시작 표시 로짓에만 더하는 배우는 숫자의 처음 값 — 바닥값(소리 줄 100개에 1번)을 이 숫자가 맡고 LoRA 는 「지금인가」만 "
                    "배우게 한다. 말 시작이 <|speaker:0|>(처음 -20)일 땐 15 로 시작했는데, <|im_end|>(drama-3 가 원래 자주 내는 끝 표시)에 "
                    "15 를 주면 모든 소리 줄에서 끝 표시가 이겨 처음 소리 손실 12.9 — 되돌리며 LoRA 가 흔들려 읽기가 무너졌다(duplex-13)")
p.add_argument("--window", type=int, default=1000, help="한 번에 보는 칸 수(1000 ≈ 46초) — 글 덩이가 끼어 줄 수는 10~30%% 는다")
p.add_argument("--min-avail-gb", type=float, default=10)
p.add_argument("--extra", nargs="*", default=[], help="나쵸판 위에 차례로 덮을 합친 무게(글 되살림 LoRA 등)")
p.add_argument("--init", default="", help="이어 배울 앞 판(RUN 폴더) — LoRA A·B, 사람 소리 어댑터, 말 시작 숫자를 가져온다")
p.add_argument("--open-w", type=float, default=0.0,
               help="말 열기를 차례마다 「사람 말 도중엔 안 열고, 마지막 어절을 들은 뒤 원래 차례까지 사이 어딘가에서 연다」의 로그 확률로 "
                    "배운다(듣기에서 칸마다 뽑는 바로 그 사건의 확률). 정답 칸 하나만 열기로 두면 그 앞 칸들이 「열지 마」가 돼 확률이 "
                    "앞뒤로 흩어져, 사람 말 뒤 2초 안에 대답할 확률 0.49·사람 말 도중 열 확률 0.36 이었다(duplex-19 시험지)")
p.add_argument("--open-each", type=float, default=0.0,
               help="말 열기 창(마지막 어절을 들은 뒤 ~ 나쵸가 실제로 연 칸)의 칸마다 「지금 연다」를 따로 배운다. --open-w 는 창 전체에서 "
                    "한 번 열 확률만 보아, 첫 묶음에서 확실히 열면 뒤 칸은 배울 거리가 없다 — 실시간에선 첫 묶음에서 안 열면 그 뒤 "
                    "확률이 0.00 으로 떨어져 끝내 대답하지 않았다. 나쵸 차례를 늦춘 재료(build_duplex --late)와 같이 쓴다")
p.add_argument("--prefs", default="", help="judge_eval 이 매긴 학습 통화 대답(think_eval --split train → …judged.json) — 좋음/나쁨 짝으로 DPO")
p.add_argument("--pref-w", type=float, default=1.0)
p.add_argument("--pref-beta", type=float, default=0.1)
p.add_argument("--ear", default="", help="모델 안 귀 — ear_features.py 가 뽑은 소리 인코더 토큰 폴더. 토큰마다 쓸 수 있게 된 칸에 "
                                       "줄 하나로 넣는다")
p.add_argument("--ear-lr", type=float, default=5e-4)
p.add_argument("--hear-self", action="store_true",
               help="사람 말 글 줄을 바깥에서 주지 않고 모델이 스스로 받아적게 한다(그 줄을 맞힌다) — 귀가 모델 안에 있을 때")
p.add_argument("--hear-w", type=float, default=1.0)
p.add_argument("--align", action="store_true",
               help="귀 맞추기 — [귀 토큰][사람 말 글] 줄만으로 받아적기를 배우고 귀 연결층만 바꾼다(LoRA·어댑터는 --init 그대로)")
p.add_argument("--align-lora", action="store_true", help="귀 맞추기에서 LoRA 도 같이 배운다(--lr)")
p.add_argument("--hear-sample", type=float, default=0.0,
               help="이 비율의 창에서 사람 말 글 입력을 모델이 먼저 받아적어 본 것(틀린 것만, 반쯤)으로 바꿔 넣는다 — 정답은 그대로. "
                    "깨끗한 글만 보고 배운 판(duplex-24)은 혼자 적은 거친 글에 되풀이·지어 적기가 쌓이고 고쳐 말한 뒤 대답을 안 했다")
p.add_argument("--hear-phrase", type=float, default=0.0,
               help="사람 말 글을 숨(어절 글 사이가 이만큼 초 넘게 벌어진 곳)마다 덩이로 묶어 덩이 끝에 한꺼번에 둔다 — 0 이면 어절마다")
p.add_argument("--hear-shift", type=int, default=0,
               help="스스로 받아적는 사람 말 글을 이만큼 칸 늦춘다 — 인코더 토큰 둘씩 뽑으면(hop 2) 마지막 토큰이 어절 끝 + 0.32초에야 나와 "
                    "들은 말 글 시각(어절 끝 + 0.3초)보다 늦을 수 있다. retime 여유(0.1초)보다 작게")
args = p.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)


def avail_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1048576


def watchdog():
    # GB10 은 넘치면 OOM 으로 안 죽고 몇 시간 굳는다 — 그 전에 스스로 내린다
    while True:
        if avail_gb() < args.min_avail_gb:
            print(f"WATCHDOG: 가용 {avail_gb():.1f}GB — 멈춤", flush=True)
            os._exit(3)
        time.sleep(2)


threading.Thread(target=watchdog, daemon=True).start()

sys.path.insert(0, str(Path(__file__).parent))
import moe_grouped  # noqa: E402

# Triton W8A8 커널엔 역전파가 없어 FP8 이면 학습 중 전문가를 그때그때 bf16 으로 풀어 곱하고, bf16 이면 묶음 행렬곱
_experts_fast = MoEExperts.forward
MoEExperts.forward = lambda self, x, ids, w: (
    (self.forward_grouped(x, ids, w) if self.fp8 else moe_grouped.grouped_forward(self, x, ids, w))
    if torch.is_grad_enabled() else _experts_fast(self, x, ids, w))
# 층마다 다시 계산한다 — 풀린 전문가 무게를 층 40개치 쥐면 60GB 를 넘는다
_layer_forward = DecoderLayer.forward
DecoderLayer.forward = lambda self, x, ctx: (
    checkpoint(_layer_forward, self, x, ctx, use_reentrant=False) if torch.is_grad_enabled() else _layer_forward(self, x, ctx))


class Adapter(nn.Module):
    """사람 소리를 본체 숨은 차원으로 — 그대로 더하는 문(g)과 낮은 계수 보정(B·A). 둘 다 0 에서 시작해 처음엔 나쵸판과 똑같다."""

    def __init__(self, dim: int, rank: int):
        super().__init__()
        self.g = nn.Parameter(torch.zeros(1, device="cuda"))
        self.A = nn.Parameter(torch.randn(rank, dim, device="cuda") / math.sqrt(dim))
        self.B = nn.Parameter(torch.zeros(dim, rank, device="cuda"))

    def forward(self, x):
        x = x.float()
        return self.g * x + F.linear(F.linear(x, self.A), self.B)


class Ear(nn.Module):
    """소리 인코더 토큰(Qwen3-ASR, 2048)마다 본체 입력 줄 하나 — 받아쓰기 모델의 LLM 이 받는 꼴. 끝 층은 0 에서 시작한다."""

    def __init__(self, dim_in: int, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim_in, elementwise_affine=False, device="cuda")
        self.p1 = nn.Linear(dim_in, dim, device="cuda")
        self.p2 = nn.Linear(dim, dim, device="cuda")
        nn.init.zeros_(self.p2.weight), nn.init.zeros_(self.p2.bias)

    def forward(self, x):
        return self.p2(F.gelu(self.p1(self.norm(x.float()))))


t0 = time.time()
model = FishOmniModel.from_pretrained(args.ckpt, devices=["cuda"], tower_device="cuda", dtype=torch.bfloat16)
model.requires_grad_(False)
backbone, tower, cfg, tok = model.backbone, model.audio_decoder, model.config, model.tokenizer
bb_params, tw_params = dict(backbone.named_parameters()), dict(tower.named_parameters())


def param(key):
    if key.startswith("audio_decoder"):
        old, new = next((o, n) for o, n in TOWER_CHECKPOINT_PREFIXES.items() if key.startswith(o))
        return tw_params[new + key[len(old):]]
    return bb_params[backbone_name(key)]


with torch.no_grad():
    for path in [args.nacho, *args.extra]:
        for key, value in load_file(path).items():
            param(key).copy_(value.to(param(key).device, param(key).dtype))
del bb_params, tw_params
print(f"loaded {time.time() - t0:.0f}s, avail {avail_gb():.1f}GB", flush=True)

loras = {}


def wrap(parent, attr, key):
    m = LoRA(getattr(parent, attr), args.rank)
    setattr(parent, attr, m)
    loras[key] = m


wrap_backbone(backbone.model.layers, args.rank, loras)
TOWER_GROUPS = () if args.audio_w == 0 else (
    (tower.shared_layers, "audio_decoder_mtp_shared.layers"), (tower.residual_layers, "audio_decoder_mtp.layers"))
for group, prefix in TOWER_GROUPS:
    for i, tl in enumerate(group):
        wrap(tl, "eh_proj", f"{prefix}.{i}.eh_proj.weight")
        att, ff = tl.transformer_layer.attention, tl.transformer_layer.feed_forward
        for name in ("wqkv", "wo"):
            wrap(att, name, f"{prefix}.{i}.transformer_layer.attention.{name}.weight")
        for name in ("w1", "w2", "w3"):
            wrap(ff, name, f"{prefix}.{i}.transformer_layer.feed_forward.{name}.weight")
for i in range(len(tower.codebook_heads) if TOWER_GROUPS else 0):
    wrap(tower.codebook_heads, str(i), f"audio_decoder_mtp.heads.{i}.weight")
H = cfg.text.hidden_size
user_ad = Adapter(H, args.adapter_rank)
ear = Ear(2048, H) if args.ear else None
turn_bias = nn.Parameter(torch.full((1,), args.turn_bias, device="cuda"))
lora_params = [q for m in loras.values() for q in (m.A, m.B)]
params = lora_params + [*user_ad.parameters(), turn_bias] + ([*ear.parameters()] if ear else [])
print(f"LoRA {len(loras)} modules + adapters, {sum(q.numel() for q in params) / 1e6:.1f}M params", flush=True)

W = 1 + cfg.audio_decoder.num_codebooks
GIVEN, TEXT, AUDIO, HEARD, EAR = 0, 1, 2, 3, 4
# 귀 줄의 토큰 자리 — 임베딩은 귀 연결층 출력으로 바꿔 끼운다
EAR_ID = tok.token_to_id("<|voice|>")
SP1 = tok.token_to_id("<|speaker:1|>")
# 칸 하나 = 코덱 2048 표본(44.1kHz)
FPS = 44100 / 2048
# 속말 덩이 첫 토큰(<|im_end|>, build_duplex) — 소리 줄 다음에 이걸 내는 것이 「말 시작」이다
TURN_ID = tok.encode("<|im_end|>\n").ids[0]
prefix_ids = torch.tensor(tok.encode(system_prompt()).ids)
P = len(prefix_ids)
prefixes: dict[str, torch.Tensor] = {}


def use_prefix(sample) -> None:
    """이 통화의 시스템 프롬프트를 줄 맨 앞 글로 삼는다(prefix_ids·P) — 통화마다 주인·통화 종류·미리 아는 것이 달라 길이도 다르다.
    줄을 짜는 함수들이 맨 먼저 부른다."""
    global prefix_ids, P
    text = sample.get("system", "")
    if text not in prefixes:
        prefixes[text] = torch.tensor(tok.encode(system_prompt(text)).ids)
    prefix_ids = prefixes[text]
    P = len(prefix_ids)


def rows_of(codes: torch.Tensor) -> torch.Tensor:
    codes = codes.long()
    return torch.cat((codes[:1] + cfg.semantic_start_token_id, codes)).T


def embed_rows(rows: torch.Tensor) -> torch.Tensor:
    return tower.embed_backbone(rows, backbone.embed(rows[:, 0]))


def silent_codes() -> torch.Tensor:
    if "codes" not in silent_cache:
        silent_cache["codes"] = torch.load(args.silent_codes).long()
    return silent_cache["codes"]


silent_cache: dict[str, torch.Tensor] = {}


def window(sample, rng: random.Random):
    T = sample["self"].shape[1]
    a = rng.randrange(0, max(1, T - args.window + 1))
    return a, min(T, a + args.window)


def ear_of(sample):
    if "_ear" not in sample:
        base = Path(args.ear) / sample["name"]
        sample["_ear"] = (np.load(f"{base}.feat.npy", mmap_mode="r"), np.load(f"{base}.avail.npy"))
    return sample["_ear"]


def heard_of(sample) -> list[tuple[int, list[int], bool]]:
    """사람 말 글(칸, 토큰들, 그 조각 소리가 글과 어긋났나) — 스스로 받아적으면 --hear-shift 칸 늦추고 --hear-phrase 면 숨마다 묶는다."""
    bad = sample.get("heard_bad") or [False] * len(sample["heard_events"])
    shift = args.hear_shift if args.hear_self else 0
    return heard_phrases(sample["heard_events"], bad, SP1, round(args.hear_phrase * FPS) if args.hear_phrase else -1, shift)


def interleave(sample, a: int, b: int, heard: bool):
    """칸 a..b 를 [도구 결과?][귀 토큰?][사람 말 글?][속말?][나쵸 소리] 줄로 편다 — 줄들(CPU [L, W]), 줄 종류, 나쵸 소리 줄 무게,
    나쵸 소리 줄 자리, 칸마다 말을 열지 고르는 줄 자리(그 칸의 바깥 글 다음 — 속말이면 덩이 첫 줄, 아니면 소리 줄), 귀 줄마다 인코더 토큰 번호."""
    use_prefix(sample)
    ears = []
    if ear:
        avail = ear_of(sample)[1]
        cut = np.searchsorted(avail, np.arange(a, b + 1) / FPS, side="right")
        ears = [(a + i, list(range(cut[i], cut[i + 1]))) for i in np.nonzero(cut[1:] > cut[:-1])[0]]
    # 소리가 글과 어긋난 조각은 맞히게 하지 않고 바깥 글로 준다 — 대답할 내용은 그 글이다
    heard_k = [(f, ids, HEARD if args.hear_self and not bad else GIVEN) for f, ids, bad in heard_of(sample)] if heard else []
    events = ([(f, ids, GIVEN) for f, ids in sample["inject_events"]] + [(f, ids, EAR) for f, ids in ears] + heard_k
              + [(f, ids, TEXT) for f, ids in sample["text_events"]])
    extra: dict[int, list[tuple[int, int]]] = {}
    for f, ids, k in events:
        if a <= f < b:
            extra.setdefault(f - a, []).extend((i, k) for i in ids)
    counts = torch.ones(b - a, dtype=torch.long)
    given = torch.zeros(b - a, dtype=torch.long)
    for f, toks in extra.items():
        counts[f] += len(toks)
        given[f] = sum(k in (GIVEN, HEARD, EAR) for _, k in toks)
    first = torch.cumsum(counts, 0) - counts
    rows = torch.zeros((int(counts.sum()), W), dtype=torch.long)
    kind = torch.full((len(rows),), AUDIO, dtype=torch.long)
    ear_tok = torch.zeros(len(rows), dtype=torch.long)
    for f, toks in extra.items():
        o = int(first[f])
        ids = torch.tensor([i for i, _ in toks])
        kinds = torch.tensor([k for _, k in toks])
        rows[o: o + len(toks), 0] = torch.where(kinds == EAR, EAR_ID, ids)
        ear_tok[o: o + len(toks)] = torch.where(kinds == EAR, ids, 0)
        kind[o: o + len(toks)] = kinds
    self_at = first + counts - 1
    rows[self_at] = rows_of(sample["self"][:, a:b])
    w = torch.zeros(len(rows))
    w[self_at] = sample["weight"][a:b].float()
    return rows, kind, w, self_at, first + given, ear_tok


def fill_ear(emb: torch.Tensor, sample, at: torch.Tensor, ear_tok: torch.Tensor) -> None:
    """귀 줄(at, 앞머리 뺀 자리) 임베딩을 인코더 토큰을 연결층에 통과시킨 것으로 바꾼다."""
    if ear and len(at):
        feats = ear_of(sample)[0]
        emb[at.cuda() + P] = ear(torch.from_numpy(np.asarray(feats[ear_tok[at].numpy()], dtype=np.float32)).cuda())


def self_mix(emb: torch.Tensor, at: torch.Tensor, gold: torch.Tensor) -> torch.Tensor:
    """사람 말 글 줄(at, 줄 자리) 입력을 모델이 그 자리에서 맞힌 토큰으로 바꾼다 — 틀린 자리 가운데 반쯤만. 바꾼 임베딩을 돌려준다."""
    with torch.no_grad():
        hidden = backbone(inputs_embeds=emb.to(torch.bfloat16)[None])[0]
        pred = backbone.compute_logits(hidden[at - 1]).float()[:, :S_ID].argmax(-1)
        swap = (pred != gold) & (torch.rand(len(at), device="cuda") < 0.5)
        if not swap.any():
            return emb
        rows = torch.zeros((int(swap.sum()), W), dtype=torch.long, device="cuda")
        rows[:, 0] = pred[swap]
        emb = emb.clone()
        emb[at[swap]] = embed_rows(rows).float()
    return emb


def align_loss(sample, a: int, b: int, mix: bool = False):
    """칸 a..b 의 귀 토큰과 사람 말 글만 칸 차례대로 이어 글을 맞힌다 — 나쵸 말이 없으니 대화로 짐작할 몫이 작아 소리를 읽어야 한다."""
    use_prefix(sample)
    cut = np.searchsorted(ear_of(sample)[1], np.arange(a, b + 1) / FPS, side="right")
    heard: dict[int, list[int]] = {}
    for f, ids, bad in heard_of(sample):
        if a <= f < b and not bad:
            heard.setdefault(f - a, []).extend(ids)
    ids, kinds, ear_tok = list(prefix_ids.tolist()), [GIVEN] * P, [0] * P
    for i in range(b - a):
        n = int(cut[i + 1] - cut[i])
        ids += [EAR_ID] * n + heard.get(i, [])
        kinds += [EAR] * n + [HEARD] * len(heard.get(i, []))
        ear_tok += list(range(cut[i], cut[i + 1])) + [0] * len(heard.get(i, []))
    rows = torch.zeros((len(ids), W), dtype=torch.long)
    rows[:, 0] = torch.tensor(ids)
    kinds, ear_tok = torch.tensor(kinds), torch.tensor(ear_tok)
    emb = embed_rows(rows.cuda()).float()
    at = torch.nonzero(kinds == EAR).flatten()
    emb[at.cuda()] = ear(torch.from_numpy(np.asarray(ear_of(sample)[0][ear_tok[at].numpy()], dtype=np.float32)).cuda())
    tgt = torch.nonzero(kinds == HEARD).flatten().cuda()
    if not len(tgt):
        return emb.sum() * 0, {"hear": float("nan"), "hear_acc": float("nan"), "rows": len(ids)}
    if mix:
        emb = self_mix(emb, tgt, rows[:, 0].cuda()[tgt])
    hidden = backbone(inputs_embeds=emb.to(torch.bfloat16)[None])[0]
    logits = backbone.compute_logits(hidden[tgt - 1]).float()
    target = rows[:, 0].cuda()[tgt]
    hear = F.cross_entropy(logits, target)
    return hear, {"hear": hear.item(), "hear_acc": (logits.argmax(-1) == target).float().mean().item(), "rows": len(ids)}


def response_turns(sample) -> list[tuple[int, int, int]]:
    """나쵸 차례마다 (덩이 칸, 그 앞 사람 말 첫 어절 글 칸, 마지막 어절 글 칸) — 앞 덩이 뒤로 들은 말이 있는 차례만.
    사람 말 글 줄을 뺀 창(--heard-drop)에서도 같은 칸을 쓴다(소리로는 그때 들었다)."""
    if "_turns" not in sample:
        heard = sorted(f for f, _, _ in heard_of(sample))
        out, prev = [], -1
        for f, _ in sorted(sample["text_events"], key=lambda e: e[0]):
            hs = [h for h in heard if prev < h <= f]
            prev = f
            if hs:
                out.append((f, hs[0], hs[-1]))
        sample["_turns"] = out
    return sample["_turns"]


def loss_fn(sample, a: int, b: int, heard: bool = True, mix: bool = False, mute: bool = False):
    if sample.get("mute"):
        # 사람 소리 없이 구운 통화는 글이 유일한 귀다 — 글을 빼는 창(--heard-drop)에서도 글을 준다
        heard = True
    seq, kind, w, self_at, decide, ear_tok = interleave(sample, a, b, heard)
    pre = torch.zeros((P, W), dtype=torch.long)
    pre[:, 0] = prefix_ids
    rows = torch.cat((pre, seq)).cuda()
    user_rows = rows_of(silent_codes()[:, None].expand(-1, b - a) if mute else sample["user"][:, a:b]).cuda()

    emb = embed_rows(rows).float()
    emb[self_at.cuda() + P] += user_ad(embed_rows(user_rows) - user_mean)
    fill_ear(emb, sample, torch.nonzero(kind == EAR).flatten(), ear_tok)
    kind, w, self_at = kind.cuda(), w.cuda(), self_at.cuda() + P
    if mix and (kind == HEARD).any():
        at = torch.nonzero(kind == HEARD).flatten() + P
        emb = self_mix(emb, at, rows[at, 0])
    hidden = backbone(inputs_embeds=emb.to(torch.bfloat16)[None])[0]

    # 본체: <|voice|> 줄부터 마지막 앞 줄까지 다음 줄 토큰 하나 — 어휘 전체에서
    L = len(rows)
    idx = torch.arange(P - 1, L - 1, device="cuda")
    logits = backbone.compute_logits(hidden[idx]).float()
    logits[:, TURN_ID] += turn_bias
    ce = F.cross_entropy(logits, rows[idx + 1, 0], reduction="none")
    is_text = kind == TEXT
    prev_text = torch.cat((torch.zeros(1, dtype=torch.bool, device="cuda"), is_text[:-1]))
    turn = is_text & ~prev_text
    # 말을 열까(글) 말까(소리) — duplex_listen 이 문턱을 거는 바로 그 몫. 안 열 칸(다음이 나쵸 소리 줄)이 반대 사례다
    S = cfg.semantic_start_token_id
    dec_at = turn | ((kind == AUDIO) & (w > 0))
    # 잘게 나눠 잰다 — 한 번에 자르면 [줄, 어휘] 복사본이 둘 생겨 카드를 같이 쓰는 날 OOM 이 났다(duplex-18 첫 시도)
    if args.hear_self:
        # 스스로 받아적으면 글 몫에 사람 말 글도 있다 — 말 시작(<|im_end|>)·받아적기(다른 글)·다음 칸(소리) 셋으로 가른다
        def three(c):
            txt, start = c[:, :S].logsumexp(-1), c[:, TURN_ID]
            other = txt + torch.log(-torch.expm1((start - txt).clamp(max=-1e-6)))
            return torch.stack((start, other, c[:, S:].logsumexp(-1)), -1)

        logp3 = torch.cat([three(logits[r]) for r in torch.nonzero(dec_at).flatten().split(256)]).log_softmax(-1)
        each = -logp3.gather(1, (~turn[dec_at]).long()[:, None] * 2)[:, 0]
        logp = torch.stack((logp3[:, 0], logp3[:, 1:].logsumexp(-1)), -1)
    else:
        two = torch.cat([torch.stack((c[:, :S].logsumexp(-1), c[:, S:].logsumexp(-1)), -1)
                         for c in (logits[r] for r in torch.nonzero(dec_at).flatten().split(256))])
        logp = two.log_softmax(-1)
        each = -logp.gather(1, (~turn[dec_at]).long()[:, None])[:, 0]
    is_hear = kind == HEARD
    hear = ce[is_hear].mean() if is_hear.any() else ce.new_zeros(())
    hear_acc = (logits[is_hear].argmax(-1) == rows[idx + 1, 0][is_hear]).float().mean().item() if is_hear.any() else float("nan")
    keep = torch.ones_like(each, dtype=torch.bool)
    opens, opens_each = [], []
    if args.open_w > 0 or args.open_each > 0:
        slot = torch.full((len(kind),), -1, dtype=torch.long, device="cuda")
        slot[dec_at] = torch.arange(len(each), device="cuda")
        for f, u, h in response_turns(sample):
            if not a <= f < b:
                continue
            early = slot[decide[max(u, a) - a: max(h, a) - a].cuda()]
            window = slot[decide[max(h, a) - a: f - a + 1].cuda()]
            assert (early >= 0).all() and (window >= 0).all(), "말 열기 칸이 고르는 자리가 아니다"
            keep[early], keep[window] = False, False
            stay = logp[window, 1].sum().clamp(max=-1e-6)
            opens.append(-(logp[early, 1].sum() + torch.log(-torch.expm1(stay))))
            if len(window):
                # 나쵸가 마지막 어절 글보다 먼저 연 차례(맞장구 겹침)는 창이 비어 평균이 NaN 이 된다
                opens_each.append(-logp[window, 0].mean())
    dec = each[keep].mean()
    opened = torch.stack(opens).mean() if opens else each.new_zeros(())
    opened_each = torch.stack(opens_each).mean() if opens_each else each.new_zeros(())
    del logits
    sem = (ce * w).sum() / w.sum()
    txt = ce[is_text].mean() if is_text.any() else ce.new_zeros(())
    # 덩이 첫 토큰(글이 아닌 줄 다음 글, 곧 <|im_end|>)은 언제 말할지, 나머지 글은 무엇을 말할지 — 둘을 따로 본다.
    # 덩이 안에도 <|im_end|> 가 하나 더 있어(user 글 닫기) 토큰 번호로는 못 가른다
    split = {name: (ce[m].mean().item() if m.any() else float("nan")) for name, m in (
        ("txt_turn", turn), ("txt_word", is_text & ~turn))}
    split["dec"] = dec.item()
    split["hear"], split["hear_acc"] = (hear.item(), hear_acc) if is_hear.any() else (float("nan"), float("nan"))
    split["open"] = opened.item() if opens else float("nan")
    split["open_each"] = opened_each.item() if opens_each else float("nan")
    zero = ce.new_zeros(())
    word = ce[is_text & ~turn].mean() if (is_text & ~turn).any() else zero
    if args.audio_w == 0:
        return (args.text_w * word + args.turn_w * dec + args.open_w * opened + args.open_each * opened_each + args.hear_w * hear), {"sem": sem.item(), "cb": 0.0, "txt": txt.item(), **split, "rows": L - P}
    # 타워: prefill 처럼 앞 줄을 다 넣어 시간축 어텐션을 맞추고 소리 줄에서만 코드 1..9 를 잰다
    pos = torch.arange(L - 1, device="cuda")
    cur, nxt = rows[: L - 1], rows[1:L]
    semantic = tower.is_semantic(nxt[:, 0])
    h = tower.run_shared(hidden[: L - 1], nxt[:, 1], semantic, pos, cur)
    mask = torch.cat((torch.zeros(P - 1, dtype=torch.bool, device="cuda"), kind == AUDIO))
    tw = torch.cat((torch.zeros(P - 1, device="cuda"), w))[mask]
    per = []
    for i, (layer, head) in enumerate(zip(tower.residual_layers, tower.codebook_heads)):
        h = layer(h, nxt[:, i + 1], semantic, pos)
        per.append((F.cross_entropy(head(h)[mask].float(), nxt[mask, i + 2], reduction="none") * tw).sum() / tw.sum())
    cb = torch.stack(per).mean()
    start = ce[turn].mean() if turn.any() else zero
    return args.audio_w * (sem + cb) + args.text_w * word + args.turn_w * start, {"sem": sem.item(), "cb": cb.item(), "txt": txt.item(), **split,
                                          "rows": L - P}


data = torch.load(args.samples)
train = [d for d in data if d["kind"] == "train"]
evals = [d for d in data if d["kind"] == "eval"] or train[:1]
if args.eval_max and len(evals) > args.eval_max:
    evals = random.Random(0).sample(evals, args.eval_max)
with torch.no_grad():
    # 사람 소리는 모든 칸에 있고 대부분 침묵이라 그 평균이 모든 소리 줄에 더해지는 치우침이 된다 — 빼서 조용할 땐 0 언저리로
    user_mean = torch.stack([embed_rows(rows_of(d["user"][:, :2000]).cuda()).float().mean(0) for d in train[:32]]).mean(0)
if args.init:
    with torch.no_grad():
        prev = load_file(str(Path(args.init) / "lora.safetensors"))
        assert {k.rsplit(".", 1)[0] for k in prev} == set(loras), "앞 판과 LoRA 자리가 다르다"
        for k, m in loras.items():
            m.A.copy_(prev[f"{k}.A"]), m.B.copy_(prev[f"{k}.B"])
        prev = load_file(str(Path(args.init) / "adapters.safetensors"))
        for k in ("A", "B", "g"):
            getattr(user_ad, k).copy_(prev[f"user.{k}"])
        turn_bias.copy_(prev["turn.bias"])
        user_mean = prev["user.mean"].cuda()
        if ear and "ear.p1.weight" in prev:
            ear.load_state_dict({k[4:]: v for k, v in prev.items() if k.startswith("ear.")})
    print(f"앞 판 {args.init} 에서 잇는다", flush=True)

S_ID = cfg.semantic_start_token_id
OPEN_IDS = [i for part in ("<|im_end|>\n", "<|im_start|>user\n", "<|speaker:0|>") for i in tok.encode(part).ids]


def completion_logp(sample, a: int, f: int, completions: list[list[int]]) -> torch.Tensor:
    """원래 차례 자리(칸 f 의 바깥 글 뒤)에서 여는 틀 다음 대답마다 말 토큰과 끝 표시의 로그 확률 합 — 듣기처럼 글 어휘 안에서.
    대답들은 한 묶음으로(뒤를 0 으로 채움 — 앞만 보는 어텐션이라 채운 줄은 앞 줄에 안 닿는다)."""
    seq, kind, _, self_at, decide, ear_tok = interleave(sample, a, f + 1, True)
    cut = int(decide[f - a])
    pre = torch.zeros((P, W), dtype=torch.long)
    pre[:, 0] = prefix_ids
    rows = torch.cat((pre, seq[:cut])).cuda()
    emb = embed_rows(rows).float()
    fill_ear(emb, sample, torch.nonzero(kind[:cut] == EAR).flatten(), ear_tok)
    own = self_at < cut
    user_rows = rows_of(sample["user"][:, a: f + 1])[own].cuda()
    emb[(self_at[own] + P).cuda()] += user_ad(embed_rows(user_rows) - user_mean)
    start = len(rows) + len(OPEN_IDS)
    seqs = []
    for ids in completions:
        tail = torch.zeros((len(OPEN_IDS) + len(ids) + 1, W), dtype=torch.long, device="cuda")
        tail[:, 0] = torch.tensor(OPEN_IDS + ids + [TURN_ID])
        seqs.append(torch.cat((emb, embed_rows(tail).float())))
    L = max(map(len, seqs))
    hidden = backbone(inputs_embeds=torch.stack([F.pad(x, (0, 0, 0, L - len(x))) for x in seqs]).to(torch.bfloat16))
    out = []
    for i, ids in enumerate(completions):
        target = torch.tensor(ids + [TURN_ID], device="cuda")
        logits = backbone.compute_logits(hidden[i, start - 1: start - 1 + len(target)]).float()
        logits[:, TURN_ID] += turn_bias
        out.append(logits[:, :S_ID].log_softmax(-1).gather(1, target[:, None]).sum())
    return torch.stack(out)


pairs = []
if args.prefs:
    by_name = {d["name"]: d for d in train}
    for r in json.loads(Path(args.prefs).read_text()):
        verdicts = [j.get("verdict") for j in r["judged"]]
        good = [ids for ids, v in zip(r["sample_ids"], verdicts) if v == "good"]
        bad = [ids for ids, v in zip(r["sample_ids"], verdicts) if v == "bad"]
        if good and bad and r["call"] in by_name:
            pairs.append({"sample": by_name[r["call"]], "a": r["start"], "f": r["frame"], "good": good, "bad": bad})
    # 기준(앞 판)의 로그 확률 — 학습 전에 한 번
    with torch.no_grad():
        for q in pairs:
            ref = completion_logp(q["sample"], q["a"], q["f"], q["good"] + q["bad"]).tolist()
            q["ref_good"], q["ref_bad"] = ref[: len(q["good"])], ref[len(q["good"]):]
    print(f"DPO 짝 차례 {len(pairs)} (좋음 {sum(len(q['good']) for q in pairs)} · 나쁨 {sum(len(q['bad']) for q in pairs)})", flush=True)


def pref_loss(rng: random.Random):
    q = pairs[rng.randrange(len(pairs))]
    g, b = rng.randrange(len(q["good"])), rng.randrange(len(q["bad"]))
    lp = completion_logp(q["sample"], q["a"], q["f"], [q["good"][g], q["bad"][b]])
    margin = args.pref_beta * ((lp[0] - q["ref_good"][g]) - (lp[1] - q["ref_bad"][b]))
    return -F.logsigmoid(margin), {"dpo": -F.logsigmoid(margin).item(), "dpo_margin": margin.item()}

steps_per_epoch = max(1, sum(math.ceil(d["self"].shape[1] / args.window) for d in train))
total = args.steps or steps_per_epoch * args.epochs
if args.align:
    assert ear, "귀 맞추기는 --ear 가 있어야 한다"
    for q in params:
        q.requires_grad_(False)
    params = [*ear.parameters()] + (lora_params if args.align_lora else [])
    for q in params:
        q.requires_grad_(True)
    opt = torch.optim.AdamW([{"params": [*ear.parameters()], "lr": args.ear_lr}] + ([{"params": lora_params, "lr": args.lr}] if args.align_lora else []),
                            betas=(0.9, 0.99), weight_decay=0.0)
else:
    opt = torch.optim.AdamW([{"params": lora_params, "lr": args.lr}, {"params": [*user_ad.parameters()], "lr": args.user_lr},
                             {"params": [turn_bias], "lr": 1e-2}] + ([{"params": [*ear.parameters()], "lr": args.ear_lr}] if ear else []),
                            betas=(0.9, 0.99), weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))


def evaluate():
    if args.align:
        rng = random.Random(0)
        with torch.no_grad():
            r = [align_loss(d, *window(d, rng))[1] for d in evals]
        return {f"eval_{k}": round(float(np.nanmean([x[k] for x in r])), 4) for k in ("hear", "hear_acc")}
    ev = {}
    for heard, mute, tag in ((True, False, "eval_"), (False, False, "eval_noheard_")) + (((True, True, "eval_mute_"),) if args.user_mute else ()):
        rng = random.Random(0)
        with torch.no_grad():
            r = [loss_fn(d, *window(d, rng), heard, False, mute)[1] for d in evals]
        ev.update({f"{tag}{k}": round(float(np.nanmean([x[k] for x in r])), 4) for k in r[0] if k != "rows"})
    return ev


def save(to: Path = out, merged: bool = True):
    to.mkdir(exist_ok=True)
    if merged:
        save_file({k: m.merged().contiguous().cpu() for k, m in loras.items()}, str(to / "merged.safetensors"))
    save_file({f"{k}.{ab}": getattr(m, ab).detach().float().contiguous().cpu() for k, m in loras.items() for ab in ("A", "B")},
              str(to / "lora.safetensors"))
    save_file({**{f"user.{k}": getattr(user_ad, k).detach().cpu() for k in ("A", "B", "g")}, "user.mean": user_mean.cpu(),
               "turn.bias": turn_bias.detach().cpu(),
               **({f"ear.{k}": v.detach().cpu() for k, v in ear.state_dict().items()} if ear else {})},
              str(to / "adapters.safetensors"))


log = open(out / "train.log", "a")
ev = evaluate()
print("eval before:", ev, flush=True)
log.write(json.dumps({"step": 0, **ev}) + "\n")
rng = random.Random(0)
step = 0
while step < total:
    rng.shuffle(train)
    for d in train:
        t = time.time()
        mix = rng.random() < args.hear_sample
        mute = rng.random() < args.user_mute
        # 사람 소리를 뺀 창은 글이 유일한 귀라 글을 빼지 않는다
        loss, st = (align_loss(d, *window(d, rng), mix) if args.align
                    else loss_fn(d, *window(d, rng), mute or rng.random() >= args.heard_drop, mix, mute))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if pairs:
            del loss
            loss, more = pref_loss(rng)
            (args.pref_w * loss).backward()
            st.update(more)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(), sched.step()
        step += 1
        rec = {"step": step, **{k: round(v, 4) for k, v in st.items()}, "sec": round(time.time() - t, 2),
               "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1), "avail_gb": round(avail_gb(), 1),
               "g": round(user_ad.g.item(), 4), "turn_bias": round(turn_bias.item(), 3),
               **({"ear_w": round(ear.p2.weight.norm().item(), 3)} if ear else {})}
        log.write(json.dumps(rec) + "\n"), log.flush()
        if step % 5 == 0 or step == 1:
            print(rec, flush=True)
        if step % args.eval_every == 0 or step % steps_per_epoch == 0 or step == total:
            ev = evaluate()
            print(f"eval step {step}:", ev, flush=True)
            log.write(json.dumps({"step": step, **ev}) + "\n"), log.flush()
            if args.keep_evals:
                save(out / f"step-{step}", merged=False)
        if step % steps_per_epoch == 0 or step == total:
            # 바퀴마다 덮어써 둔다 — 몇 시간짜리가 끝에 죽어도 앞 바퀴 판이 남고, 첫 바퀴 판을 일찍 들어 볼 수 있다
            save()
            print(f"saved step {step}", flush=True)
        if step >= total:
            break

print("TRAIN-DONE", out, flush=True)
