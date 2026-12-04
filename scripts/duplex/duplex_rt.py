"""실시간 전이중 엔진 — 칸(0.046초)마다 사람 소리를 받아 나쵸 소리를 낸다(DGX Spark(GB10) 에서 실시간이 목표).

    FISH_SPEECH=… FISH_DRAMA3_FP8_EXPERTS=1 python duplex_rt.py CKPT NACHO RUN MIXGATE --sim CALL.wav [--seconds 40]
    FISH_SPEECH=… FISH_DRAMA3_FP8_EXPERTS=1 python duplex_rt.py CKPT NACHO RUN MIXGATE --serve [--port 8798 --cert C --key K]

--sim 은 통화를 칸마다 흘려 넣으며(사람 말 글은 대본의 어절 시각) 칸마다 걸린 시간을 잰다 — 소리 주고받기 없이 엔진만 본다.
--serve 는 폰 브라우저와 실시간으로 통화한다(rt_server.py 의 웹소켓 길). 사람 말 글은 바깥 받아쓰기(--ear, ear6)에서 온다.
엔진(무게·graph)은 한 번만 짓고 통화마다 두 기억만 비운다. 통화마다 소리(사람 · 나쵸 두 줄)와 사건을 --out/live 에 남긴다.
duplex_listen.converse 와 같은 줄 짜기(생각 패스·말 패스 두 기억, 문장마다 넣기, 끊기)를 실시간에 맞게 고쳤다.
- 빠른 길(나쵸 목소리 서버 fastpath): bf16 행렬곱 FP8 + 출력층 자르기(말 패스만 — 생각 패스는 글도 써서 어휘 전체). 말 패스 한 걸음 54 → 33ms.
- 말 패스 한 걸음은 fish-speech Drama3DecodeGraphs(lm_head → 타워 → 본체 한 줄 CUDA graph) — 나쵸 목소리 서버와 같다.
- 생각 패스는 본체가 무게 읽기에 묶여(1줄 41ms · 8줄 59ms) 소리 줄을 --chunk 칸씩 묶어 넣는다. 말 열기는 묶음 끝에서
  묶음 안 칸마다의 확률을 합쳐(1 − ∏(1 − p)) 한 번 뽑는다.
- 속말 덩이는 한 번에 다 쓰지 않는다 — 글 한 토큰(CUDA graph 30ms)을 칸마다 남는 시간(time bank)만큼 쓰고, 문장이 끝날 때마다
  말 패스에 넘긴다. 덩이를 쓰는 동안 들어온 칸은 모아 두었다가 덩이를 닫은 뒤 넣는다(학습 줄에서도 덩이 뒤 칸들이 덩이 다음에 온다).
"""
import argparse
import importlib
import io
import json
import os
import queue
import random
import re
import secrets
import sys
import threading
import time
import urllib.parse
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("ckpt"), p.add_argument("nacho"), p.add_argument("run"), p.add_argument("mixgate")
p.add_argument("--sim", default="", help="모의로 흘려 넣을 통화 wav(옆에 같은 이름 .json 대본)")
p.add_argument("--seconds", type=float, default=40)
p.add_argument("--user-ctx", default="0",
               help="모의에서 사람 소리를 실시간처럼 앞 N칸만 보고 코덱으로 바꾼다(0 = 통째로, 쉼표로 여러 판). "
                    "코덱 인코더 끝 트랜스포머가 앞을 길게 봐 잘라 바꾸면 의미 코드가 달라진다")
p.add_argument("--chunk", type=int, default=8)
p.add_argument("--nudge", type=float, default=0.15,
               help="사람 말 뒤 이만큼(초) 조용한데 대답을 안 열었으면 연다(0 = 끔). 모델은 말이 끝난 한 묶음에서만 열고, 그때 안 열면 끝내 "
                    "대답하지 않는다. 사람 소리 없이 글만 받는 통화에선 모델이 말 끝을 알 단서가 없어(소리가 늘 침묵) 열 번에 한 번 "
                    "대답을 안 했다(duplex-33 글 시험 34개 중 3~4개) — 말 끝은 엔진이 소리 크기·글 도착으로 잡고(hold) 그 뒤 바로 연다")
p.add_argument("--nudge-floor", type=float, default=0.0,
               help="재촉으로 열려면 마지막 글 뒤 말 열 확률이 한 번은 이만큼 넘었어야 한다(0 = 글이 새로 왔고 조용하면 늘 연다). "
                    "duplex-21 은 확률 0.00 에 억지로 열면 들은 말을 되받아 읊어(「너 누구야?」→「누구야? 누구야?」) 0.02 로 막았는데, "
                    "글 꼴을 맞춘 duplex-30 부터는 억지로 열어도 제대로 답한다(글 시험 36개 중 되읊기 0)")
p.add_argument("--out", default=str(Path.home() / "duplex-test/rt"))
p.add_argument("--serve", action="store_true")
p.add_argument("--port", type=int, default=8798)
p.add_argument("--cert", default="")
p.add_argument("--key", default="")
p.add_argument("--test-wav", default="", help="?src=test.wav 로 흘려 넣을 시험 소리(사람 없이 길을 볼 때)")
p.add_argument("--ear", default="http://127.0.0.1:8025", help="바깥 받아쓰기 — http 면 ear6 asr_server(말 단위), ws 면 바깥 흘림 받아쓰기 서버")
p.add_argument("--stream-ear", default="ws://127.0.0.1:8027/stream", help="주소에 ?ear=stream 을 붙인 통화가 쓰는 귀(어절이 닫히면 보냄)")
p.add_argument("--piece-ear", default="ws://127.0.0.1:8028/stream",
               help="?ear=piece 의 귀 — 새 글자가 나오는 걸음마다 바로 보내 어절 끝 → 도착이 중앙 0.49 → 0.34초(강제 정렬로 잼). "
                    "귀를 안 고른 통화(?ear=rich)는 같은 줄기에서 큰 귀 글(enrich)만 읽는다")
p.add_argument("--chat", default="", help="글로 하는 통화(폴더) — 소리·받아쓰기 없이 글을 사람 말로 넣어 대답 글을 본다(chat())")
p.add_argument("--system", default="", help="--chat 의 시스템 프롬프트 글 파일(비우면 기본 한 줄)")
p.add_argument("--token", default="", help="주소 표(다시 띄워도 같은 주소를 쓰려고). 비우면 새로 뽑는다")
p.add_argument("--host", default="127.0.0.1", help="폰에 알려 줄 이 기계 주소")
p.add_argument("--qwen", default="", help="생각 쪽을 Qwen 으로(1단계) — train_think.py 의 RUN_DIR. 생각 쪽은 글(틱 줄)만 듣고 쓰고, "
                                         "말 패스(drama-3 나쵸)에는 대답 글만 건넨다. 사람 소리는 생각 쪽에 안 들어간다")
p.add_argument("--qwen-step", type=int, default=0, help="--qwen 의 중간 판(step-N). 0 이면 끝 판")
p.add_argument("--talk-history", action="store_true",
               help="말 패스에 상대 차례(받아쓴 글 + 그 소리 줄)를 drama-3 본디 이력 꼴로 넣는다 — 나쵸 억양이 상대 말투를 보고 나온다. "
                    "끄면 말 패스는 제 문장만 본다(상대가 화를 내도 같은 억양)")
p.add_argument("--talk-prune", default="",
               help="말하기 쪽 전문가를 줄인다(2단계) — train_talk_prune.py 의 RUN_DIR(되살리기 LoRA + 남긴 수·순서). "
                    "--qwen 과 같이만 쓴다: 생각 패스가 같은 본체를 쓰는 옛 엔진에서는 생각 쪽 전문가까지 잘린다")
p.add_argument("--qwen-tags", action="store_true",
               help="--qwen 이 대답 앞에 연기 지시([미안해하며 조심스럽게] 등)를 붙이게 한다 — 말 패스가 그 말투로 읽는다")
p.add_argument("--quiet-codes", default="", help="말 패스가 쉴 때 내는 조용한 토큰 표(quiet_codes.py 가 만든 json) — 주면 긴 쉼을 끊는다(--lull)")
p.add_argument("--lull", type=float, default=0.8,
               help="말 패스가 문장 안에서 이만큼(초) 쉬면 조용한 토큰을 잠깐 못 고르게 막아 다음 말을 잇게 한다(--quiet-codes 가 있을 때)")
p.add_argument("--stall", type=float, default=2.5,
               help="그래도 문장을 읽다 이만큼(초) 조용하면 침묵에 갇힌 것으로 보고 그 문장을 다시 읽힌다. 0 이면 안 본다")
p.add_argument("--qwen-tools", action="store_true", help="--qwen 에 학습에 없던 도구(끊기·번호 누르기) 설명을 얹는다")
p.add_argument("--bind", default="0.0.0.0", help="서버를 묶을 주소 — B300 은 127.0.0.1(노드 밖에 안 보이게 하고 ssh -L 로 끌어다 쓴다)")
a = p.parse_args()

sys.path.insert(0, str(Path(__file__).parent))
sys.argv = ["duplex_listen.py", a.ckpt, a.nacho, a.run, a.out, "-", "--start-sample", "--think-extra", a.mixgate]
import duplex_listen as L  # noqa: E402  (무게를 올린다)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import soxr  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.generate import (  # noqa: E402
    Drama3DecodeGraphs, build_drama3_prompt, ensure_drama3_caches)

from build_duplex import SPEAKER  # noqa: E402
import rt_ears  # noqa: E402
import rt_tools  # noqa: E402
from rt_ears import RATE as EAR_RATE  # noqa: E402

# 빠른 길(FP8·출력층 자르기)은 나쵸 목소리 서버의 것을 쓴다 — B300 에선 굽기 일꾼과 같은 자리(FASTPATH_DIR)
sys.path.insert(0, os.environ.get("FASTPATH_DIR", str(Path.home() / "nachovoice/ft/serve")))
import fastpath  # noqa: E402

model, backbone, tower, tok, cfg = L.model, L.backbone, L.tower, L.tok, L.cfg
CAP = 4096
S, EOS = cfg.semantic_start_token_id, cfg.eos_token_id
FRAME_MS = 1000 / L.FPS
H = cfg.text.hidden_size
USER_SPK = tok.token_to_id(SPEAKER["user"])
NUDGE_FLOOR = a.nudge_floor
# 끼어든 소리에 멈춘 뒤 사람 말 글이 안 오면(기침·잡음) 이만큼 조용해진 다음에야 다시 열 수 있다
RESUME = 2.0
# 사람 소리가 이만큼(초) 끊겨야 말을 연다. 다만 받아쓰기 글이 STALE 초 동안 새로 안 오면 소리가 이어져도(음악·소음) 연다.
# 0.3 초였을 땐 문장 사이 숨에 열었다(「또 다른 방법도 있어? / 세 가지쯤 …」의 물음표 뒤에 「네, 또 있어요.」)
QUIET, STALE = 0.5, 2.5
# 받아쓰기 글은 말보다 0.3~0.5초 늦게 온다 — 마지막 조각 뒤 이만큼은 더 오는지 본다. 안 기다리면 같은 말의 뒷조각이
# 「새로 들은 말」이 돼 같은 대답을 한 번 더 했다(「잠깐만.」에 열고 0.7초 뒤 온 「잠깐만.」에 또 「네, 기다려요.」)
SETTLE = 0.35
# 낱말 모드 귀(:8027)는 말이 끝난 뒤에도 마지막 두세 낱말이 0.6~0.7초 간격으로 늦게 온다(낱말이 닫혀야 내보낸다) —
# 0.35초만 보고 열면 마지막 낱말 전에 대답했다(「치과가 몇」에 「네, 언제였죠?」, 뒤이어 온 「시였지?」에 한 번 더 대답)
SETTLE_WORD = 0.7
# 조각 모드 귀(:8028)는 글자가 0.16초 걸음마다 오고 귀 쪽(StreamEar)이 0.2초 조용하면 낱말을 닫는다 — 닫힌 뒤 이만큼만 더 본다
SETTLE_PIECE = 0.2
# 마지막으로 들은 글이 문장 끝(. ? !)이면 이만큼만 기다린다 — 대답까지의 시간은 받아쓰기 늦음 뒤의 이 기다림이 정한다.
# 그때는 사람 소리가 끊긴 뒤 기다리는 시간도 QUIET 대신 QUIET_DONE 만 본다(귀가 말이 끝났다고 보고 문장을 닫아 준 뒤다) —
# 0.15·0.5 였을 때보다 대답이 0.15초쯤 이르고, 문장 사이에 숨을 쉬는 말(「…피곤해. 기운 차리는…」)에도 도중에 열지 않았다
SETTLE_DONE, QUIET_DONE = 0.05, 0.25
# 말 패스는 들리는 것보다 이만큼(칸) 앞서 만든다. 만든 줄은 바로 풀어 보내고 생각 패스에는 들릴 때 넣는다.
# 앞선 몫이 LEAD_OK 칸 넘게 쌓여 있으면 그 칸은 말 패스를 쉬고 다음 문장 글을 쓴다 — GB10 은 두 패스를 한 칸에 다 못 돌려,
# 글 쓰기가 밀리면 문장 사이가 0.6~3초 비었고 첫 소리도 8칸을 모으느라 0.5초 늦었다(2026-12-01 통화 재기)
LEAD, LEAD_OK = 8, 4
# 나쵸가 말하는 동안은 생각 패스에 이만큼(칸)씩 모아서 넣는다. 4칸마다 넣으면 그 한 번(DGX Spark 59ms, B300 151ms — graph 가 아닌 본체 한 번)이
# 말 걸음 넷(DGX Spark 126ms)과 합쳐 4칸의 한도 186ms 를 꽉 채워, 다음 문장 글을 쓸 틈이 없어 나쵸 소리가 통화마다 16~49번 바닥났다.
# 말하는 동안엔 말 열기를 급히 볼 일이 없다 — 끼어들기는 소리 크기(Vad)로 잡고, 멈추면 밀린 칸을 바로 넣는다.
TALK_CHUNK = 16
# 그것도 앞선 몫이 넉넉할 때만 넣는다(한 번에 0.1초라 앞선 몫이 없으면 그대로 재생이 바닥난다) — 다만 이만큼(칸) 밀리면 그냥 넣는다.
# 둘째 문장 글을 다 쓴 직후가 그 자리였다: 쓰는 동안 밀린 25칸을 닫자마자 넣어, 통화마다 서너 번 그 0.25초 뒤에 바닥났다
PEND_MAX = 96
# 칸 사이에 남는 시간(DGX Spark 에서 말하는 칸마다 13ms 쯤)을 모아 말 패스를 한 걸음 앞서 돌린다 — 모을 수 있는 몫의 상한(ms).
# 걸음 하나가 31ms 라 제때 도는 칸에서는 한 칸에 한 줄밖에 못 만들어 앞선 몫이 쌓이지 않았고, 밀린 뒤에야 따라잡느라
# 문장이 넘어갈 때·밀린 칸을 넣을 때마다 브라우저가 쌓아 둔 0.2초가 바닥났다. 크게 잡으면 긴 침묵 뒤에 몰아 써 사람 말을 그만큼 늦게 듣는다
REST_MAX = 70.0
# 나쵸가 말하는 동안 말 걸음 밖의 일(다음 문장 글·밀린 칸 넣기)은 보낸 소리가 벽시계보다 이만큼(초) 앞서 있을 때만 한다.
# 앞선 몫(lead)은 서버 칸 시계로 센 것이라, 칸이 밀리면(말 걸음 32ms + 글 토큰 30ms + 소리 풀기 > 칸 46ms) 앞선 몫이 그대로여도
# 브라우저에 가는 소리는 실시간의 0.9배였다 — 둘째 문장 글을 쓰는 1.5초 동안 재생기가 쌓아 둔 0.2초가 문장 한가운데서 바닥났다
# (망 없이 잰 통화마다 두세 번). 글이 늦어지는 만큼은 문장 사이 쉼이 된다(0.2~0.5초).
# 0.1 로는 다음 문장을 넣는 한 번(0.13~0.16초)에 다시 바닥났다 — 그 한 번을 덮을 만큼은 앞서 있어야 한다
SLACK, SLACK_INGEST = 0.25, 0.3
VAD_MIN = 0.004
# 끼어들기: 귀가 낱말을 모으는 중이고 사람 소리가 SURE 초 쌓였으면 글이 굳기 전에 멈추고, 글이 끝내 안 와도 HARD 초 이어지면 멈춘다(귀가 죽었을 때)
SURE, HARD = 0.7, 3.0


class Vad:
    """칸 크기(RMS)로 사람 소리를 가린다 — 문턱을 통화마다 맞춘다. 고정 문턱 0.02 는 합성 소리(말소리 칸 중앙 0.06~0.25)에 맞춘 값이라
    실제 마이크(중앙 0.012)에선 말소리 칸의 40%만 넘었다 — 끼어들기가 안 걸리고, 말하는 도중을 침묵으로 봐 재촉이 열렸다."""

    def __init__(self):
        self.floor = self.level = 0.0

    def __call__(self, seg: np.ndarray, speaking: bool) -> bool:
        r = float(np.sqrt(np.mean(seg * seg)))
        quiet = max(VAD_MIN, 4 * self.floor)
        if r < quiet:
            self.floor += 0.05 * (r - self.floor)
            return False
        if not speaking:
            self.level += 0.1 * (r - self.level) if self.level else r
            return True
        # 나쵸가 말하는 동안은 스피커 되울림을 사람 말로 치지 않게, 이 통화에서 들은 말소리 크기의 0.3배는 넘어야 한다
        return r > max(quiet, 0.3 * (self.level or 2 * L.BARGE_RMS))


class Head(nn.Module):
    """말 패스는 끝 표시 + 소리 토큰 줄만 곱하고(fastpath), 생각 패스는 글도 써야 해 어휘 전체를 곱한다."""

    def __init__(self, full: nn.Linear, sliced: nn.Module):
        super().__init__()
        self.full, self.sliced = full, sliced
        # 말 패스가 못 고르게 막을 토큰에 큰 음수를 넣는 자리 — 말 걸음 graph 가 이 더하기까지 잡아, 값만 고쳐 쓰면 다음 칸부터 먹는다
        self.register_buffer("ban", torch.zeros(full.out_features, device=full.weight.device, dtype=full.weight.dtype))

    @property
    def weight(self):
        # backbone.compute_logits 가 lm_head.weight.device 만 본다
        return self.full.weight

    def forward(self, h):
        return self.full(h) if L.Think.on else self.sliced(h) + self.ban


@torch.no_grad()
def heal_talker(run: Path, step: int = 0) -> dict:
    """줄인 말하기 쪽을 되살린 LoRA(train_talk_prune.py)를 말 패스 무게에 합치고 그 판의 prune.json(남긴 수·순서 파일)을 돌려준다.
    빠른 길(FP8)로 바꾸기 전에 불러야 한다. 생각 패스 무게를 따로 쥔 자리(duplex_listen.Think)면 그 안의 나쵸판 무게에 합친다."""
    got = L.load_file(str((run / f"step-{step}" if step else run) / "lora.safetensors"))
    for key in sorted({k.rsplit(".", 1)[0] for k in got}):
        parent, attr = L.backbone_name(key).removesuffix(".weight").rsplit(".", 1)
        lin = getattr(backbone.get_submodule(parent), attr)
        lin = getattr(lin, "base", lin)
        lin.weight.data = (lin.weight.float() + got[f"{key}.B"].cuda() @ got[f"{key}.A"].cuda()).to(lin.weight.dtype)
    healed = json.loads((run / "prune.json").read_text())
    # 순서 파일은 학습한 기계의 작업 폴더 기준으로 적혀 있다 — 판 폴더에 같이 둔 것(usage.pt)이 있으면 그걸 쓴다
    if (run / "usage.pt").exists():
        healed["order"] = str(run / "usage.pt")
    return healed


@torch.no_grad()
def make_fast() -> None:
    assert not a.talk_prune or a.qwen, "--talk-prune 은 --qwen 과 같이만 쓴다"
    healed = heal_talker(Path(a.talk_prune)) if a.talk_prune else None
    full = backbone.lm_head
    fastpath.apply(model)
    backbone.lm_head = Head(full, backbone.lm_head)
    for m in L.thinks:
        if a.qwen:
            # 생각 쪽이 Qwen 이면 drama-3 의 생각 무게는 안 쓴다 — 쥐고 있으면 그만큼 메모리만 든다
            m.W = None
            continue
        lin = nn.Linear(m.W.shape[1], m.W.shape[0], bias=False, device="cuda", dtype=m.W.dtype)
        lin.weight.data = m.W
        m.W = fastpath.FP8Linear(lin)
    if healed:
        cut = fastpath.prune_experts([layer.mlp for layer in backbone.model.layers], torch.load(healed["order"])["order"], healed["keep"])
        print(f"말하기 쪽 전문가 {cut['experts']}개 · {cut['gb'][0]} → {cut['gb'][1]}GB", flush=True)
    torch.cuda.empty_cache()


class Caches:
    """본체 기억(캐시) 한 벌 — 두 패스가 무게는 같이 쓰고 기억은 따로 쥔다."""

    def __init__(self):
        self.t = [(m, k, getattr(m, k)) for m in backbone.modules() for k in L.CACHE_ATTRS if isinstance(getattr(m, k, None), torch.Tensor)]

    def use(self):
        for m, k, t in self.t:
            setattr(m, k, t)

    def clear(self):
        # graph 를 잡으며 돌린 걸음이 선형 어텐션 상태를 더럽힌다 — 첫 줄을 넣기 전에 비운다
        for m, k, t in self.t:
            if k in ("conv_state", "recurrent_state"):
                t.zero_()


class ThinkStep:
    """생각 패스 글 한 토큰 — 본체 한 줄 + 어휘 전체 lm_head 를 KV 길이 칸마다 CUDA graph 로."""

    BUCKETS = (1024, 2048, CAP)

    def __init__(self):
        self.emb = torch.zeros((1, 1, H), dtype=torch.bfloat16, device="cuda")
        self.pos = torch.zeros(1, dtype=torch.long, device="cuda")
        self.graphs, self.out = {}, {}
        L.Think.on = True
        for kv in self.BUCKETS:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self.body(kv)
            torch.cuda.current_stream().wait_stream(stream)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self.body(kv)
            self.graphs[kv] = g
        L.Think.on = False

    def body(self, kv: int) -> None:
        h = backbone(inputs_embeds=self.emb, input_pos=self.pos, static_kv_len=kv)[0]
        self.out[kv] = backbone.compute_logits(h[-1:])

    def __call__(self, emb: torch.Tensor, pos: int) -> torch.Tensor:
        kv = next(b for b in self.BUCKETS if b >= pos + 2)
        self.emb.copy_(emb.view(1, 1, H))
        self.pos.fill_(pos)
        self.graphs[kv].replay()
        return self.out[kv].float()


class Thinker:
    def __init__(self, caches: Caches):
        self.caches, self.step = caches, ThinkStep()
        self.reset()

    def reset(self) -> None:
        self.caches.clear()
        self.pos, self.last = 0, None

    def run(self, emb: torch.Tensor) -> torch.Tensor:
        self.caches.use()
        L.Think.on = True
        h = backbone(inputs_embeds=emb.to(torch.bfloat16)[None], input_pos=L.POSITIONS[self.pos: self.pos + len(emb)])[0]
        L.Think.on = False
        self.pos += len(emb)
        self.last = h[-1:]
        return h

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        L.Think.on = True
        lg = backbone.compute_logits(h).float()
        L.Think.on = False
        lg[:, L.TURN_ID] += L.turn_bias
        return lg

    def token(self, tid: int) -> torch.Tensor:
        lg = self.step(L.embed_rows(L.text_rows([tid])), self.pos)
        self.pos += 1
        lg = lg.clone()
        lg[:, L.TURN_ID] += L.turn_bias
        return lg


class Talker:
    """말 패스 — 문장 대기열을 차례로 읽는다. 걸음은 graph, 문장을 넣는 것만 그냥 본체(+타워 prefill)로."""

    # 조용하다고 보는 크기(−35dB) — 갇힌 자리는 −70dB 침묵이거나 −40dB 대의 웅얼거림이고, 말소리는 칸마다 −30dB 위다
    HUSH = 10 ** (-35 / 20)

    # 긴 쉼을 끊을 때 조용한 토큰을 막아 두는 칸 수 — 다음 낱말에 들어설 만큼만
    PUSH = 6
    # 갇혔는지 볼 때 한 번에 푸는 칸 수(앞 4칸은 맥락 없이 풀려 버린다)와 보는 간격
    LOOK, EVERY = 12, 8

    def __init__(self, caches: Caches, graphs: Drama3DecodeGraphs, stall: int = 0, lull: int = 0, quiet: tuple[int, ...] = ()):
        self.caches, self.graphs, self.stall = caches, graphs, stall
        self.lull_at, self.quiet, self.banned = lull if quiet else 0, frozenset(quiet), False
        self.quiet_ids = torch.tensor([S + c for c in quiet], dtype=torch.long, device="cuda")
        # 소리 토큰 점수에 얹는 기울기(talk_prune 의 --boost 가 걸음마다 채운다) — 조용한 토큰을 막았다 풀 때 이 값으로 되돌린다
        self.lean = torch.zeros_like(backbone.lm_head.ban)
        self.reset()

    def reset(self) -> None:
        self.caches.clear()
        self.last, self.hidden, self.started, self.active, self.queue = -1, None, False, False, []
        # 아직 줄에 안 넣은 상대 차례들(글, 소리 줄 [칸, W]) — 다음 문장을 읽을 때 그 앞에 넣는다
        self.heard: list[tuple[str, torch.Tensor]] = []
        self.recent = L.SILENT.repeat(4, 1)
        self.read_ms: list[float] = []
        # 지금 읽는 문장 · 그 문장을 다시 읽힌 횟수 · 그 문장에서 나온 줄 · 갇힌 기록(다시 읽힌 횟수, 문장) · 긴 쉼을 끊은 횟수
        self.sentence, self.tries, self.said = "", 0, []
        self.stalls: list[tuple[int, str]] = []
        self.pushes = 0
        self.rest()

    def rest(self) -> None:
        """쉼 세기를 처음으로 — 문장이 바뀔 때마다."""
        self.lull, self.ban_left, self.dead, self.calm = 0, 0, 0, 0
        self.ban(False)

    def ban(self, on: bool) -> None:
        if on != self.banned:
            self.banned = on
            self.lay()

    def lay(self) -> None:
        backbone.lm_head.ban.copy_(self.lean)
        if self.banned:
            backbone.lm_head.ban[self.quiet_ids] = -1e4

    def feed(self, rows: torch.Tensor) -> None:
        self.caches.use()
        n, first = len(rows), self.last + 1
        h = backbone(inputs_embeds=L.embed_rows(rows)[None], input_pos=L.POSITIONS[first: first + n])[0]
        # 타워는 앞 줄 숨은 상태·앞 줄 → 이 줄 짝으로 시간축 기억을 채운다(duplex_listen.Talker.feed 와 같다)
        if first == 0:
            tower.prefill(h[:-1], L.POSITIONS[: n - 1], rows[:-1], rows[1:])
        else:
            tower.prefill(torch.cat((self.hidden, h[:-1])), L.POSITIONS[first - 1: first - 1 + n], torch.cat((self.recent[-1:], rows[:-1])), rows)
        self.last, self.hidden = first + n - 1, h[-1:]
        self.recent = torch.cat((self.recent, rows))[-64:]

    def read(self, sentence: str, tries: int = 0) -> None:
        t0 = time.perf_counter()
        self.sentence, self.tries, self.said = sentence, tries, []
        self.rest()
        heard, self.heard = self.heard, []
        if not self.started:
            rows = build_drama3_prompt(sentence, tok, cfg, history=[(f"{SPEAKER['user']} {said}", r[:, 1:].T) for said, r in heard]).cuda()
        else:
            rows = torch.cat([part for said, r in heard for part in (L.text_rows(L.turn_burst(tok, said, "user")), r)]
                             + [L.text_rows(L.turn_burst(tok, sentence))])
        self.started = True
        self.feed(rows)
        self.graphs.start(self.hidden, self.last, self.recent, L.args.temperature, L.args.top_k, L.args.top_p)
        self.active = True
        torch.cuda.synchronize()
        self.read_ms.append(1000 * (time.perf_counter() - t0))

    def aloud(self, text: str, history=(), limit: int = 700) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """글 하나를 처음부터 끝까지 읽는다(시험용 — 통화 줄을 비우고 시작한다). 넣은 줄 [P, W] 과 나온 소리 줄들([1, W]).
        history 는 앞 차례들(글, 코드 [코드북, 칸]) — drama-3 본디 이력 꼴로 앞에 놓인다."""
        self.reset()
        prompt = build_drama3_prompt(text, tok, cfg, history=list(history)).cuda()
        self.started = True
        self.feed(prompt)
        self.graphs.start(self.hidden, self.last, self.recent, L.args.temperature, L.args.top_k, L.args.top_p)
        self.active = True
        rows = []
        for _ in range(limit):
            row = self.step()
            if row is None:
                break
            rows.append(row)
        self.active = False
        return prompt, rows

    def push(self, sentence: str) -> None:
        self.queue.append(sentence)
        if not self.active:
            self.read(self.queue.pop(0))

    def stop(self) -> None:
        self.queue.clear()
        self.active = False

    def hushed(self) -> bool:
        """방금 나온 EVERY 칸이 다 조용한가 — 조용한 줄은 토큰이 200가지 넘게 흩어져 있고 웅얼거림은 표에도 없어, 그 칸들을 풀어 크기를 본다."""
        x = audio_of([row[0, 1:] for row in self.said[-self.LOOK:]])
        tail = x[len(x) - self.EVERY * L.codec.frame_length:].reshape(self.EVERY, -1)
        return float(np.sqrt(np.mean(tail ** 2, 1)).max()) < self.HUSH

    def step(self) -> torch.Tensor | None:
        """한 칸 — 소리 줄 [1, W](말할 때) 또는 None(쉴 때)."""
        if not self.active:
            return None
        self.caches.use()
        sampled, main = self.graphs.step(self.last)
        self.last += 1
        self.hidden = self.graphs.hidden.clone()
        self.recent = torch.cat((self.recent, sampled))[-64:]
        if main == EOS or main < S:
            self.active = False
            if self.queue:
                self.read(self.queue.pop(0))
            return None
        calm = main - S in self.quiet
        self.calm += calm
        if self.lull_at:
            # 문장 안에서 쉬다가(「지금은」「네,」 뒤) 그대로 침묵에 갇히거나 몇 초 뒤에야 돌아오는 일이 있다.
            # 쉼이 길어지면 조용한 토큰을 PUSH 칸 막는다: 할 말이 남았으면 다음 말을, 다 했으면 끝(EOS)을 고른다.
            # 240문장을 통화 꼴로 읽혀(「미안해하며」) 1.1초 넘는 침묵이 낀 글 22 → 4, 끝내 안 돌아온 침묵 5 → 0, 글자 오류율 0.055 → 0.039.
            # 표가 조용한 칸의 89%만 덮어, 한 칸 빗나갔다고 처음부터 세지 않는다
            self.lull = self.lull + 1 if calm else max(0, self.lull - 3)
            if self.lull >= self.lull_at:
                self.lull, self.ban_left, self.pushes = 0, self.PUSH, self.pushes + 1
            self.ban(self.ban_left > 0)
            self.ban_left = max(0, self.ban_left - 1)
        self.said.append(sampled)
        if self.stall and self.sentence and len(self.said) >= self.LOOK and len(self.said) % self.EVERY == 0:
            # 풀어 보는 값(14ms)이 말 걸음(24ms)에 얹히면 보낸 소리의 여유가 깎인다 — 표가 있으면 조용한 토큰이 절반 넘게 나온 묶음만 푼다
            self.dead = self.dead + self.EVERY if (not self.quiet or 2 * self.calm >= self.EVERY) and self.hushed() else 0
            self.calm = 0
        if self.stall and self.dead >= self.stall:
            # 쉼 끊기로도 안 풀린 침묵 — 그 문장을 처음부터 다시 읽힌다(어디까지 말했는지는 칸 수로 못 가린다: 쉬기 전 마디는 음절당
            # 3~8칸으로 들쭉날쭉하다). 문턱을 1.1초로 잡으면 스스로 돌아올 쉼까지 끊어 같은 말을 되풀이했다(글자 오류율 0.055 → 0.083).
            # 두 번째에는 연기 지시를 뗀다: 지시가 붙으면 세 배쯤 자주 갇힌다
            self.stalls.append((self.tries, self.sentence))
            self.active = False
            if self.tries < 2:
                self.read(self.sentence if self.tries == 0 else re.sub(r"^\s*\[[^\]]+\]\s*", "", self.sentence), self.tries + 1)
            elif self.queue:
                self.read(self.queue.pop(0))
            return None
        return sampled


class Engine:
    def __init__(self):
        L.Think.on = False
        ensure_drama3_caches(model, CAP)
        graphs = Drama3DecodeGraphs.for_model(model, CAP)
        assert graphs is not None, "말 패스 CUDA graph 를 못 잡았다"
        talker_caches = Caches()
        self.thinker = self.make_thinker()
        quiet = tuple(json.loads(Path(a.quiet_codes).read_text())["codes"]) if a.quiet_codes else ()
        self.talker = Talker(talker_caches, graphs, round(a.stall * L.FPS), round(a.lull * L.FPS), quiet)
        self.barge = round(L.args.barge * L.FPS)
        self.nudge = round(a.nudge * L.FPS)

    def make_thinker(self):
        backbone.setup_caches(max_batch_size=1, max_seq_len=CAP)
        return Thinker(Caches())

    def start_think(self, system: str) -> None:
        self.thinker.reset()
        self.thinker.run(L.embed_rows(L.text_rows(L.prefix_ids(system))).float())

    def think_len(self) -> int:
        return self.thinker.pos

    def reset(self, user_rows, system: str = "", chunk: int = 0, settle: float = SETTLE) -> None:
        """새 통화 — 무게·graph 는 두고 두 기억과 줄 위치만 처음으로. user_rows(k0, k1) → 칸 k0..k1 의 사람 소리 줄 [k1-k0, W]
        (실시간에선 생각 패스에 넣을 때 비로소 코덱으로 바꾼다 — 칸마다 바꾸면 그 몫이 칸 시간을 먹는다)."""
        self.user_rows = user_rows
        self.talker.reset()
        self.start_think(system)
        self.inbox: list[int] = []
        # 상대가 이번 차례에 한 말(받아쓴 글 토큰)과 그 소리가 시작된 칸 — 대답을 열 때 말 패스에 넘긴다(--talk-history)
        self.turn_ids: list[int] = []
        self.turn_k0 = -1
        self.pending: list[tuple[list[int], torch.Tensor, int]] = []
        self.writing, self.text, self.spoken_upto = False, [], 0
        self.bank, self.k, self.run_voiced, self.events = 0.0, 0, 0, []
        # 나쵸가 말하는 동안 사람 소리가 난 칸 수 — 조용한 칸마다 조금씩만 깎아, 말 사이 쉼(「잠깐만, 그거 말고」)에 처음부터 다시 세지 않는다
        self.overlap = 0.0
        self.p_log: list[tuple[int, float]] = []
        self.heard_k = self.opened_k = self.voiced_k = self.cut_k = self.final_k = self.text_k = -1
        self.p_since = 0.0
        self.held = False
        self.spoke_k = -9
        self.stalled = 0
        self.closing = False
        self.cost: dict[str, list[float]] = {"말 걸음": [], "생각 넣기": [], "글 토큰": []}
        self.lead: list[torch.Tensor] = []
        self.fresh: list[torch.Tensor] = []
        self.chunk = chunk or a.chunk
        self.settle = settle
        # 실시간 통화(LiveSession)만 칸마다 잰다 — 벽시계가 없는 글 통화·모의 통화는 늘 넉넉한 것으로 둔다
        self.slack = float("inf")

    def full(self) -> bool:
        return self.think_len() > CAP - 400 or self.talker.last > CAP - 400

    def frame(self, heard_ids: list[int], voiced: bool, words: bool = True, final: bool = False, pending: bool = False,
              cutting: bool = False) -> torch.Tensor | None:
        """칸 하나 — 이 칸의 사람 말 글을 받고, 이 칸에 들릴 나쵸 소리 줄(쉴 때 None)을 낸다. 새로 만든 줄은 self.fresh 에 쌓인다.
        words 는 그 글에 낱말이 있나 — 뒤늦게 따로 오는 문장부호 조각은 「새로 들은 말」로 치지 않는다(대답 뒤 온 「.」에 또 열었다).
        final 은 그 글이 문장 끝(. ? !)으로 끝나나. pending 은 귀가 아직 모으는 중인 낱말이 있나(rt_ears.StreamEar.active).
        cutting 은 귀가 모으는 중인 말이 맞장구가 아닌 말인가(rt_ears.RichEar.cutting)."""
        t0 = time.perf_counter()
        said = bool(heard_ids) and words
        if heard_ids and words:
            self.turn_ids += heard_ids
        if voiced and self.turn_k0 < 0:
            self.turn_k0 = self.k
        if self.inbox:
            # 도구 결과(<result>…</result>)는 사람 말 글처럼 이 칸의 바깥 글로 들어가고, 새로 들은 것으로 친다(그래야 결과를 전하러 연다)
            heard_ids, words, self.inbox = self.inbox + heard_ids, True, []
        self.run_voiced = self.run_voiced + 1 if voiced else 0
        if voiced:
            self.voiced_k = self.k
        if heard_ids and words:
            self.heard_k, self.p_since = self.k, 0.0
        if heard_ids and final:
            self.final_k = self.k
        if pending:
            self.text_k = self.k
        # 소리 크기만으로는 멈추지 않는다. 시연 통화(스피커폰, 회의실)에서 0.3초짜리 소리와 깔린 배경 소리에 대답을 시작하자마자
        # 두 번 끊겼는데, 두 번 다 귀가 받아쓴 글이 없었다 — 귀가 말로 받아쓴 것(맞장구는 LiveSession 이 뺀다)만 끼어들기로 친다.
        # 말하기 전에 한 말의 글이 뒤늦게 오기도 해서, 나쵸가 말하는 동안 사람 소리가 barge 넘게 난 뒤의 글만 친다
        talking = bool(self.talker.active or self.talker.queue or self.lead)
        self.overlap = (self.overlap + 1 if voiced else max(0.0, self.overlap - 0.2)) if talking else 0.0
        if talking and self.barge and (((said or cutting) and self.overlap >= self.barge) or (pending and self.overlap >= SURE * L.FPS)
                                       or self.run_voiced >= HARD * L.FPS):
            self.talker.stop()
            self.lead, self.fresh = [], []
            self.cut_k = self.k
            self.events.append((self.k, "멈춤", ""))
            if self.writing:
                self.close(speak=False)
        made, cost, reading = 0, 0.0, self.talker.active
        while (self.talker.active and len(self.lead) < LEAD
               and not (self.writing and made == 0 and len(self.lead) >= LEAD_OK and self.slack >= SLACK)
               and (made == 0 or 1000 * (time.perf_counter() - t0) + cost < 0.7 * FRAME_MS)):
            t1 = time.perf_counter()
            new = self.talker.step()
            torch.cuda.synchronize()
            cost = 1000 * (time.perf_counter() - t1)
            self.cost["말 걸음"].append(cost)
            made += 1
            if new is not None:
                self.lead.append(new)
                self.fresh.append(new)
        for tries, sentence in self.talker.stalls[self.stalled:]:
            self.events.append((self.k, "갇힘", f"{tries + 1}번째 · {sentence}"))
        self.stalled = len(self.talker.stalls)
        row = self.lead.pop(0) if self.lead else None
        self.pending.append((heard_ids, row if row is not None else L.SILENT, self.k))
        if not self.writing and self.due():
            t1 = time.perf_counter()
            self.ingest()
            torch.cuda.synchronize()
            self.cost["생각 넣기"].append(1000 * (time.perf_counter() - t1))
        torch.cuda.synchronize()
        self.bank = min(300.0, self.bank + FRAME_MS - 1000 * (time.perf_counter() - t0))
        wrote, cost = 0, 0.0
        # 말하는 동안은 이 칸에 남은 시간만큼만 쓴다 — 모아 둔 시간을 한 칸에 몰아 쓰면 그 칸이 0.3초 밀려 나쵸 소리가 끊겨 들렸다.
        # 칸마다 한 토큰으로 묶어 두면 글을 쓰는 몇 초 동안 사람 말이 생각 패스에 못 들어간다(말 열 확률 기록이 15초까지 비었다)
        # 읽을 문장이 떨어진 뒤(앞서 만든 몫만 남은 칸)는 소리가 이미 다 갔으니 말하기 전처럼 몰아 쓴다 — 그만큼 문장 사이가 준다.
        # 다만 막 떨어진 그 칸은 건너뛴다: 남은 소리 조각과 「끝」이 이 칸 뒤에 나가(LiveSession.speak), 몰아 쓰면 그만큼(0.2초) 늦어
        # 끝 음절 앞에서 재생이 바닥났다
        ahead = len(self.lead) >= LEAD_OK
        # 말 패스가 도는 동안은 모아 둔 시간(bank)이 아니라 보낸 소리의 여유(slack)로만 잰다 — 둘 다 걸면 여유가 있어도
        # 모아 둔 시간이 바닥이라 못 써, 다음 문장 글이 늦어 문장 사이가 0.5~0.9초 비었다
        while self.writing and (self.bank > 30 or self.talker.active) and self.slack >= SLACK and not (reading and not self.talker.active) and (
                wrote == 0 or not self.talker.active
                or 1000 * (time.perf_counter() - t0) + cost < (1.6 if ahead else 0.8) * FRAME_MS):
            t1, quiet = time.perf_counter(), not self.talker.active
            self.write_one()
            torch.cuda.synchronize()
            cost = 1000 * (time.perf_counter() - t1)
            self.cost["글 토큰"].append(cost)
            if quiet:
                self.bank -= cost
            self.slack -= cost / 1000
            wrote += 1
        self.k += 1
        return row

    def due(self) -> bool:
        """밀린 칸을 지금 생각 패스에 넣을 때인가. 나쵸가 말하는 동안은 TALK_CHUNK 칸씩 모으고, 말이 막 끝난 칸은 건너뛴다 —
        그 칸에 넣으면(0.1초) 마지막 소리 조각과 「끝」 알림이 그만큼 늦어, 브라우저 재생이 끝 음절 앞에서 바닥났다."""
        if self.talker.active or self.lead:
            self.spoke_k = self.k
            return len(self.pending) >= PEND_MAX or (len(self.pending) >= max(self.chunk, TALK_CHUNK) and len(self.lead) >= LEAD - 2
                                                     and self.slack >= SLACK_INGEST)
        return self.k - self.spoke_k >= 2 and len(self.pending) >= self.chunk

    def ahead(self) -> float:
        """칸 사이 남는 시간에 말 패스 한 걸음(LiveSession 이 부른다) — 든 시간(ms)을 돌려준다. 만든 줄은 다음 칸에 풀려 나간다."""
        t1 = time.perf_counter()
        new = self.talker.step()
        torch.cuda.synchronize()
        cost = 1000 * (time.perf_counter() - t1)
        self.cost["말 걸음"].append(cost)
        if new is not None:
            self.lead.append(new)
            self.fresh.append(new)
        return cost

    def ingest(self) -> None:
        """모아 둔 칸들을 생각 패스에 넣고 말 열기를 한 번 뽑는다."""
        k = self.pending[-1][2]
        p_any = self.take_in()
        self.p_log.append((k, p_any))
        self.p_since = max(self.p_since, p_any)
        self.pending = []
        why = self.hold(k)
        if why:
            if random.random() < p_any and not self.held:
                self.events.append((k, "참음", why))
            self.held = True
            return
        self.held = False
        if random.random() < p_any:
            self.open()
        elif (self.nudge and k - max(self.voiced_k, self.heard_k) >= self.nudge and self.p_since >= NUDGE_FLOOR):
            # call0100 세 번째 질문: 말 끝 묶음에서 확률 0.07 로 안 열고 그 뒤 0.00 — 12초를 조용히 있었다.
            # 다만 모델이 말할 차례라고 전혀 안 본 때(확률 0.00)에 억지로 열면 사람 말을 되받아 읊었다(「너 누구야?」→「누구야? 누구야?」)
            self.open("열기(재촉)")

    def take_in(self) -> float:
        """모아 둔 칸들을 생각 패스에 넣는다 — 그 칸들 가운데 한 번이라도 말을 열 확률."""
        user = L.adapter(L.embed_rows(self.user_rows(self.pending[0][2], self.pending[-1][2] + 1)))
        # 덩이를 닫는 글(close)은 여기서 같이 넣는다 — 닫는 자리에서 본체를 따로 한 번 돌리면 60ms 가 나쵸가 말하는 중에 든다
        embs, decide = ([L.embed_rows(L.text_rows(L.CLOSE)).float()] if self.closing else []), []
        n = len(L.CLOSE) if self.closing else 0
        self.closing = False
        for (ids, own, _), u in zip(self.pending, user):
            if ids:
                embs.append(L.embed_rows(L.text_rows(ids)).float())
                n += len(ids)
            decide.append(n - 1)
            embs.append(L.embed_rows(own).float() + u[None])
            n += 1
        prev = self.thinker.last
        h = self.thinker.run(torch.cat(embs))
        rows = torch.cat((prev, h)) if prev is not None else torch.cat((h[:1], h))
        lg = self.thinker.logits(rows[[d + 1 for d in decide]])
        p_open = lg.softmax(-1)[:, :S].sum(-1)
        return float(1 - torch.prod(1 - p_open))

    def hold(self, k: int) -> str:
        """지금은 말을 열지 않을 까닭(없으면 빈 글). 모델이 열겠다고 해도 막는 두 자리 — 둘 다 같은 대답을 한 번 더 했다.
        끊긴 직후: 사람이 끼어들어 멈춘 바로 그 칸에 다시 열어 하던 문장을 처음부터 다시 썼다(합성 통화 4개에서 멈춤 25번 중 10번).
        사람 말이 새로 들어오거나, 끊은 소리가 RESUME 초 동안 더 없으면(잡음에 멈춘 것) 푼다.
        새로 들은 말 없음: 방금 대답하고 들은 것 없이 또 열었다(「너 누구야?」 뒤 「아, 너 누구야?」). 도구 결과를 실시간에 붙이면 그것도 들은 것으로 친다."""
        if self.cut_k >= 0 and self.heard_k <= self.cut_k and k - max(self.voiced_k, self.cut_k) < RESUME * L.FPS:
            return "끊긴 직후"
        if self.heard_k <= self.opened_k:
            return "새로 들은 말 없음"
        # 사람 소리를 생각 패스에 안 넣는 통화(글만)는 글이 어절마다 올 때마다 열려 해 긴 말 도중에 대답했다
        done = self.final_k >= max(self.heard_k, self.text_k)
        if k - self.voiced_k < (QUIET_DONE if done else QUIET) * L.FPS and k - self.heard_k < STALE * L.FPS:
            return "사람이 말하는 중"
        if k - max(self.heard_k, self.text_k) < (SETTLE_DONE if done else self.settle) * L.FPS:
            return "글이 아직 오는 중"
        return ""

    # 말 패스에 넘기는 상대 소리의 한도(칸) — 길게 넘기면 말 패스 줄(4,096칸)이 그만큼 빨리 차고, 넣는 데도 그만큼 걸린다
    TURN_MAX = 130

    def pass_turn(self) -> None:
        """상대가 방금 한 차례(글 + 소리 줄)를 말 패스에 넘긴다. 도구 결과를 받고 여는 대답처럼 새로 들은 말이 없으면 안 넘긴다."""
        said = tok.decode(self.turn_ids, skip_special_tokens=False).replace(SPEAKER["user"], " ").strip()
        k0, k1 = self.turn_k0, self.voiced_k + 1
        self.turn_ids, self.turn_k0 = [], -1
        if not a.talk_history or not said or k0 < 0 or k1 - k0 < 5:
            return
        rows = self.user_rows(max(k0 - 2, k1 - self.TURN_MAX, 0), k1)
        self.talker.heard.append((said, rows))
        self.events.append((self.k, "이력", f"{len(rows)}칸 · {said}"))

    def open(self, kind: str = "열기") -> None:
        self.pass_turn()
        h = self.thinker.run(L.embed_rows(L.text_rows(L.OPEN)).float())
        self.next_logits = self.thinker.logits(h[-1:])
        self.writing, self.text, self.spoken_upto = True, [], 0
        self.opened_k = self.k
        self.events.append((self.k, kind, ""))

    def write_one(self) -> None:
        lg = self.next_logits
        lg[:, S:] = -1e9
        tid = L.sample_top_k_top_p(lg, L.args.temperature, L.args.top_k, L.args.top_p).item()
        if tid == L.TURN_ID or len(self.text) >= L.MAX_TEXT_RUN:
            self.close()
            return
        self.text.append(tid)
        self.next_logits = self.thinker.token(tid)
        said = tok.decode(self.text)
        spoken = re.sub(r"<ask>.*?(</ask>|$)", "", said, flags=re.S)
        done = [m.end() for m in re.finditer(r"[.?!…~](\s|$)", spoken)]
        if done and done[-1] > self.spoken_upto and spoken[self.spoken_upto: done[-1]].strip():
            self.say(spoken[self.spoken_upto: done[-1]].strip())
            self.spoken_upto = done[-1]

    def say(self, sentence: str) -> None:
        self.talker.push(sentence)
        self.events.append((self.k, "말", sentence))

    def close(self, speak: bool = True) -> None:
        """덩이를 닫는다 — 끊겨서 닫으면(speak=False) 남은 말을 읽지 않는다(학습 재료도 끊긴 말은 소리 낸 데까지)."""
        spoken = re.sub(r"<ask>.*?(</ask>|$)", "", tok.decode(self.text), flags=re.S)
        if speak and spoken[self.spoken_upto:].strip():
            self.say(spoken[self.spoken_upto:].strip())
        self.closing = True
        self.events.append((self.k, "덩이", tok.decode(self.text)))
        for ask in re.findall(r"<ask>(.*?)</ask>", tok.decode(self.text), flags=re.S):
            self.events.append((self.k, "부름", ask.strip()))
        self.writing, self.text = False, []
        if self.due():
            self.ingest()


class QwenEngine(Engine):
    """생각 쪽이 Qwen 인 엔진(1단계). drama-3 의 글 본체는 통째로 다시 배워 LLM 능력이 없어(이어 묻기에 다시 안 찾고, 들은 이름을
    잊는다), 생각 쪽만 Qwen 전문가 + 통화 형식 LoRA(train_think.py)로 바꿨다. 두 쪽은 글로만 잇는다: 생각 쪽은 틱 줄로 받아쓴
    글을 듣고 대답 글을 쓰고, 말 패스는 그 글을 읽는다. 언제 열지 막는 규칙(hold)·끼어들면 멈추기·문장마다 넘기기는 그대로다."""

    # 엔진의 도구 이름(rt_tools·통화 기록이 아는 꼴)
    ASK = {"search": "검색", "schedule": "일정", "memo": "메모", "hang_up": "끊기", "press_keys": "번호"}

    def make_thinker(self):
        import qwen_think
        self.q = qwen_think.Line(qwen_think.load(Path(a.qwen), a.qwen_step, fast=True))
        self.q_extra = qwen_think.EXTRA if a.qwen_tools else None
        self.tick = qwen_think.TICK
        return None

    def start_think(self, system: str) -> None:
        self.q.start(system, self.q_extra, a.qwen_tags)

    def voiced(self, sentence: str) -> str:
        """대답 맨 앞의 연기 지시([…])를 그 대답의 뒤 문장들에도 붙인다 — 말 패스는 문장마다 따로 읽어, 안 붙이면 첫 문장만 그 말투가 된다."""
        lead = re.match(r"\s*(\[[^\]]+\])", self.spoken())
        return sentence if not lead or sentence.lstrip().startswith("[") else f"{lead.group(1)} {sentence}"

    def think_len(self) -> int:
        return self.q.n

    def take_in(self) -> float:
        q = self.q
        ids = q.back() if self.closing else []
        self.closing = False
        # 학습 줄과 같은 꼴: 틱(4칸)마다 그 사이 들은 글이 있으면 글을, 없으면 틱 토큰 하나를 놓는다. 도구 결과도 그 자리에 낀다
        for i in range(0, len(self.pending), self.tick):
            got = [t for heard, _, _ in self.pending[i: i + self.tick] for t in heard]
            if not got:
                ids.append(q.tick_id)
                continue
            text = tok.decode(got, skip_special_tokens=False)
            for result in re.findall(r"<result>(.*?)</result>", text, flags=re.S):
                ids += q.result(result)
            said = re.sub(r"<result>.*?</result>", "", text, flags=re.S).replace(SPEAKER["user"], " ")
            if said.strip():
                ids += q.ids(said)
        q.feed(ids)
        return q.p_end()

    def open(self, kind: str = "열기") -> None:
        self.pass_turn()
        self.q.open()
        self.writing, self.text, self.spoken_upto = True, [], 0
        self.opened_k = self.k
        self.events.append((self.k, kind, ""))

    def spoken(self) -> str:
        return re.sub(r"<tool_call>.*?(</tool_call>|$)", "", self.q.tok.decode(self.text, skip_special_tokens=False), flags=re.S)

    def write_one(self) -> None:
        tid = self.q.next()
        if tid == self.q.end or len(self.text) >= L.MAX_TEXT_RUN:
            if tid != self.q.end:
                self.q.feed([self.q.end])
            self.close()
            return
        self.text.append(tid)
        spoken = self.spoken()
        done = [m.end() for m in re.finditer(r"[.?!…~](\s|$)", spoken)]
        if done and done[-1] > self.spoken_upto and spoken[self.spoken_upto: done[-1]].strip():
            self.say(self.voiced(spoken[self.spoken_upto: done[-1]].strip()))
            self.spoken_upto = done[-1]

    def close(self, speak: bool = True) -> None:
        said, spoken = self.q.tok.decode(self.text, skip_special_tokens=False), self.spoken()
        if speak and spoken[self.spoken_upto:].strip():
            self.say(self.voiced(spoken[self.spoken_upto:].strip()))
        if not speak:
            # 끊겨서 닫으면 대답 차례가 아직 열려 있다
            self.q.feed([self.q.end])
        self.closing = True
        self.events.append((self.k, "덩이", said))
        for name, body in re.findall(r"<function=(\w+)>(.*?)</function>", said, flags=re.S):
            arg = " ".join(v.strip() for v in re.findall(r"<parameter=\w+>(.*?)</parameter>", body, flags=re.S))
            self.events.append((self.k, "부름", f"{self.ASK.get(name, name)}: {arg}"))
        self.writing, self.text = False, []
        if self.due():
            self.ingest()


class Decoder:
    """나쵸 소리 줄을 쌓아 새 칸 몫의 소리만 푼다(나쵸 목소리 서버 fp8_server.Decoder 와 같다). 코덱은 인과라 앞부분만 풀어도
    통째로 푼 앞과 같다. 다만 앞단 트랜스포머는 맥락을 자르면 달라져 늘 처음부터 돌리고, 무거운 합성곱만 CONV_CTX 칸 겹쳐 새 몫만 돌린다."""

    CONV_CTX = 8
    # 앞단 트랜스포머는 줄 길이를 처음 볼 때만 56~75ms 가 든다(다음부터 8ms) — 통화에서 세 칸마다 그 값이 들어 긴 대답 끝에서 보낸 소리가
    # 바닥났다. 길이마다 미리 풀어 두는 것으로는 안 잡혀(기억해 두는 길이 수에 한도가 있는 듯), 줄을 이 배수 길이로 0 을 채워 넣는다:
    # 인과라 앞 n 칸은 그대로고(bf16 끝자리만 다름) 길이 가짓수가 32분의 1 이 된다
    PAD = 32

    def __init__(self):
        self.codes = torch.zeros((1, cfg.audio_decoder.num_codebooks, CAP), dtype=torch.long, device="cuda")
        self.n = self.done = 0

    def push(self, code: torch.Tensor) -> None:
        self.codes[0, :, self.n] = code
        self.n += 1

    def take(self) -> np.ndarray:
        q = L.codec.quantizer
        c = self.codes[:, :, : self.n].clone()
        c[:, 0].clamp_(max=q.semantic_quantizer.codebook_size - 1)
        c[:, 1:].clamp_(max=q.quantizer.codebook_size - 1)
        z = q.semantic_quantizer.from_codes(c[:, :1])[0] + q.quantizer.from_codes(c[:, 1:])[0]
        z = q.post_module(nn.functional.pad(z, (0, -self.n % self.PAD)))[:, :, : self.n]
        s = max(0, self.done - self.CONV_CTX)
        audio = L.codec.decoder(q.upsample(z[:, :, s:]))[0, 0, (self.done - s) * L.codec.frame_length:]
        self.done = self.n
        return audio.float().cpu().numpy()


def audio_of(codes: list[torch.Tensor]) -> np.ndarray:
    """소리 줄들(칸마다 코드북 값)을 통째로 푼다. 타워는 가끔 코드북 크기를 넘는 값을 뽑는다 — 그대로 풀면 GPU 가 죽는다
    (「device-side assert」, 연기 지시를 읽히다 두 번 죽었다). Decoder.take 와 같은 자르기."""
    q = L.codec.quantizer
    c = torch.stack(codes).T.contiguous()
    c[0].clamp_(max=q.semantic_quantizer.codebook_size - 1)
    c[1:].clamp_(max=q.quantizer.codebook_size - 1)
    return L.decode_to_audio(c, L.codec).float().cpu().numpy()


def talk_times(t: np.ndarray, talking: list[bool], cost: dict[str, list[float]]) -> str:
    """기계가 빠른지 느린지는 걸음 하나의 값으로 본다 — 칸 시간은 엔진이 일부러 채워 쓴다(앞선 몫을 쌓느라 말 걸음을 칸의 0.7 까지,
    말하기 전 글을 쓰느라 모아 둔 시간을 300ms 까지). 나쵸 소리가 끊기는지는 말하는 칸이 46ms 안에 드느냐가 정한다."""
    on = np.array(talking, bool)
    said = (f" · 말하는 칸 {on.sum()}: 중앙 {np.median(t[on]):.1f}ms · 95% {np.percentile(t[on], 95):.1f}ms · 46ms 넘음 {np.mean(t[on] > FRAME_MS):.0%}"
            if on.any() else "")
    return said + "".join(f" · {name} {len(c)}번 중앙 {np.median(c):.1f}ms(95% {np.percentile(c, 95):.1f})" for name, c in cost.items() if c)


class LiveSession:
    """통화 하나(rt_server.make_app 의 통화). 폰에서 온 16kHz 소리를 칸으로 잘라 엔진에 넣고, 나쵸 소리는 CHUNK 칸마다 풀어 24kHz 로 돌려준다."""

    CTX, CHUNK, OUT_RATE = 64, 3, 24000

    @torch.inference_mode()
    def __init__(self, eng: Engine, ear: str, gain: float = 1.0, profile: str = "", settle: float = SETTLE, rich: bool = False):
        # 귀·도구는 통화마다 다시 읽는다 — 받아쓰기·도구 쪽을 고쳐도 무게(10분)를 다시 올리지 않게
        importlib.reload(rt_ears)
        importlib.reload(rt_tools)
        self.eng, self.ear_url, self.fl = eng, ear + " (큰 귀 글)" * rich, L.codec.frame_length
        self.up = soxr.ResampleStream(EAR_RATE, L.SR, 1, dtype="float32")
        self.audio, self.base = np.zeros(0, np.float32), 0
        self.dec = self.down = None
        self.seen = 0
        self.gain, self.vad = gain, Vad()
        self.over = self.ended = self.idle = False
        self.times: list[float] = []
        self.slacks: list[float | None] = []
        self.talking: list[bool] = []
        self.rest, self.left_at = 0.0, 0.0
        # 이어서 튼 소리 한 줄기(첫 조각부터 줄이 떨어질 때까지)에 보낸 양(초)과 첫 조각을 보낸 때 — 재생기에 남은 몫을 가늠한다
        self.sent, self.sent_at, self.streaming = 0.0, 0.0, False
        self.heard: list[tuple[int, str]] = []
        self.voice: list[tuple[int, np.ndarray]] = []
        self.user: list[np.ndarray] = []
        random.seed()
        torch.manual_seed(int(time.time()))
        self.stamp = time.strftime("%m%d-%H%M%S")
        # 프로필: OUT/profiles/이름.txt 가 이 통화의 시스템 프롬프트(주인·통화 종류·미리 아는 것·도구), 이름.cal.txt 가 일정 도구가 읽을 달력
        home = Path(a.out) / "profiles"
        name = profile if re.fullmatch(r"[\w-]+", profile) else ""
        system = (home / f"{name}.txt").read_text().strip() if name and (home / f"{name}.txt").exists() else ""
        cal = home / f"{name}.cal.txt"
        (Path(a.out) / "live").mkdir(parents=True, exist_ok=True)
        self.tool_ctx = {"memo": str(Path(a.out) / "live" / f"{self.stamp}.memo.jsonl"), "calendar": cal.read_text().strip() if name and cal.exists() else ""}
        self.results: queue.SimpleQueue = queue.SimpleQueue()
        self.tools: list[tuple[float, str, str]] = []
        # 흘림 귀의 둘째 겹(큰 모델)은 이름 힌트를 받아야 「나쵸」를 「나초」로 안 쓴다 — 프롬프트의 비서·주인 이름을 준다
        names = re.findall(r"speaker 0 is (\S+?),|역할: (\S+) 님|주인 호칭: (\S+?)님", system) if system else [("나쵸", "", "지호")]
        hints = ",".join(dict.fromkeys(n for group in names for n in group if n))
        self.ear = rt_ears.make_ear(ear + ("?hints=" + urllib.parse.quote(hints) if ear.startswith("ws") and hints else ""), rich)
        # 글만 듣는 통화는 사람 소리를 코덱으로 바꿀 일이 없어 생각 패스에 더 잘게(4칸마다) 넣는다 — 말 열기를 0.19초마다 본다
        eng.reset(self.rows, system, 4 if gain == 0 else 0, settle)
        print(f"통화 시작 {self.stamp}", flush=True)

    def rows(self, k0: int, k1: int) -> torch.Tensor:
        # 코덱 앞단 트랜스포머가 앞 맥락을 봐서 CTX 칸을 겹쳐 바꾼다
        if self.gain == 0:
            return L.SILENT.repeat(k1 - k0, 1)
        s = max(self.base, k0 - self.CTX)
        # gain 은 생각 패스에 넣는 소리에만 건다(귀·끼어들기 판단·녹음은 받은 소리 그대로). 0 이면 「글만」 — 사람 소리 자리에 침묵을 넣는다:
        # 실제 목소리는 생각 패스가 말 끝을 못 알아채(「너 누구야」 뒤 말 열 확률 0.016) 대답을 안 하는데, 침묵을 넣으면 같은 글에 0.99 로 연다
        x = np.clip(self.audio[(s - self.base) * self.fl: (k1 - self.base) * self.fl] * self.gain, -1, 1)
        r = L.rows_of(L.encode(L.codec, x, L.SR)).cuda()
        assert len(r) >= k1 - k0, (len(r), k0, k1, s)
        return r[len(r) - (k1 - k0):]

    @torch.inference_mode()
    def push(self, x16: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        eng = self.eng
        if self.left_at:
            self.rest = min(REST_MAX, self.rest + 1000 * (time.perf_counter() - self.left_at))
        self.ear.feed(x16)
        self.user.append(x16)
        self.audio = np.concatenate((self.audio, self.up.resample_chunk(x16)))
        out, events = [], []
        while (eng.k - self.base + 1) * self.fl <= len(self.audio):
            k = eng.k
            seg = self.audio[(k - self.base) * self.fl: (k - self.base + 1) * self.fl]
            heard: list[int] = []
            words = final = False
            while not self.results.empty():
                ask, result = self.results.get()
                eng.inbox += tok.encode(f"<result>{result}</result>").ids
                events.append({"type": "result", "text": result})
                self.tools.append((round(k / L.FPS, 2), ask, result))
            talking = eng.talker.active or bool(eng.talker.queue) or bool(eng.lead)
            for first, piece in self.ear.poll():
                heard += [USER_SPK] * first + tok.encode(piece).ids
                # 나쵸가 말하는 중의 맞장구(「네」「응」)는 듣고 있다는 표시다 — 글은 넣되 새로 들은 말로 치지 않아, 멈추지도 따로 대답하지도 않는다
                nod = talking and rt_ears.nod(piece)
                words = words or (bool(re.sub(r"[\s\W_]+", "", piece)) and not nod)
                final = bool(re.search(r"[.?!]\s*$", piece)) and not nod
                events.append({"type": "heard", "text": piece.strip()})
                self.heard.append((k, piece))
            t0, busy = time.perf_counter(), eng.talker.active
            # 문장을 넣고 첫 조각이 나가기 전에는 여유가 없는 것으로 쳐 말 걸음부터 돌린다
            eng.slack = float("inf") if not eng.talker.active else self.sent - (t0 - self.sent_at) if self.sent_at else 0.0
            row = eng.frame(heard, self.vad(seg, talking), words, final, self.ear.active(), self.ear.cutting())
            if talking and eng.barge <= eng.overlap < eng.barge + 1:
                # 나쵸 말에 사람 소리가 뚜렷이 얹혔다 — 귀가 이 자리의 짧은 말(「잠깐만」)을 새는 소리로 버리지 않게 알린다.
                # 안 알리면 한 낱말짜리 첫 조각이 버려져 둘째 조각(말한 지 1.6초)에야 멈췄다
                self.ear.echo(k / L.FPS, cut=True)
            if heard:
                print(f"  {k / L.FPS:6.1f}s 들음 {tok.decode(heard).strip()}", flush=True)
            for kk, kind, what in eng.events[self.seen:]:
                print(f"  {kk / L.FPS:6.1f}s {kind} {what[:100]}", flush=True)
                if kind == "멈춤":
                    self.dec, self.sent, self.sent_at, self.streaming = None, 0.0, 0.0, False
                    self.ear.echo(kk / L.FPS, cut=True)
                    events.append({"type": "cut"})
                elif kind == "말":
                    # 연기 지시는 말 패스에게 주는 것이라 화면(통화 줄)에는 안 보낸다
                    events.append({"type": "said", "text": re.sub(r"^\s*\[[^\]]+\]\s*", "", what)})
                elif kind == "부름":
                    events.append({"type": "ask", "text": what})
                    threading.Thread(target=lambda q=what: self.results.put((q, rt_tools.run(q, self.tool_ctx))), daemon=True).start()
            self.seen = len(eng.events)
            y = self.speak()
            if self.ended:
                events.append({"type": "end"})
                self.ended = False
            if self.idle:
                # 「끝」은 소리 한 줄기가 끝난 것이라 문장 사이에도 간다 — 할 말·쓸 글이 다 떨어진 것은 따로 알린다(사람 없이 통화를 시험할 때 다음 말을 넣을 때)
                events.append({"type": "idle"})
                self.idle = False
            self.times.append(1000 * (time.perf_counter() - t0))
            self.slacks.append(None if eng.slack == float("inf") else round(eng.slack, 2))
            self.talking.append(busy or eng.talker.active)
            # 소리는 들릴 칸보다 앞서 보내니, 브라우저가 실제로 트는 때는 보낸 칸과 들릴 칸 사이 어디다 — 둘 다 나쵸 소리가 나는 칸으로 알린다
            if len(y) or row is not None:
                self.ear.echo(k / L.FPS)
            if len(y):
                out.append(y)
        keep = (eng.pending[0][2] if eng.pending else eng.k) - self.CTX
        if keep > self.base:
            self.audio, self.base = self.audio[(keep - self.base) * self.fl:], keep
        if eng.full() and not self.over:
            self.over = True
            events.append({"type": "status", "text": "통화가 길어져서 여기서 끊을게요"})
        if eng.talker.active and len(eng.lead) < LEAD and self.rest >= (eng.cost["말 걸음"] or [REST_MAX])[-1]:
            self.rest -= eng.ahead()
        self.left_at = time.perf_counter()
        return (np.concatenate(out) if out else np.zeros(0, np.float32)), events

    def speak(self) -> np.ndarray:
        """말 패스가 새로 만든 줄(Engine.fresh)을 쌓아 CHUNK 칸마다 풀어 보낸다 — 만든 줄은 들릴 때를 기다리지 않고 바로 보내,
        브라우저에는 소리가 앞서 가 있다(그만큼 쌓아 두고 틀 까닭이 준다). 말 패스가 도는데 줄이 안 나온 칸(문장을 넣는 칸)은 침묵 줄로 잇는다.
        읽을 문장이 떨어지면 남은 줄을 바로 내보내고 「끝」을 알린다 — 다음 글을 아직 쓰는 중이어도(문장 사이·도구를 부르는 글) 재생기를 쉬게 한다.
        침묵 줄로 이으면 글을 몰아 쓰는 칸만큼 침묵이 늦게 가, 들리지도 않는 자리에서 재생기가 바닥났다고 쌓는 양을 늘렸다.
        소리 풀기(Decoder)는 차례가 끝날 때까지 두어 다음 문장이 앞 문장 소리에 이어 풀리게 한다."""
        eng = self.eng
        producing = eng.talker.active or bool(eng.talker.queue)
        if not eng.fresh and not self.streaming:
            if self.dec is not None and not (producing or eng.lead or eng.writing):
                self.dec, self.idle = None, True
            return np.zeros(0, np.float32)
        if self.dec is None:
            self.dec = Decoder()
        if not self.streaming:
            self.down, self.streaming = soxr.ResampleStream(L.SR, self.OUT_RATE, 1, dtype="float32"), True
        for row in eng.fresh:
            self.dec.push(row[0, 1:])
        if not eng.fresh and producing and not eng.lead:
            self.dec.push(L.SILENT[0, 1:])
        eng.fresh.clear()
        if producing and self.dec.n - self.dec.done < self.CHUNK:
            return np.zeros(0, np.float32)
        x = self.dec.take() if self.dec.n > self.dec.done else np.zeros(0, np.float32)
        self.voice.append((eng.k, x))
        y = self.down.resample_chunk(x, last=not producing)
        if len(y) and not self.sent_at:
            self.sent_at = time.perf_counter()
        self.sent += len(y) / self.OUT_RATE
        if not producing:
            self.ended, self.streaming, self.sent, self.sent_at = True, False, 0.0, 0.0
        return y

    @torch.inference_mode()
    def close(self) -> None:
        self.ear.close()
        out = Path(a.out) / "live"
        out.mkdir(parents=True, exist_ok=True)
        user = soxr.resample(np.concatenate(self.user), EAR_RATE, L.SR) if self.user else np.zeros(0, np.float32)
        nacho = np.zeros(len(user) + L.SR * 10, np.float32)
        # 소리는 들릴 때보다 앞서 보내니(Engine.lead) 보낸 칸 자리에 그대로 놓으면 겹친다 — 앞 덩이 끝에 이어 붙인다
        cursor = 0
        for k, x in self.voice:
            s = max(k * self.fl, cursor)
            nacho[s: s + len(x)] += x[: max(0, len(nacho) - s)]
            cursor = s + len(x)
        nacho = nacho[: len(user)]
        sf.write(out / f"{self.stamp}.wav", np.stack((user, nacho), 1), L.SR)
        t = np.array(self.times or [0.0])
        summary = (f"칸 {len(self.times)} · 칸당 평균 {t.mean():.1f}ms · 95% {np.percentile(t, 95):.1f}ms · 최대 {t.max():.0f}ms · "
                   f"46ms 넘은 칸 {np.mean(t > FRAME_MS):.0%}" + talk_times(t, self.talking, {**self.eng.cost, "문장 넣기": self.eng.talker.read_ms}))
        log = {"summary": summary, "ear": self.ear_url, "events": [(round(k / L.FPS, 2), kind, what) for k, kind, what in self.eng.events],
               "heard": [(round(k / L.FPS, 2), w) for k, w in self.heard], "ear_log": self.ear.log, "tools": self.tools,
               "p_open": [(round(k / L.FPS, 2), round(p, 4)) for k, p in self.eng.p_log], "times": [round(x) for x in self.times], "slack": self.slacks}
        (out / f"{self.stamp}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1))
        print(f"통화 끝 {self.stamp} · {summary}", flush=True)
        for k, kind, what in self.eng.events:
            print(f"  {k / L.FPS:5.1f}s {kind} {what[:120]}", flush=True)
        print_p(self.eng.p_log)


@torch.inference_mode()
def tts(eng: Engine, text: str, live: bool) -> bytes | None:
    """말 패스(나쵸판)만으로 글을 읽은 소리(wav, 44.1kHz) — 사람 없이 통화를 시험할 때 상대 쪽 대사를 나쵸 목소리로 뽑는다.
    나쵸 목소리 서버를 따로 올리면 GB10 메모리가 넘쳐(전이중 46GB + 목소리 서버) 이미 올라 있는 말 패스를 빌린다.
    통화 중(live)에는 말 패스가 쉴 때만, 통화의 말 패스 기억에 이어서 읽는다 — 말 패스에겐 제 문장 하나를 더 읽은 셈이고
    생각 패스에는 이 소리가 안 들어간다. 나쵸가 말하거나 글을 쓰는 중이면 None. 뽑는 1~2초 동안 통화의 칸 계산은 밀린다."""
    if live and (eng.talker.active or eng.talker.queue or eng.writing or eng.lead):
        return None
    if not live:
        eng.talker.reset()
    dec = Decoder()
    for sentence in L.sentences(text):
        eng.talker.push(sentence)
    while (eng.talker.active or eng.talker.queue) and eng.talker.last < CAP - 400:
        row = eng.talker.step()
        dec.push((row if row is not None else L.SILENT)[0, 1:])
    buf = io.BytesIO()
    sf.write(buf, dec.take(), L.SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@torch.inference_mode()
def warm_decoder(frames: int = 1024) -> None:
    """통화에서 처음 만나면 느린 것들을 띄울 때 미리 치른다 — 소리 풀기의 첫 부름(0.3초)과 묶음 길이(Decoder.PAD)마다의 첫 값."""
    dec = Decoder()
    for k in range(frames):
        dec.push(L.SILENT[0, 1:])
        if (k + 1) % Decoder.PAD == 0:
            dec.take()


def serve(eng: Engine) -> None:
    import rt_server

    token = a.token or secrets.token_hex(6)
    ears = {"stream": a.stream_ear, "piece": a.piece_ear, "rich": a.piece_ear}

    def session(q: dict) -> LiveSession:
        # 귀를 안 고르면 큰 귀 글(rich) — 흘림 낱말(stream·piece)은 맥 마이크 소리에서 첫 낱말과 긴 말 뒷부분을 통째로 놓친다.
        # 그 밖의 값(?ear=big)은 --ear(말 단위 서버를 0.8초마다 다시 두드림)
        mode = q.get("ear", "rich")
        return LiveSession(eng, ears.get(mode, a.ear), float(q.get("gain", 1)), q.get("profile", ""),
                           SETTLE_PIECE if mode in ("piece", "rich") else SETTLE_WORD, mode == "rich")

    app = rt_server.make_app(session, token, a.test_wav, tts=lambda text, live: tts(eng, text, live))
    warm_decoder()
    print(f"RT-READY {'https' if a.cert else 'http'}://{a.host}:{a.port}/t/{token}/", flush=True)
    rt_server.serve(app, a.port, a.cert, a.key, a.bind)


def print_p(p_log: list[tuple[int, float]]) -> None:
    """초마다 말 열 확률(묶음 확률의 최대)을 한 줄로 — 질문 뒤 침묵에서 확률이 오르는지 본다."""
    best: dict[int, float] = {}
    for k, pr in p_log:
        best[int(k / L.FPS)] = max(best.get(int(k / L.FPS), 0.0), pr)
    print("  말 열 확률(초: 최대) " + " ".join(f"{t}:{pr:.2f}" for t, pr in sorted(best.items())), flush=True)


@torch.inference_mode()
def simulate(eng: Engine, path: Path, ctx: int) -> None:
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    user = wav[: int(a.seconds * sr), 0].copy()
    user_rows = L.rows_of(L.encode(L.codec, user, L.SR)).cuda()
    n, fl = len(user_rows), L.codec.frame_length

    def windowed(k0: int, k1: int) -> torch.Tensor:
        s = max(0, k0 - ctx)
        r = L.rows_of(L.encode(L.codec, user[s * fl: k1 * fl], L.SR)).cuda()
        return r[len(r) - (k1 - k0):]

    voiced = np.sqrt(np.mean(np.pad(user, (0, max(0, n * fl - len(user))))[: n * fl].reshape(n, fl) ** 2, 1)) > L.BARGE_RMS
    heard: dict[int, list[int]] = {}
    for f, ids in L.heard_events(tok, json.loads(path.with_suffix(".json").read_text())["segs"], L.FPS):
        heard.setdefault(f, []).extend(ids)
    eng.reset(windowed if ctx else lambda k0, k1: user_rows[k0:k1], json.loads(path.with_suffix(".json").read_text()).get("system", ""))
    random.seed(0)
    torch.manual_seed(0)
    times, codes, talking = [], [], []
    for k in range(n):
        t0, busy = time.perf_counter(), eng.talker.active
        row = eng.frame(heard.get(k, []), bool(voiced[k]))
        eng.fresh.clear()
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - t0))
        talking.append(busy or eng.talker.active)
        codes.append((row if row is not None else L.SILENT)[0, 1:])
    t = np.array(times)
    print(f"[앞 {ctx or '전부'}칸] 칸 {n} · 칸당 평균 {t.mean():.1f}ms · 95% {np.percentile(t, 95):.1f}ms · 최대 {t.max():.0f}ms · "
          f"46ms 넘은 칸 {np.mean(t > FRAME_MS):.0%} · 실시간 대비 {t.sum() / (n * FRAME_MS):.2f}배" + talk_times(t, talking, {**eng.cost, "문장 넣기": eng.talker.read_ms}), flush=True)
    for k, kind, what in eng.events:
        print(f"  {k / L.FPS:5.1f}s {kind} {what[:120]}", flush=True)
    print_p(eng.p_log)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    nacho = audio_of(codes)
    m = min(len(user), len(nacho))
    name = f"{path.stem}-rt{'-ctx' + str(ctx) if ctx else ''}.wav"
    sf.write(out / name, np.stack((user[:m], nacho[:m]), 1), L.SR)
    print("SIM-DONE", out / name, flush=True)


@torch.inference_mode()
def chat(eng: Engine, root: Path, system: str) -> None:
    """글로 하는 통화 — 판을 빨리 견주려고 소리·받아쓰기·실시간을 다 뺀다(DGX Spark 는 귀 학습이 쓰고, B300 엔 귀가 없다).
    root/say-N.txt 에 한 줄을 쓰면 그 글을 사람 말로 넣는다: 어절마다 음절 수만큼 걸린 것으로 치고 어절 끝 + 0.3초에 글을 넣는다
    (학습의 HEARD_DELAY), 사람 소리 자리는 침묵(실시간의 「글만 듣기」와 같다). 시간은 칸 수로만 센다 — 나쵸가 할 말을 다 하고
    IDLE 초 조용하면 다음 줄을 기다리며 멈춰, 기다리는 동안 칸이 흐르지 않는다(통화 길이 한도를 침묵으로 쓰지 않는다).
    root/log.jsonl: 보냄·heard·열기·말·멈춤·부름·result·참음·쉼(다 말하고 기다리는 중). root/stop 이 생기면 끝. root/reset 이 생기면 새 통화."""
    IDLE = 2.5
    root.mkdir(parents=True, exist_ok=True)
    log = open(root / "log.jsonl", "a")

    def note(k: int, ev: str, text: str = "") -> None:
        log.write(json.dumps({"t": round(k / L.FPS, 2), "ev": ev, "text": text}, ensure_ascii=False) + "\n")
        log.flush()

    def fresh() -> None:
        eng.reset(lambda k0, k1: L.SILENT.repeat(k1 - k0, 1), system, 4)
        random.seed(0)
        torch.manual_seed(0)

    fresh()
    done: set[str] = set()
    due: dict[int, list[tuple[bool, str]]] = {}
    voiced_until, seen, quiet, results, rested = -1, 0, 0, [], True
    # 대답 글만 보면 말 패스가 그 글을 제대로 읽는지 모른다 — 나쵸 소리를 쉴 때마다 root/nacho.wav 로 남긴다(기다린 침묵은 안 든다)
    codes: list[torch.Tensor] = []
    print("CHAT-READY", root, flush=True)
    while not (root / "stop").exists():
        if (root / "reset").exists():
            (root / "reset").unlink()
            fresh()
            due, voiced_until, seen, quiet, results = {}, -1, 0, 0, []
            note(0, "새 통화")
        for f in sorted(root.glob("say-*.txt")):
            if f.name not in done:
                done.add(f.name)
                text = f.read_text().strip()
                note(eng.k, "보냄", text)
                at = eng.k + round(0.3 * L.FPS)
                for i, word in enumerate(text.split()):
                    at += max(2, round(0.17 * L.FPS * len(re.findall(r"[가-힣A-Za-z0-9]", word))))
                    due.setdefault(at + round(0.3 * L.FPS), []).append((i == 0, word if i == 0 else " " + word))
                voiced_until = at
        busy = eng.talker.active or bool(eng.talker.queue) or eng.writing or bool(eng.lead) or bool(due) or bool(results) or eng.k <= voiced_until
        quiet = 0 if busy else quiet + 1
        if quiet > IDLE * L.FPS:
            if not rested:
                if codes:
                    sf.write(root / "nacho.wav", audio_of(codes), L.SR)
                # 걸음마다 든 시간 — 글 통화는 벽시계 없이 돌아, 대답이 느린지는 이 값으로만 보인다
                note(eng.k, "값", " · ".join(f"{name} {len(c)}번 중앙 {np.median(c):.0f}ms 최대 {max(c):.0f}ms" for name, c in eng.cost.items() if c))
                for c in eng.cost.values():
                    c.clear()
                # 밖에서 이 사건을 보고 다음 줄을 넣는다 — 나쵸가 말하는 동안은 기록이 조용해 다 말한 줄 알고 넣으면 끼어들기가 된다
                note(eng.k, "쉼")
                rested = True
            time.sleep(0.05)
            continue
        rested = False
        k, heard, words, final = eng.k, [], False, False
        for ask, result, at in [r for r in results if r[2] <= k]:
            eng.inbox += tok.encode(f"<result>{result}</result>").ids
            note(k, "result", result)
        results = [r for r in results if r[2] > k]
        for first, piece in due.pop(k, []):
            heard += [USER_SPK] * first + tok.encode(piece).ids
            words, final = True, bool(re.search(r"[.?!]\s*$", piece))
            note(k, "heard", piece.strip())
        row = eng.frame(heard, k <= voiced_until, words, final)
        codes.append((row if row is not None else L.SILENT)[0, 1:])
        eng.fresh.clear()
        for kk, kind, what in eng.events[seen:]:
            if kind != "덩이":
                note(kk, kind, what)
            if kind == "부름":
                # 도구는 1초 뒤에 답한 것으로 친다
                results.append((what, rt_tools.run(what, {"memo": str(root / "memo.jsonl"), "calendar": ""}), kk + round(L.FPS)))
        seen = len(eng.events)
        if eng.full():
            note(eng.k, "한도", "통화 길이 한도 — 새 통화로 넘어간다")
            fresh()
            due, voiced_until, seen, quiet, results = {}, -1, 0, 0, []


if __name__ == "__main__":
    make_fast()
    with torch.inference_mode():
        engine = QwenEngine() if a.qwen else Engine()
    if a.chat:
        chat(engine, Path(a.chat), Path(a.system).read_text().strip() if a.system else "")
    if a.sim:
        for c in a.user_ctx.split(","):
            simulate(engine, Path(a.sim), int(c))
    if a.serve:
        serve(engine)
