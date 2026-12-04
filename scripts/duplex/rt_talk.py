"""사람 없이 전이중 통화를 해 본다 — 통화 서버에 마이크 대신 붙어, 시키는 대사를 그때그때 흘려 넣고 나쵸가 한 말을 적는다.

    python rt_talk.py ws://127.0.0.1:8799/t/TOKEN/ws?gain=0&ear=stream DIR    # 통화를 열어 둔다(DIR/stop 이 생기면 끊는다)
    echo 대사이름 > DIR/say-3.txt                                              # DIR/bank/대사이름.wav 를 지금 말한다
    echo "하고 싶은 말" > DIR/say-4.txt                                        # 그 이름의 wav 가 없으면 글로 보고 그 자리에서 뽑아 말한다

대사는 서버의 /tts(엔진의 말 패스 = 나쵸 목소리)로 뽑는다. 통화 중에도 나쵸가 쉴 때는 뽑을 수 있다(1~2초). 나쵸가 말하는 중에 끼어들
대사(「잠깐만」)는 그때 못 뽑으니 미리 DIR/bank 에 둔다(rt_bank.py).
무엇을 언제 말할지는 밖(에이전트)이 나쵸의 대답을 보고 고른다. 사건은 DIR/log.jsonl 에 통화 초와 함께 쌓인다:
보냄(내 대사 시작)·보냄끝·heard(나쵸가 받아쓴 내 말)·said(나쵸가 한 말)·cut(나쵸가 멈춤)·end(나쵸 말 끝).
"""
import io
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from websockets.sync.client import connect

RATE, BLOCK = 16000, 640
url, root = sys.argv[1], Path(sys.argv[2])
ws = connect(url, max_size=None, open_timeout=10)
t0 = time.time()
log = open(root / "log.jsonl", "a")
lock = threading.Lock()


def note(ev: str, text: str = "") -> None:
    with lock:
        log.write(json.dumps({"t": round(time.time() - t0, 2), "ev": ev, "text": text}, ensure_ascii=False) + "\n")
        log.flush()


def listen() -> None:
    try:
        for msg in ws:
            if isinstance(msg, str):
                e = json.loads(msg)
                note(e.get("type", "?"), e.get("text", ""))
    except Exception as e:  # noqa: BLE001  (서버가 통화를 끊으면 여기로 온다)
        note("끊김", type(e).__name__)


TTS = url.replace("ws://", "http://").split("/ws")[0] + "/tts"
ready: list[tuple[str, np.ndarray]] = []


def fetch(text: str) -> None:
    """글을 나쵸 목소리로 뽑아 대사 줄에 올린다 — 뽑는 동안에도 침묵은 계속 흘러야 해서 따로 돈다."""
    wav = root / "bank" / f"{text}.wav"
    if wav.exists():
        data = wav.read_bytes()
    else:
        for _ in range(20):
            t = time.time()
            try:
                with urllib.request.urlopen(urllib.request.Request(TTS, data=text.encode(), method="POST"), timeout=60) as r:
                    data = r.read()
                break
            except urllib.error.HTTPError:
                # 나쵸가 말하는 중이면 못 뽑는다 — 말을 마칠 때까지 기다린다
                time.sleep(0.5)
        else:
            note("못뽑음", text)
            return
        # 대사를 뽑는 동안 서버는 통화 칸을 못 돌려 그만큼 밀린다(통화와 같은 실에서 뽑는다). 밀린 채 대사를 흘리면 서버가 실시간보다
        # 빨리 따라잡는 사이 받아쓰기 글만 제 시각에 와, 엔진이 「소리는 이어지는데 글이 2.5초 없다」로 보고 말 도중에 대답을 열었다
        # (「오늘」만 듣고 대답). 사람 마이크엔 없는 일이라, 따라잡을 틈을 주고 흘린다
        time.sleep(time.time() - t + 0.5)
    x, sr = sf.read(io.BytesIO(data), dtype="float32")
    ready.append((text, soxr.resample(x, sr, RATE)))


threading.Thread(target=listen, daemon=True).start()
line, at, done = np.zeros(0, np.float32), 0, set()
sent = 0
while not (root / "stop").exists():
    for f in sorted(root.glob("say-*.txt")):
        if f.name not in done:
            done.add(f.name)
            threading.Thread(target=fetch, args=(f.read_text().strip(),), daemon=True).start()
    if ready:
        # 하던 말이 있어도 새 대사로 바꾼다 — 끼어들기 시험은 나쵸가 말하는 중에 대사를 넣는 것이다
        name, line = ready.pop(0)
        at = 0
        note("보냄", name)
    block = line[at: at + BLOCK]
    if at < len(line) <= at + BLOCK:
        note("보냄끝")
    at += BLOCK
    block = np.concatenate((block, np.zeros(BLOCK - len(block), np.float32)))
    try:
        ws.send((np.clip(block, -1, 1) * 32767).astype("<i2").tobytes())
    except Exception:  # noqa: BLE001
        break
    sent += BLOCK
    # 보낸 소리 길이를 벽시계에 맞춘다 — 마이크처럼 실시간으로
    time.sleep(max(0.0, t0 + sent / RATE - time.time()))
note("닫음")
ws.close()
