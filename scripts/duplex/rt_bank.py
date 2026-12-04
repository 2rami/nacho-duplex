"""사람 없이 하는 통화 시험(rt_talk.py)의 대사를 미리 뽑는다 — 통화 서버의 /tts(엔진의 말 패스 = 나쵸 목소리)로 읽히고 ear6 로 받아써 본다.

    python rt_bank.py http://127.0.0.1:8799/t/TOKEN LINES.txt DIR/bank [--ear http://127.0.0.1:8023]

LINES.txt 는 줄마다 「이름|대사」. 받아쓴 글이 대사와 어긋나면(짧은 말은 말 패스가 잘못 읽기도 한다) 세 번까지 다시 뽑는다.
"""
import argparse
import io
import json
import re
import sys
import urllib.request
import wave
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

sys.path.insert(0, str(Path(__file__).parent))
from textnorm import cer, mismatched  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("server"), ap.add_argument("lines"), ap.add_argument("out")
ap.add_argument("--ear", default="http://127.0.0.1:8023")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def heard(x: np.ndarray, sr: int) -> str:
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes((np.clip(soxr.resample(x, sr, 16000), -1, 1) * 32767).astype("<i2").tobytes())
    req = urllib.request.Request(a.ear + "/transcribe", data=b.getvalue(), headers={"Content-Type": "audio/wav"})
    with urllib.request.urlopen(req, timeout=30) as r:
        text = json.load(r).get("plain", "")
    # ear6 는 글 앞에 화자 표시(‹주›)를 붙인다
    return re.sub(r"‹[^›]*›", " ", text).strip()


for row in Path(a.lines).read_text().splitlines():
    if "|" not in row:
        continue
    name, text = (s.strip() for s in row.split("|", 1))
    best = None
    for _ in range(3):
        req = urllib.request.Request(a.server + "/tts", data=text.encode(), method="POST")
        with urllib.request.urlopen(req, timeout=120) as r:
            wav = r.read()
        x, sr = sf.read(io.BytesIO(wav), dtype="float32")
        got = heard(x, sr)
        if best is None or cer(text, got) < best[0]:
            best = (cer(text, got), wav, got, len(x) / sr)
        if not mismatched(text, got, 0.15):
            break
    (out / f"{name}.wav").write_bytes(best[1])
    print(f"{name}: {best[3]:.1f}초 · {text!r} → {best[2]!r}{'' if not mismatched(text, best[2], 0.15) else '  ← 어긋남'}", flush=True)
