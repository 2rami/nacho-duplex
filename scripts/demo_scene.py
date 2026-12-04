"""질문 wav 를 두뇌에 0.6초 틱으로 흘리고, 두뇌가 정한 말을 나쵸 목소리로 읽혀 한 시간축에 놓는다(왼쪽 사람·오른쪽 나쵸).
GPT-Live 측정(glive_probe.py)과 같은 장면·같은 wav 로 맞대 보려는 것이다.

    python demo_scene.py BRAIN_URL OUT_DIR NAME Q.wav "질문 글" [--barge B.wav "끼어들 글"] [--seconds 16]

받아쓰기는 흉내 낸다: wav 의 소리 구간에 어절을 음절 수대로 나눠 놓고 어절이 끝난 0.3초 뒤에 들린 것으로 친다.
나쵸 소리는 문장이 끝나면(또는 두뇌가 듣기로 돌아서면) 그 문장을 읽혀, 흘림 첫 소리 지연 0.45초 뒤부터 앞 소리에 이어 붙인다.
끼어든 말이 시작되고 0.3초 뒤에는 나쵸 소리를 끊고, 아직 안 나온 문장은 버린다.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from eval_closed import SYSTEMS, Brain  # noqa: E402

SR = 24_000
TICK = 0.6
ASR_LAG = 0.3
TTS_FIRST = 0.45
BRAIN_MS = 0.3
NACHO = "http://127.0.0.1:9115/v1/audio/speech"


def load(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    if sr != SR:
        x = np.interp(np.arange(int(len(x) * SR / sr)) * sr / SR, np.arange(len(x)), x).astype(np.float32)
    return x


def voiced(x: np.ndarray) -> tuple[float, float]:
    v = np.flatnonzero(np.abs(x) > 0.1 * np.abs(x).max())
    return v[0] / SR, v[-1] / SR


def word_times(text: str, t0: float, t1: float) -> list[tuple[str, float]]:
    """어절마다 (어절, 들린 시각)."""
    words = text.split()
    syl = [max(1, len(re.findall(r"[가-힣]", w))) for w in words]
    total = sum(syl)
    out, acc = [], 0
    for w, s in zip(words, syl):
        acc += s
        out.append((w, t0 + (t1 - t0) * acc / total + ASR_LAG))
    return out


def nacho(text: str) -> np.ndarray:
    req = urllib.request.Request(NACHO, json.dumps({"input": text}).encode(), {"Content-Type": "application/json"})
    x, sr = sf.read(io.BytesIO(urllib.request.urlopen(req, timeout=300).read()), dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    return np.interp(np.arange(int(len(x) * SR / sr)) * sr / SR, np.arange(len(x)), x).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("name")
    ap.add_argument("q")
    ap.add_argument("q_text")
    ap.add_argument("--barge", nargs=2, metavar=("WAV", "TEXT"))
    ap.add_argument("--seconds", type=float, default=16)
    ap.add_argument("--q-at", type=float, default=0.6)
    ap.add_argument("--template", default="chatml")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    q = load(a.q)
    qv0, qv1 = voiced(q)
    q_end = a.q_at + qv1
    heard_at = word_times(a.q_text, a.q_at + qv0, a.q_at + qv1)
    user = np.zeros(int((a.seconds + 30) * SR), np.float32)
    user[int(a.q_at * SR): int(a.q_at * SR) + len(q)] += q
    barge = load(a.barge[0]) if a.barge else None
    barge_at = None

    brain = Brain(a.url, SYSTEMS["brain"], a.template)
    clips: list[tuple[float, np.ndarray, str, bool]] = []  # (시작 시각, 소리, 글, 끼어들기 전에 만듦)
    play_end = 0.0
    buf: list[str] = []
    cut_at = None
    ticks = []

    def flush(t_ready: float) -> None:
        nonlocal play_end
        text = " ".join(buf).strip()
        buf.clear()
        if not text:
            return
        audio = nacho(text)
        start = max(t_ready + TTS_FIRST, play_end)
        pre = cut_at is None or t_ready < cut_at  # 끼어들기 전에 만든 말은 끊긴다
        clips.append((start, audio, text, pre))
        play_end = start + len(audio) / SR

    for k in range(int(a.seconds / TICK)):
        t = k * TICK
        if barge is not None and barge_at is None and clips and t >= clips[0][0] + 2.0:
            barge_at = t
            bv0, bv1 = voiced(barge)
            user[int(t * SR): int(t * SR) + len(barge)] += barge
            heard_at += word_times(a.barge[1], t + bv0, t + bv1)
            cut_at = t + bv0 + 0.3
            play_end = min(play_end, cut_at)
        frag = " ".join(w for w, ht in heard_at if t <= ht < t + TICK) or "<no voice>"
        said, p_listen, ms = brain.step(frag)
        ticks.append({"t": round(t, 2), "heard": frag, "said": said, "p_listen": round(p_listen, 3), "ms": round(ms)})
        t_ready = t + TICK + BRAIN_MS
        if not said.startswith("<"):
            buf.append(said)
            if re.search(r"[.?!]$", said):
                flush(t_ready)
        elif buf:
            flush(t_ready)
    if buf:
        flush(len(ticks) * TICK)

    model = np.zeros_like(user)
    first = None
    kept = []
    for start, audio, text, pre in clips:
        seg = audio
        if pre and cut_at is not None:
            if start >= cut_at:
                continue
            seg = audio[: int((cut_at - start) * SR)]
        i = int(start * SR)
        model[i: i + len(seg)] += seg[: len(model) - i]
        kept.append((start, seg, text))
        if first is None and start > q_end:
            first = start
    end = max(int((a.seconds + 1) * SR), int(max([s + len(x) / SR for s, x, _ in kept] or [0]) * SR) + SR // 2)
    sf.write(out / f"{a.name}.wav", np.stack([user[:end], model[:end]], 1), SR)
    summary = {"scene": a.name, "question_end_s": round(q_end, 2),
               "first_voice_after_question_s": None if first is None else round(first - q_end, 2),
               "barge_at_s": barge_at, "said": [{"start": round(s, 2), "end": round(s + len(x) / SR, 2), "text": t} for s, x, t in kept],
               "tick_ms_median": int(np.median([t["ms"] for t in ticks]))}
    (out / f"{a.name}.json").write_text(json.dumps({"summary": summary, "ticks": ticks}, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
