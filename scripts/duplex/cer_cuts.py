"""이어 붙인 소리(talk_prune.py 의 keep-*.wav + 같은 이름 .json)를 문장마다 잘라 받아쓰고 글자 오류율을 낸다.

    python cer_cuts.py http://127.0.0.1:8025 OUT/keep-256 OUT/keep-128 …     (귀가 있는 기계에서 — DGX Spark 의 ear6 asr_server)

문장마다 받아쓴 글은 같은 이름 .heard.json 에 남긴다(어디가 빠졌는지 볼 때). 판끼리 견주는 값이다: 숫자를 한글로 적은 대사(「네 시 이십 분」)는 귀가 「4시 20분」으로 적어 어느 판에서나 틀린 것으로 센다.
"""
import io
import json
import re
import sys
import urllib.request

import numpy as np
import soundfile as sf
import soxr


def plain(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z가-힣]", "", text)


def distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def hear(url: str, x: np.ndarray, sr: int) -> str:
    """ear6 asr_server 의 /transcribe — 엔진의 귀(rt_ears.Ear6.ask)와 같은 꼴(16kHz 한 줄 WAV, 글은 plain 칸)"""
    wav = io.BytesIO()
    sf.write(wav, soxr.resample(x, sr, 16000), 16000, format="WAV", subtype="PCM_16")
    req = urllib.request.Request(url + "/transcribe", data=wav.getvalue(), headers={"Content-Type": "audio/wav"})
    plain_text = json.load(urllib.request.urlopen(req, timeout=120)).get("plain", "")
    # 화자 표시(‹주›)와 말 아닌 소리([잡음])는 뺀다
    return re.sub(r"‹[^›]*›|\[[^\]]*\]", " ", plain_text)


url = sys.argv[1]
for stem in sys.argv[2:]:
    x, sr = sf.read(stem + ".wav", dtype="float32")
    wrong = total = bad = 0
    worst = []
    for cut in json.load(open(stem + ".json")):
        got = hear(url, x[round(cut["start"] * sr): round(cut["end"] * sr)], sr)
        e, n = distance(plain(cut["text"]), plain(got)), max(len(plain(cut["text"])), 1)
        wrong, total, bad = wrong + e, total + n, bad + (e / n > 0.3)
        worst.append((round(e / n, 2), cut["text"], got))
    json.dump([{"rate": r, "text": t, "heard": g.strip()} for r, t, g in worst], open(stem + ".heard.json", "w"), ensure_ascii=False, indent=1)
    print(f"{stem.rsplit('/', 1)[-1]}: 문장 {len(worst)} · 글자 오류율 {wrong / total:.3f} · 크게 틀린 문장 {bad}", flush=True)
    for rate, text, got in sorted(worst, reverse=True)[:2]:
        print(f"   {rate} | {text} → {got}", flush=True)
