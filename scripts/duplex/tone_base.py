"""연기 지시를 바탕 drama-3 는 얼마나 따르나 — 나쵸판(목소리를 무게에 구운 것)과 견줄 소리를 굽는다.

    python tone_base.py http://127.0.0.1:9301 LIKE.json OUT_DIR 이름=[지시] …      (drama 일꾼이 떠 있어야 한다 — mps_workers.sh)

LIKE.json(talk_prune.py --read 가 남긴 문장 목록)의 문장을 바탕판에 나쵸 목소리 참조를 주고 읽힌다. 참조는 같은 일꾼의 나쵸판이
지시 없이 읽은 문장 둘이다. OUT_DIR/base.wav·base-이름.wav 와 같은 이름 .json(talk_prune 과 같은 꼴)을 남긴다 — tone_ear.py 로 듣는다.
"""
import base64
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

SR, GAP = 44100, 0.5
REFS = ["네, 알겠어요. 내일 오전 열 시에 회의가 있고, 오후에는 일정이 없어요.", "오늘 서울은 대체로 맑고, 낮에는 조금 따뜻하대요."]


def gen(url: str, **body) -> dict:
    req = urllib.request.Request(url + "/gen", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))


url, like, out, tags = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4:]
out.mkdir(parents=True, exist_ok=True)
texts = [cut["text"] for cut in json.load(open(like))]
refs = [{"text": text, "codes": gen(url, text=text, voice="nacho", seed=1)["codes"]} for text in REFS]
for name, tag in [("", "")] + [t.split("=", 1) for t in tags]:
    sound, cuts, at, ends = [], [], 0.0, Counter()
    for k, text in enumerate(texts):
        got = gen(url, text=f"{tag} {text}".strip(), voice="base", refs=refs, seed=k)
        x = np.frombuffer(base64.b64decode(got["wav"]), np.int16)
        ends[got["finish"]] += 1
        cuts.append({"text": text, "start": round(at, 3), "end": round(at + len(x) / SR, 3)})
        sound += [x, np.zeros(int(GAP * SR), np.int16)]
        at += len(x) / SR + GAP
    stem = "base" + (f"-{name}" if name else "")
    sf.write(out / f"{stem}.wav", np.concatenate(sound), SR)
    (out / f"{stem}.json").write_text(json.dumps(cuts, ensure_ascii=False))
    print(f"읽힘 {stem} · 문장 {len(cuts)} · 끝난 꼴 {dict(ends)} · 길이 합 {at:.0f}초", flush=True)
