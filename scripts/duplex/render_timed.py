"""진짜 대화(yt_speakers 대본)의 박자 그대로 두 목소리로 다시 굽는다 — 한쪽은 나쵸, 다른 쪽은 바탕판 사람 목소리.

    python render_timed.py DIALOG.json OUT_DIR --nacho 여진구 --id 9001 --worker http://127.0.0.1:9301 \
        --user-worker http://127.0.0.1:9302 --asr http://127.0.0.1:9303

상황극 굽기(render_call)는 말 사이 틈을 정해 둔 분포로 뽑아 「사람 말 끝 → 나쵸 시작」이 0.23~0.49초에 몰린다.
진짜 대화의 겹쳐 말하기·맞장구·뜸을 그대로 가져오려고, 차례를 어절 틈(PIECE_GAP 넘는 곳)에서 MAX_PIECE 초 안쪽 조각으로
나눠 조각마다 원래 시작 시각에 놓고, 구운 길이가 원래 말한 길이와 다르면 STRETCH 배 안에서 박자만 맞춘다(ffmpeg atempo).
대본은 차례 경계에서 CHUNK 초 안쪽 덩어리로 끊어 덩어리마다 통화 하나(call<id+k>-real)로 굽는다 — build_duplex 는 망친 줄이
하나라도 있으면 통화를 통째로 빼서, 30분짜리 한 통화면 거의 다 날아간다.
영상 소리는 학습에 넣지 않는다. 결과 꼴은 render_call 과 같아 align_calls·build_duplex 를 그대로 쓴다.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import render_call  # noqa: E402
from render_call import SR, Call, save, speakable  # noqa: E402
from textnorm import norm  # noqa: E402

PIECE_GAP = 0.35
MAX_PIECE = 10.0
STRETCH = (0.8, 1.25)
CHUNK = 150.0
LEAD_IN = 0.4
# 진짜 대화 글은 「어」「음」·더듬기·끊긴 말이 많아 소리가 멀쩡해도 받아쓰기와 어긋난다 — 상황극 관문(0.15, 3·5번)이면 덩어리마다
# 다시 굽기가 15~50번이라 덩어리 하나에 40~110분 걸렸다. 사람 쪽은 입력으로만 쓰는 소리라 한 번만 굽는다
render_call.MAX_CER = 0.3
render_call.TRIES = {"nacho": 2, "base": 1}


def pieces(turn: dict) -> list[list[dict]]:
    out, cur = [], []
    for w in turn["words"]:
        if cur and (w["start"] - cur[-1]["end"] > PIECE_GAP and w["end"] - cur[0]["start"] > 2.0
                    or w["end"] - cur[0]["start"] > MAX_PIECE):
            out.append(cur)
            cur = []
        cur.append(w)
    return out + [cur] * bool(cur)


def chunks(turns: list[dict]) -> list[list[dict]]:
    out = []
    for t in turns:
        if not out or t["start"] - out[-1][0]["start"] > CHUNK:
            out.append([])
        out[-1].append(t)
    return out


def fit(x: np.ndarray, seconds: float) -> np.ndarray:
    """구운 소리를 원래 말한 길이에 STRETCH 배 안에서 맞춘다 — 음높이는 그대로."""
    tempo = float(np.clip(len(x) / SR / max(seconds, 0.2), *STRETCH))
    if abs(tempo - 1) < 0.03:
        return x
    p = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
                        "-filter:a", f"atempo={tempo:.4f}", "-f", "f32le", "pipe:1"],
                       input=x.astype(np.float32).tobytes(), capture_output=True, check=True)
    return np.frombuffer(p.stdout, np.float32).copy()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dialog")
    p.add_argument("out")
    p.add_argument("--nacho", required=True, help="나쵸 목소리로 구울 쪽 이름(대본의 spk)")
    p.add_argument("--id", type=int, required=True, help="첫 덩어리 번호 — 덩어리마다 하나씩 는다")
    p.add_argument("--worker", default="http://127.0.0.1:9301")
    p.add_argument("--user-worker", default="")
    p.add_argument("--asr", default="")
    p.add_argument("--history", default="dialog")
    a = p.parse_args()
    d = json.loads(Path(a.dialog).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k, part in enumerate(chunks(d["turns"])):
        cid = a.id + k
        name = f"call{cid:04d}-real"
        if (out / f"{name}.json").exists():
            continue
        shift = part[0]["start"] - LEAD_IN
        try:
            call = Call(a, random.Random(cid), cid)
            for t in part:
                for ws in pieces(t):
                    text = speakable(" ".join(p for p in (w.get("p", w["w"]) for w in ws) if p))
                    if not norm(text):
                        continue
                    nacho = t["spk"] == a.nacho
                    audio, _ = call.nacho_say(text) if nacho else call.user_say(text)
                    call.add("nacho" if nacho else "user", text, fit(audio, ws[-1]["end"] - ws[0]["start"]),
                             ws[0]["start"] - shift, "real")
            save(call, out, name, {"id": cid, "topic": f"{Path(a.dialog).stem} {shift:.0f}초~ · 나쵸={a.nacho}",
                                   "history": a.history})
        except Exception as e:  # noqa: BLE001 — 덩어리 하나가 영상 전체 굽기를 멈추지 않게
            print(f"{name}: 건너뜀 {type(e).__name__}: {str(e)[:120]}", flush=True)


if __name__ == "__main__":
    main()
