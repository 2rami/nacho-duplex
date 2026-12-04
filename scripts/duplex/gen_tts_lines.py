"""섞어 학습용 나쵸 한국어 줄 — 대본의 나쵸 말을 drama 일꾼(나쵸판)에게 읽혀 (글, 코드)로 모은다.

    python gen_tts_lines.py DIALOGUES.jsonl OUT.pt [--n 800] [--worker http://127.0.0.1:9301]

drama-3 파생 모델(나쵸판 → 전이중판)을 다듬는 재료라 라이선스 IV(b) 의 「다른 모델 학습 금지」에 걸리지 않는다.
너무 길거나(프레임 상한에 걸림) 바로 끝난 줄은 버린다.
"""

import argparse
import json
import random
import time
import urllib.request

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dialogues")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--worker", default="http://127.0.0.1:9301")
    a = ap.parse_args()
    lines = []
    for l in open(a.dialogues):
        for t in json.loads(l)["turns"]:
            for k in ("assistant", "barge_reply", "filler", "interjection"):
                s = t.get(k)
                # 대본 모델이 가끔 대사를 목록으로 낸다 — 글인 것만
                if isinstance(s, str) and 4 <= len(s.strip()) <= 120:
                    s = s.strip()
                    lines.append(s)
    lines = list(dict.fromkeys(lines))
    random.Random(0).shuffle(lines)
    out, t0 = [], time.time()
    for i, text in enumerate(lines[: a.n]):
        body = json.dumps({"text": text, "voice": "nacho", "max_frames": 700, "seed": i}).encode()
        req = urllib.request.Request(f"{a.worker}/gen", body, {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=600))
        if "error" in r or r["finish"] != "eos" or len(r["codes"][0]) < 10:
            continue
        out.append({"text": text, "codes": torch.tensor(r["codes"], dtype=torch.short), "lang": "ko"})
        if (i + 1) % 50 == 0:
            secs = sum(o["codes"].shape[1] for o in out) / 21.53
            print(f"{i + 1}/{a.n} 줄 · 남김 {len(out)} · 소리 {secs / 60:.1f}분 · {time.time() - t0:.0f}초", flush=True)
            torch.save(out, a.out)
    torch.save(out, a.out)
    print(f"끝: {len(out)}줄 → {a.out}", flush=True)


if __name__ == "__main__":
    main()
