"""말 패스가 쉴 때 내는 「조용한 토큰」 표를 만든다 — 엔진이 긴 쉼을 끊을 때(duplex_rt 의 --quiet-codes) 쓴다.

    python quiet_codes.py OUT.json STEM …      (STEM = talk_prune.py --read 가 남긴 keep-….wav / .rows.pt 의 앞 이름)

말 패스는 문장 안에서 쉬다가(「지금은」「네,」 뒤) 침묵에 갇히는 일이 있다. 쉬는 칸의 첫 코드북 토큰은 하나가 아니라 140가지쯤으로
흩어져 있어, 읽힌 소리에서 칸마다 실제 크기를 재고 「그 토큰이 나온 칸이 대개 조용했나」로 표를 만든다.
조용함은 칸 크기 −35dB 아래(갇힌 자리는 −70dB 침묵이거나 −40dB 대의 웅얼거림, 말소리는 −30dB 위).
"""
import json
import sys
from collections import Counter

import numpy as np
import soundfile as sf
import torch

HUSH, SHARE, SEEN = 10 ** (-35 / 20), 0.7, 5

out, stems = sys.argv[1], sys.argv[2:]
quiet, seen, runs = Counter(), Counter(), []
for stem in stems:
    cuts, rows = json.load(open(stem + ".json")), torch.load(stem + ".rows.pt")
    sr = sf.info(stem + ".wav").samplerate
    for cut, r in zip(cuts, rows):
        if r is None:
            continue
        x, _ = sf.read(stem + ".wav", start=round(cut["start"] * sr), stop=round(cut["end"] * sr), dtype="float32")
        hop = len(x) // len(r)
        hushed = np.sqrt(np.mean(x[: hop * len(r)].reshape(len(r), hop) ** 2, 1)) < HUSH
        codes = r[:, 1].tolist()
        runs.append((codes, hushed))
        for code, h in zip(codes, hushed):
            seen[code] += 1
            quiet[code] += int(h)
table = sorted(c for c in seen if seen[c] >= SEEN and quiet[c] / seen[c] >= SHARE)
inside = set(table)
all_quiet, all_loud = sum(quiet.values()), sum(seen.values()) - sum(quiet.values())
# 말하는 자리(실제로는 안 조용한 칸)에서 표의 토큰이 이어진 가장 긴 줄 — 쉼으로 잘못 셀 길이의 위쪽 끝
worst = 0
for codes, hushed in runs:
    run = 0
    for code, h in zip(codes, hushed):
        run = run + 1 if code in inside and not h else 0
        worst = max(worst, run)
json.dump({"codes": table, "db": -35, "share": SHARE, "frames": sum(seen.values())}, open(out, "w"))
print(f"칸 {sum(seen.values())} · 조용한 칸 {all_quiet} · 토큰 {len(seen)}가지 가운데 조용한 토큰 {len(table)}개: 조용한 칸의 "
      f"{sum(quiet[c] for c in table) / all_quiet:.3f} 를 덮고, 말하는 칸의 {sum(seen[c] - quiet[c] for c in table) / all_loud:.4f} 에도 나온다"
      f"(말하는 자리에서 이어진 최대 {worst}칸)")
