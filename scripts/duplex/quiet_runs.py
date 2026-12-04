"""읽힌 소리(talk_prune.py --read 의 keep-….wav + .json)에서 조용한 줄이 얼마나 길게 이어지고 그 뒤 말이 다시 나오는지 센다.

    python quiet_runs.py STEM …      (귀가 필요 없다 — 소리 크기만 본다)

말 패스는 문장 안에서 쉬다가 침묵에 갇히는 일이 있다. 글자 오류율(cer_cuts.py)은 「끝내 못 읽은 글」만 잡고, 1~3초 쉬었다가 돌아온
죽은 침묵은 안 잡는다 — 엔진의 쉼 끊기(duplex_rt 의 --quiet-codes)를 켜고 끈 것을 견줄 땐 이걸 같이 본다.
조용함은 칸(2,048 샘플) 크기 −35dB 아래. 한 줄에 「침묵이 1.1초(24칸) 넘게 낀 글 수 · 끝까지 안 돌아온 침묵 수」와 돌아온 침묵의 길이 분포.
"""
import json
import sys

import numpy as np
import soundfile as sf

HOP, HUSH = 2048, 10 ** (-35 / 20)
BINS = [(12, 16), (16, 20), (20, 24), (24, 32), (32, 44), (44, 65), (65, 110), (110, 0)]

for stem in sys.argv[1:]:
    cuts = json.load(open(stem + ".json"))
    sr = sf.info(stem + ".wav").samplerate
    back, never, texts = [], 0, 0
    for cut in cuts:
        x, _ = sf.read(stem + ".wav", start=round(cut["start"] * sr), stop=round(cut["end"] * sr), dtype="float32")
        n = len(x) // HOP
        loud = np.sqrt(np.mean(x[: n * HOP].reshape(n, HOP) ** 2, 1)) > HUSH
        run, long = 0, False
        for k, v in enumerate(loud):
            if not v:
                run += 1
                continue
            if run >= 12 and k > run:
                back.append(run)
                long = long or run >= 24
            run = 0
        # 끝에 남은 긴 침묵은 끝(EOS)을 못 내고 한도까지 간 것
        if run >= 100:
            never += 1
            long = True
        texts += long
    spread = " ".join(f"{a}~{b or ''}:{sum(a <= r and (not b or r < b) for r in back)}" for a, b in BINS)
    print(f"{stem.rsplit('/', 1)[-1]}: 침묵이 1.1초 넘게 낀 글 {texts}/{len(cuts)} · 끝까지 안 돌아온 침묵 {never} · 돌아온 침묵의 길이(칸:번) {spread}")
