"""lane_test.py 가 남긴 wav 를 받아쓰기해 무리(fish·grad·inf)별 오류율을 낸다.

    asrvenv/bin/python lane_asr.py OUT_DIR
"""
import sys
from collections import defaultdict
from pathlib import Path

import soundfile as sf
import soxr
import torch
from qwen_asr import Qwen3ASRModel

sys.path.insert(0, str(Path(__file__).parent))
from textnorm import cer  # noqa: E402

TEXT = "잠깐만요, 내일 오후 일정 한번 확인해 볼게요. 세 시에 회의가 하나 있네요."
asr = Qwen3ASRModel.from_pretrained("Qwen/Qwen3-ASR-1.7B", dtype=torch.bfloat16, device_map="cuda")
groups = defaultdict(list)
for f in sorted(Path(sys.argv[1]).glob("*.wav")):
    x, sr = sf.read(f, dtype="float32")
    hyp = asr.transcribe(audio=(soxr.resample(x, sr, 16000), 16000), language="Korean")[0].text
    c = cer(TEXT, hyp)
    groups[f.stem.rstrip("0123456789")].append(c)
    print(f"{f.stem}: {len(x) / sr:.1f}초 cer {c:.2f} | {hyp}", flush=True)
for g, cs in groups.items():
    print(f"== {g}: 평균 cer {sum(cs) / len(cs):.2f}, 0.15 넘음 {sum(c > 0.15 for c in cs)}/{len(cs)}")
