"""실제 사람 말소리(공개 한국어 말소리)를 「나쵸는 조용하고 사람만 말하는 통화」로 엮는다 — 모델 안 귀가 TTS 가 아닌 목소리를 배우게.

    HF_HUB_OFFLINE=1 asrvenv/bin/python speech_calls.py train OUT_DIR   # zeroth-korean train + FLEURS ko train·dev
    HF_HUB_OFFLINE=1 asrvenv/bin/python speech_calls.py test OUT_DIR    # zeroth test·FLEURS ko test 각 200문장(ear_eval 과 같은 문장)

구운 통화(private/calls)와 같은 꼴(두 채널 wav + segs 에 어절 시각)이라 build_duplex 가 그대로 받는다. 어절 시각은 align_calls 와 같은
Qwen3-ForcedAligner. 문장 사이는 0.4~1.2초 쉬고 통화 하나를 90초 안팎으로 묶는다. 학습 통화 번호는 20 의 배수를 피하고(평가로 빠지지 않게),
시험 통화는 20 의 배수만 쓴다. 공개 재료(CC BY)는 노드 안에만 둔다.
"""
import argparse
import io
import json
import random
import re
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

HUB = Path("/data/cache/huggingface/hub")
SR, CALL_SECONDS = 44100, 90.0

p = argparse.ArgumentParser()
p.add_argument("split", choices=["train", "test"])
p.add_argument("out")
p.add_argument("--n-test", type=int, default=200)
args = p.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)


def fleurs(part: str):
    root = next((HUB / "datasets--google--fleurs/snapshots").glob("*/data/ko_kr"))
    texts = {}
    for line in (root / f"{part}.tsv").read_text().splitlines():
        cols = line.split("\t")
        texts[cols[1]] = cols[2]
    with tarfile.open(root / f"audio/{part}.tar.gz") as tar:
        for m in tar:
            name = Path(m.name).name
            if m.isfile() and name in texts:
                x, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32")
                yield x, sr, texts[name]


def zeroth(part: str):
    import pyarrow.parquet as pq

    for path in sorted((next((HUB / "datasets--Bingsu--zeroth-korean/snapshots").glob("*/data"))).glob(f"{part}-*.parquet")):
        for r in pq.read_table(path).to_pylist():
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            yield x, sr, r["text"]


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


if args.split == "train":
    utts = list(zeroth("train")) + list(fleurs("train")) + list(fleurs("dev"))
    ids = (i for i in range(30001, 10 ** 6) if i % 20)
else:
    utts = list(fleurs("test"))[: args.n_test] + list(zeroth("test"))[: args.n_test]
    ids = iter(range(40000, 10 ** 6, 20))
random.Random(0).shuffle(utts)
print("문장", len(utts), f"· {sum(len(x) / sr for x, sr, _ in utts) / 3600:.1f}시간", flush=True)

from qwen_asr import Qwen3ForcedAligner  # noqa: E402

aligner = Qwen3ForcedAligner.from_pretrained("Qwen/Qwen3-ForcedAligner-0.6B", dtype=torch.bfloat16, device_map="cuda")
rng = random.Random(1)
call, segs, t = [np.zeros(int(0.5 * SR), np.float32)], [], 0.5


def flush():
    global call, segs, t
    if not segs:
        return
    cid = next(ids)
    user = np.concatenate(call)
    stereo = np.stack((user, np.zeros_like(user)), 1)
    name = f"call{cid:05d}-speech"
    sf.write(out / f"{name}.wav", stereo, SR, subtype="PCM_16")
    meta = {"id": cid, "topic": "real-speech", "history": "real-speech", "seconds": len(user) / SR, "gen_s": 0, "retries": 0, "segs": segs}
    (out / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    call, segs, t = [np.zeros(int(0.5 * SR), np.float32)], [], 0.5


for n, (x, sr, text) in enumerate(utts):
    text = clean(text)
    if not text or len(x) / sr > 25:
        continue
    x16 = soxr.resample(x, sr, 16000)
    items = aligner.align(audio=(x16, 16000), text=text, language="Korean")[0]
    if not items:
        continue
    x44 = soxr.resample(x, sr, SR).astype(np.float32)
    segs.append({"spk": "user", "text": text, "kind": "speech", "start": round(t, 3), "end": round(t + len(x44) / SR, 3), "cut": False,
                 "events": [], "words": [{"w": it.text, "start": round(t + it.start_time, 3), "end": round(t + it.end_time, 3), "spoken": True}
                                         for it in items]})
    gap = rng.uniform(0.4, 1.2)
    call += [x44, np.zeros(int(gap * SR), np.float32)]
    t += len(x44) / SR + gap
    if t >= CALL_SECONDS:
        flush()
    if n % 1000 == 0:
        print(f"{n}/{len(utts)}", flush=True)
flush()
print("SPEECH-CALLS-DONE", len(list(out.glob("call*.json"))), flush=True)
