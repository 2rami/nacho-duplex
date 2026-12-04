"""이미 묶은 학습 묶음(.pt)의 사람 말 글(heard_events)만 다시 만든다 — 소리 코드는 그대로 둔다.

    python patch_heard.py SAMPLES.pt CALLS_DIR OUT.pt CKPT_DIR

build_duplex.heard_pieces 가 원문의 띄어쓰기·문장부호를 되살리게 고친 뒤(2026-12-01), 50시간짜리 옛 묶음을 다시 인코딩하지 않으려고 쓴다.
칸(시각)은 묶음에 있던 값을 그대로 둔다 — 묶을 때 차례를 늦춘(retime) 시각이라 통화 json 의 시각과 다르다.
조각 수나 글자가 묶음과 안 맞는 통화는 손대지 않고 센다.
"""
import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from build_duplex import SPEAKER, heard_events
from textnorm import squash

ap = argparse.ArgumentParser()
ap.add_argument("samples"), ap.add_argument("calls"), ap.add_argument("out"), ap.add_argument("ckpt")
a = ap.parse_args()
tok = Tokenizer.from_file(str(Path(a.ckpt) / "tokenizer.json"))
user = tok.token_to_id(SPEAKER["user"])


def letters(ids: list[int]) -> str:
    return squash(tok.decode([i for i in ids if i != user]))


samples = torch.load(a.samples)
patched = changed = skipped = 0
for s in samples:
    meta = Path(a.calls) / f"{s['name']}.json"
    new = heard_events(tok, json.loads(meta.read_text())["segs"], 1.0) if meta.exists() else None
    old = s["heard_events"]
    if new is None or len(new) != len(old) or any(letters(o[1]) != letters(n[1]) for o, n in zip(old, new)):
        skipped += 1
        continue
    changed += sum(o[1] != n[1] for o, n in zip(old, new))
    s["heard_events"] = [(o[0], n[1]) for o, n in zip(old, new)]
    patched += 1
torch.save(samples, a.out)
print(f"통화 {len(samples)} · 고친 통화 {patched} · 못 맞춰 둔 통화 {skipped} · 글이 바뀐 조각 {changed} → {a.out}", flush=True)
