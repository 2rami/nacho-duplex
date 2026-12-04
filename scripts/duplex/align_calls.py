"""구운 통화의 조각마다 어절 시각(강제 정렬)과 받아쓰기 오류율을 단다 — 속말 글을 소리 칸에 놓을 자리와 망친 줄 거르기.

    ~/ear-train/venv/bin/python align_calls.py OUT_DIR

render_call.py 가 남긴 segs/<통화>/<번호>.flac(끊기 전 소리)으로 정렬한다. 끊긴 조각은 끊긴 시각 뒤 어절을 spoken=False 로 둔다.
어절 시각은 통화 시간축(초)으로 바꿔 meta 의 segs[i]["words"] 에 넣는다: [{"w", "start", "end", "spoken"}].
받아쓰기는 Qwen3-ASR-1.7B 로 끊기 전 소리를 다시 받아 cer 를 단다 — 나쵸 줄이 글을 빼먹거나 지어낸 판을 거른다.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

sys.path.insert(0, str(Path(__file__).parent))
from textnorm import cer, clean, norm  # noqa: E402

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner

    aligner = Qwen3ForcedAligner.from_pretrained("Qwen/Qwen3-ForcedAligner-0.6B", dtype=torch.bfloat16, device_map="cuda")
    asr = Qwen3ASRModel.from_pretrained("Qwen/Qwen3-ASR-1.7B", dtype=torch.bfloat16, device_map="cuda",
                                        max_new_tokens=256)
    out = Path(a.out)
    for meta_path in sorted(out.glob("call*.json")):
        meta = json.loads(meta_path.read_text())
        # 굽기와 같이 돌며 여러 번 부르니 이미 단 통화는 건너뛴다
        if all("words" in s or not norm(clean(s["text"])) for s in meta["segs"]):
            continue
        seg_dir = out / "segs" / meta_path.stem
        stereo, ssr = sf.read(meta_path.with_suffix(".wav"), dtype="float32")
        for i, s in enumerate(meta["segs"]):
            if "words" in s:
                continue
            seg_file = seg_dir / f"{i:03d}.flac"
            if seg_file.exists():
                x, sr = sf.read(seg_file, dtype="float32")
            else:
                # 조각 파일 없이 구운 판 — 섞은 소리에서 자른다(끊긴 조각은 끊긴 데까지만)
                ch = 0 if s["spk"] == "user" else 1
                x, sr = stereo[int(s["start"] * ssr): int(s["end"] * ssr), ch].copy(), ssr
            x16 = soxr.resample(x, sr, 16000)
            text = clean(s["text"])
            if not norm(text):
                continue
            hyp = asr.transcribe(audio=(x16, 16000), language="Korean")[0].text
            s["asr"], s["cer"] = hyp, round(cer(text, hyp), 3)
            items = aligner.align(audio=(x16, 16000), text=text, language="Korean")[0]
            spoken_until = s["end"] - s["start"]
            s["words"] = [{"w": it.text, "start": round(s["start"] + it.start_time, 3),
                           "end": round(s["start"] + it.end_time, 3),
                           "spoken": bool(it.end_time <= spoken_until + 0.05)} for it in items]
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1))
        bad = [s for s in meta["segs"] if s.get("cer", 0) > 0.15]
        cers = [s["cer"] for s in meta["segs"] if s["spk"] == "nacho" and "cer" in s]
        print(f"{meta_path.stem}: 나쵸 줄 {len(cers)}개 CER 평균 {np.mean(cers):.3f}, 0.15 넘는 조각 {len(bad)}개", flush=True)
        for s in bad:
            print(f"   [{s['spk']}] {clean(s['text'])[:40]!r} → {s['asr'][:40]!r} ({s['cer']})", flush=True)


if __name__ == "__main__":
    main()
