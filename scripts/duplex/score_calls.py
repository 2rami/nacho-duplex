"""두 채널 통화의 나쵸 줄이 나쵸 목소리인지 잰다 — 앞선 목소리 모델 평가와 같은 WeSpeaker 앵커 중심 코사인.

    docker exec nachovoice python /work/duplex/score_calls.py /work/duplex/out

나쵸 채널(오른쪽)에서 조각마다 잘라 잰다. 1초 안 되는 맞장구는 화자 임베딩이 흔들려 따로 센다.
history 모드(none·self·dialog)별 평균을 내 맥락을 준 것이 목소리를 흐리는지 본다.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
import soundfile as sf
import soxr
import torch
from huggingface_hub import hf_hub_download
from onnx2torch import convert

sys.path.insert(0, "/work/src")
import kaldi_fbank as kaldi  # noqa: E402

spk = convert(onnx.load(hf_hub_download("Wespeaker/wespeaker-voxceleb-resnet293-LM",
                                        "voxceleb_resnet293_LM.onnx"))).cuda().eval()
anchor = np.load("/work/anchor_centroid.npy")


def embed(a: np.ndarray, sr: int) -> np.ndarray:
    w = torch.from_numpy(soxr.resample(a, sr, 16000)).unsqueeze(0) * (1 << 15)
    f = kaldi.fbank(w, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0,
                    sample_frequency=16000, window_type="hamming", use_energy=False)
    with torch.inference_mode():
        e = spk((f - f.mean(0)).unsqueeze(0).cuda()).float().cpu().numpy()[0]
    return e / np.linalg.norm(e)


out = Path(sys.argv[1])
by_mode = defaultdict(lambda: {"long": [], "short": [], "user": []})
for meta_path in sorted(out.glob("call*.json")):
    meta = json.loads(meta_path.read_text())
    audio, sr = sf.read(meta_path.with_suffix(".wav"), dtype="float32")
    rows = []
    for s in meta["segs"]:
        ch = 1 if s["spk"] == "nacho" else 0
        piece = audio[int(s["start"] * sr): int(s["end"] * sr), ch]
        if len(piece) < 0.4 * sr:
            continue
        sim = round(float(embed(piece, sr) @ anchor), 3)
        s["sim"] = sim
        key = "user" if s["spk"] == "user" else ("long" if len(piece) >= sr else "short")
        by_mode[meta["history"]][key].append(sim)
        rows.append(s)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    nacho = [s["sim"] for s in rows if s["spk"] == "nacho"]
    print(f"{meta_path.stem}: 나쵸 조각 {len(nacho)}개 평균 {np.mean(nacho):.3f} 최저 {min(nacho):.3f}", flush=True)
for mode, d in by_mode.items():
    print(f"[{mode}] 나쵸 1초+ {np.mean(d['long']):.3f}(n={len(d['long'])}) · 맞장구 {np.mean(d['short']) if d['short'] else float('nan'):.3f}"
          f"(n={len(d['short'])}) · 사람 쪽 {np.mean(d['user']):.3f}")
