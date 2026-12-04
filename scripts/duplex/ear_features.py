"""모델 안 귀의 재료 — 통화마다 사람 채널(16kHz)을 Qwen3-ASR 소리 인코더로 흐름 듣기처럼 뽑아 둔다(asrvenv 에서).

    HF_HUB_OFFLINE=1 asrvenv/bin/python ear_features.py WAV_DIR OUT_DIR [--look 16]

인코더는 1초(멜 100칸) 덩이마다 토큰 13개를 낸다. 토큰 hop 개 묶음마다 덩이 첫머리부터 「묶음 끝 토큰 끝 + 미리 보기 look 멜 칸」까지의
소리만 넣어 뽑는다(덩이 사이 주의 없음) — 듣기에서 그 토큰들이 나올 수 있는 때와 같다. 사람 말 145조각 받아쓰기 오류율: 덩이 전체 4.5%,
미리 보기 0.16초 6.3%, 미리 보기 없이 27%. 0.16초면 토큰이 「끝 + 0.24초」 안에 나와 들은 말 글(어절 끝 + 0.3초)보다 먼저다.
sdpa 경로는 n_window_infer 를 무시하고 넣은 것 전체를 서로 보게 해서, 조각(item)마다만 보게 막는다.
결과: OUT_DIR/<통화>.feat.npy(float16 [토큰, 2048]) + <통화>.avail.npy(float32 [토큰], 그 토큰을 쓸 수 있게 되는 초).
"""
import argparse
import glob
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from qwen_asr import Qwen3ASRModel
from qwen_asr.core.transformers_backend import modeling_qwen3_asr as M

p = argparse.ArgumentParser()
p.add_argument("wavs"), p.add_argument("out")
p.add_argument("--look", type=int, default=16, help="미리 보기 멜 칸(10ms)")
p.add_argument("--chunks", type=int, default=48, help="한 번에 넣는 1초 덩이 수")
p.add_argument("--settle", type=float, default=0, help="이만큼(초) 안에 고쳐진 wav 는 건너뛴다 — 묶기가 아직 쓰는 중일 수 있다")
p.add_argument("--reverse", action="store_true", help="뒤에서부터 — 둘을 나란히 돌릴 때 서로 안 겹치게")
p.add_argument("--hop", type=int, default=2, help="토큰 몇 개마다 한 번 뽑나 — 묶음 안 토큰은 미리 보기가 look ~ look+8(hop-1) 멜 칸이 된다")
args = p.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

snap = glob.glob("/data/cache/huggingface/hub/models--Qwen--Qwen3-ASR-1.7B/snapshots/*/")[0]
asr = Qwen3ASRModel.from_pretrained(snap, dtype=torch.bfloat16, device_map="cuda", max_new_tokens=8)
enc = [m for m in asr.model.modules() if type(m).__name__ == "Qwen3ASRAudioEncoder"][0]
enc.n_window_infer = 10 ** 6
fe = asr.processor.feature_extractor
orig_attn = M.Qwen3ASRAudioAttention.forward


def attn(self, hidden_states, cu_seqlens=None, attention_mask=None, **kw):
    t = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    item = torch.bucketize(t, cu_seqlens[1:].to(t.device), right=True)
    m = torch.zeros(len(t), len(t), dtype=hidden_states.dtype, device=t.device)
    m[item[:, None] != item[None, :]] = torch.finfo(hidden_states.dtype).min
    return orig_attn(self, hidden_states, cu_seqlens, m[None, None], **kw)


M.Qwen3ASRAudioAttention.forward = attn


N_TOKENS = [0] + M._get_feat_extract_output_lengths(torch.arange(1, 101)).tolist()


def n_tokens(m: int) -> int:
    return N_TOKENS[m]


@torch.inference_mode()
def features(x16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mel = fe(x16, sampling_rate=16000, return_tensors="pt", return_attention_mask=True, truncation=False, padding="longest")
    n = int(mel["attention_mask"][0].sum())
    mel = mel["input_features"][0, :, :n].to("cuda", torch.bfloat16)
    feats, avail = [], []
    starts = list(range(0, n, 100))
    for g in range(0, len(starts), args.chunks):
        cuts, keep = [], []
        for c in starts[g: g + args.chunks]:
            m = min(100, n - c)
            for k0 in range(0, n_tokens(m), args.hop):
                ks = range(k0, min(k0 + args.hop, n_tokens(m)))
                e = min(m, (ks[-1] + 1) * 8 + args.look)
                cuts.append((c, e))
                keep.append(list(ks))
                avail += [(c + e) / 100] * len(ks)
        x = torch.cat([mel[:, c: c + e] for c, e in cuts], 1)
        lens = torch.tensor([e for _, e in cuts], device="cuda")
        y = enc(x, feature_lens=lens).last_hidden_state
        first = np.cumsum([0] + [n_tokens(e) for _, e in cuts])
        feats.append(y[torch.tensor([first[i] + k for i, ks in enumerate(keep) for k in ks], device="cuda")].half().cpu())
    return torch.cat(feats).numpy(), np.array(avail, np.float32)


paths = sorted(Path(args.wavs).glob("*.wav"), reverse=args.reverse)
for i, path in enumerate(paths):
    if (out / f"{path.stem}.avail.npy").exists() or time.time() - path.stat().st_mtime < args.settle:
        continue
    x, sr = sf.read(path, dtype="float32")
    assert sr == 16000, path
    f, av = features(x)
    np.save(out / f"{path.stem}.feat.npy", f)
    np.save(out / f"{path.stem}.avail.npy", av)
    if i % 50 == 0:
        print(f"{i}/{len(paths)} {path.stem}: {len(x) / sr:.0f}초 → 토큰 {len(f)}", flush=True)
print("EAR-DONE", len(paths), flush=True)
