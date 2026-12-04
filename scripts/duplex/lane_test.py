"""줄 생성(lanes.Lane)이 여럿 동시에 돌아도 하나씩 돌린 것과 칸 하나까지 같은지 — 같은 씨앗으로 견준다.

    MERGED=… FASTPATH_DIR=… [LANE_WS=keep] python lane_test.py CKPT

LANE_WS=keep 이면 cuBLAS 작업 공간을 그대로 둔다(없앤 판과 견주려고).
"""
import os
import sys
import threading
from pathlib import Path

os.environ.setdefault("FISH_DRAMA3_FP8_EXPERTS", "1")
if os.environ.get("LANE_WS") != "keep":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":0:0")
    os.environ.setdefault("CUBLASLT_WORKSPACE_SIZE", "0")
sys.path.insert(0, os.environ.get("FISH_SPEECH", "/workspace/drama3-lab/fish-speech"))
sys.path.insert(0, str(Path(__file__).parent))
import torch  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.backbone import backbone_name  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.generate import build_drama3_prompt, generate_drama3  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.tower import TOWER_CHECKPOINT_PREFIXES  # noqa: E402
from fish_speech.models.text2semantic.sampling import DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_TOP_P  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

import fastpath  # noqa: E402
from lanes import Lane  # noqa: E402

CKPT = Path(sys.argv[1])
TEXT = "잠깐만요, 내일 오후 일정 한번 확인해 볼게요. 세 시에 회의가 하나 있네요."
N = 8
SAMPLING = dict(temperature=DEFAULT_TEMPERATURE, top_k=DEFAULT_TOP_K, top_p=DEFAULT_TOP_P)

model = FishOmniModel.from_pretrained(CKPT, devices=["cuda"], tower_device="cuda", dtype=torch.bfloat16)
bp, tp = dict(model.backbone.named_parameters()), dict(model.audio_decoder.named_parameters())
with torch.no_grad():
    for key, value in load_file(os.environ["MERGED"], device="cuda").items():
        if key.startswith("audio_decoder"):
            old, new = next((o, n) for o, n in TOWER_CHECKPOINT_PREFIXES.items() if key.startswith(o))
            p = tp[new + key[len(old):]]
        else:
            p = bp[backbone_name(key)]
        p.copy_(value.to(p.dtype))
bp.clear()
tp.clear()
full_head = model.backbone.lm_head
fastpath.apply(model)
model.backbone.lm_head = full_head
torch.cuda.empty_cache()
prompt = build_drama3_prompt(TEXT, model.tokenizer, model.config, [], [], [])
print("무게 기울기 추적:", any(p.requires_grad for p in model.parameters()), flush=True)


def same(a, b):
    n = min(len(a), len(b))
    diff = (a[:n] != b[:n]).any(-1).nonzero()
    if len(a) == len(b) and not len(diff):
        return "같음"
    return f"{len(b)}칸 · " + ("겹치는 칸 같음" if not len(diff) else f"{diff[0].item()}칸째부터 다름")


def run(lane, seed):
    with torch.cuda.stream(lane.stream):
        frames, _ = lane.generate(prompt, 400, seed=seed, **SAMPLING)
    return frames


with torch.inference_mode():
    lanes = [Lane(model) for _ in range(N)]
    ref = {seed: run(lanes[0], seed) for seed in (1, 2)}
    generate_drama3(model, prompt, max_new_tokens=8, **SAMPLING)  # fish 그래프를 잡느라 쓰는 난수를 미리 써 둔다
    torch.manual_seed(1)
    print(f"작업 공간 {os.environ.get('CUBLAS_WORKSPACE_CONFIG', '그대로')} · 씨앗 1 기준 {len(ref[1])}칸 · 씨앗 2 기준 {len(ref[2])}칸 · "
          f"fish 원래 씨앗 1:", same(ref[1], generate_drama3(model, prompt, max_new_tokens=400, **SAMPLING)[0]), flush=True)
    print("끝 줄 하나씩:", same(ref[1], run(lanes[-1], 1)), flush=True)
    for round_ in range(3):
        seeds = [1 + (i + round_) % 2 for i in range(N)]
        res = [None] * N
        th = [threading.Thread(target=lambda i=i: res.__setitem__(i, run(lanes[i], seeds[i]))) for i in range(N)]
        [t.start() for t in th]
        [t.join() for t in th]
        print(f"동시 {round_}회:", " / ".join(same(ref[s], r) for s, r in zip(seeds, res)), flush=True)
print(f"쥔 메모리 {torch.cuda.memory_reserved() / 2**30:.1f}GB", flush=True)
print("끝", flush=True)
