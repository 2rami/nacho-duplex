"""전이중 학습 재료를 굽는 drama-3 일꾼 — 모델 하나에 바탕판·나쵸판 무게를 줄마다 바꿔 끼운다.

    MERGED=<나쵸 합친 무게> PORT=9301 python drama_worker.py CKPT_DIR
    LANES=8 VOICE=nacho ... — 목소리 하나로 고정하고 여러 줄을 동시에 굽는다(lanes.py). 줄마다 무게를 맞바꾸지 않으니
    사람 목소리용·나쵸용 일꾼을 따로 띄운다. 이때 /chat 은 끈다(캐시를 새로 잡아 줄들의 캐시를 엉클어뜨린다).

POST /gen {"text", "voice": "nacho"|"base", "refs": [{"text", "codes"}], "history": [{"text", "codes"}], "seed",
           "temperature", "top_p", "top_k", "max_frames"}
  → {"codes": [[...] × 코드북], "finish", "wav": base64 s16le 44.1kHz 모노, "seconds", "gen_s", "history_used"}
POST /chat {"messages": [{"role", "content"}], "max_tokens"} → {"text"} — 본체가 아직 글로 생각하는지 보는 탐침

history 의 차례는 drama-3 가 원래 받는 꼴(앞 user 글 + assistant 소리)이다. 글 앞에 <|speaker:1|> 을 붙이면 상대가 한 말로,
<|speaker:0|> 이면 같은 목소리의 앞말로 읽힌다 — 맥락 억양을 주는 자리.
나쵸 소리의 코드를 그대로 돌려주는 까닭: 전이중 모델의 자기 소리 칸 입력이 바로 이 코드라 다시 인코딩하지 않는다.
DGX Spark 에선 fp8_server 와 같은 빠른 길(FP8·전문가 128)로 25GB 남짓. 출력층은 자르지 않는다 — 탐침이 글 어휘를 써야 한다.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("FISH_DRAMA3_FP8_EXPERTS", "1")
if int(os.environ.get("LANES", "1")) > 1:
    # 줄마다 잡은 그래프가 cuBLAS 작업 공간 하나를 같이 써 동시 재생 때 행렬곱이 깨진다(lanes.py) — 첫 행렬곱 전에 없앤다
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":0:0")
    os.environ.setdefault("CUBLASLT_WORKSPACE_SIZE", "0")
sys.path.insert(0, os.environ.get("FISH_SPEECH", os.path.expanduser("~/fish-speech")))
sys.path.insert(0, os.environ.get("FASTPATH_DIR", os.path.expanduser("~/nachovoice/ft/serve")))
from fish_speech.models.text2semantic.fish_omni.backbone import backbone_name  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.generate import (  # noqa: E402
    Drama3DecodeGraphs, Drama3PromptTooLongError, build_drama3_prompt, generate_drama3)
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.tower import TOWER_CHECKPOINT_PREFIXES  # noqa: E402
from fish_speech.models.text2semantic.inference import decode_to_audio, load_codec_model  # noqa: E402
from fish_speech.models.text2semantic.sampling import DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_TOP_P  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

CKPT = Path(sys.argv[1])
MERGED = os.environ["MERGED"]
PORT = int(os.environ.get("PORT", 9301))
EXPERTS = int(os.environ.get("EXPERTS", "128"))
LANES = int(os.environ.get("LANES", "1"))
VOICE = os.environ.get("VOICE", "nacho")
MIN_AVAIL_GB = float(os.environ.get("MIN_AVAIL_GB", "15"))


def avail_gb() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1048576
    return 0.0


def watchdog() -> None:
    # 같은 기계의 나쵸 서버·남의 학습보다 먼저 죽는다 — 가용이 바닥나면 ear_guard 가 나쵸 서버를 내린다
    while True:
        if avail_gb() < MIN_AVAIL_GB:
            print(f"가용 {avail_gb():.1f}GB — 내림", flush=True)
            os._exit(3)
        time.sleep(2)


try:
    Path("/proc/self/oom_score_adj").write_text("1000")
except OSError:
    pass
threading.Thread(target=watchdog, daemon=True).start()

t0 = time.time()
model = FishOmniModel.from_pretrained(CKPT, devices=["cuda"], tower_device="cuda", dtype=torch.bfloat16)
codec = load_codec_model(CKPT / "codec.pth", "cuda", torch.bfloat16)
backbone_params = dict(model.backbone.named_parameters())
tower_params = dict(model.audio_decoder.named_parameters())


def param(key: str) -> torch.Tensor:
    if key.startswith("audio_decoder"):
        old, new = next((o, n) for o, n in TOWER_CHECKPOINT_PREFIXES.items() if key.startswith(o))
        return tower_params[new + key[len(old):]]
    return backbone_params[backbone_name(key)]


import fastpath  # noqa: E402

full_head = model.backbone.lm_head
fp8_of, fast = fastpath.apply(model)
model.backbone.lm_head = full_head
pruned = None
if EXPERTS < 256:
    pruned = fastpath.prune_experts([layer.mlp for layer in model.backbone.model.layers],
                                    torch.load(Path(fastpath.__file__).with_name("expert_order.pt")), EXPERTS)
swaps = []
with torch.no_grad():
    # 지금 올라간 것은 바탕판이다. 나쵸판 몫을 FP8 층이면 FP8 끼리, 아니면 그 무게끼리 맞바꿀 짝으로 둔다.
    for key, value in load_file(MERGED, device="cuda").items():
        p = param(key)
        q = fp8_of.get(id(p))
        if q is None:
            swaps.append((p, value.to(p.dtype)))
        else:
            wq, ws = fastpath.quantize(value)
            swaps += [(q.wq, wq), (q.ws, ws)]
    assert all(p.shape == o.shape and p.dtype == o.dtype for p, o in swaps)
    swap_tmp = {d: torch.empty(max(p.numel() for p, _ in swaps if p.dtype == d), dtype=d, device="cuda")
                for d in {p.dtype for p, _ in swaps}}
backbone_params.clear()
tower_params.clear()
torch.cuda.empty_cache()
state = {"voice": "base"}


def use(voice: str) -> None:
    """CUDA 그래프가 무게 저장소를 잡고 있으니 텐서를 바꿔 걸지 않고 제자리에 맞바꾼다."""
    if voice == state["voice"]:
        return
    try:
        with torch.no_grad():
            for p, o in swaps:
                t = swap_tmp[p.dtype][: p.numel()].view_as(p)
                t.copy_(p)
                p.copy_(o)
                o.copy_(t)
        torch.cuda.synchronize()
    except BaseException as e:
        print(f"무게 맞바꾸기 실패 — 내림: {e!r}", flush=True)
        os._exit(4)
    state["voice"] = voice


use(VOICE)
lane_pool = None
if LANES > 1:
    import queue

    sys.path.insert(0, str(Path(__file__).parent))
    from lanes import Lane, prefill_lock, shared_stream

    lane_pool = queue.Queue()
    for _ in range(LANES):
        lane_pool.put(Lane(model))
print(f"올림 {time.time() - t0:.0f}초 · 빠른 길 {json.dumps(fast)} · 전문가 {json.dumps(pruned)} · 줄 {LANES}개({VOICE})"
      f" · 가용 {avail_gb():.0f}GB", flush=True)
lock = threading.Lock()
SR = codec.sample_rate


def to_codes(rows) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.long)


def gen(body: dict) -> dict:
    if lane_pool is None:
        use(body.get("voice", "nacho"))
    elif body.get("voice", VOICE) != VOICE:
        raise ValueError(f"이 일꾼은 {VOICE} 목소리만 낸다")
    refs = body.get("refs") or []
    history = [(h["text"], to_codes(h["codes"])) for h in body.get("history") or []]
    capacity = Drama3DecodeGraphs.graph_capacity(model)
    want = int(body.get("max_frames") or 600)
    # 앞 대화가 길면 오래된 차례부터 버린다 — drama-3 서버의 chunking 도 맨 앞과 최근 차례만 남긴다
    while True:
        try:
            prompt = build_drama3_prompt(body["text"], model.tokenizer, model.config,
                                         [r["text"] for r in refs], [to_codes(r["codes"]) for r in refs], history)
        except Drama3PromptTooLongError:
            if not history:
                raise
            history = history[1:]
            continue
        if len(prompt) + want <= capacity or not history:
            break
        history = history[1:]
    limit = min(want, capacity - len(prompt))
    sampling = dict(temperature=float(body.get("temperature", DEFAULT_TEMPERATURE)),
                    top_k=int(body.get("top_k", DEFAULT_TOP_K)), top_p=float(body.get("top_p", DEFAULT_TOP_P)))
    t = time.time()
    if lane_pool is None:
        if body.get("seed") is not None:
            torch.manual_seed(int(body["seed"]))
        frames, finish = generate_drama3(model, prompt, max_new_tokens=limit, **sampling)
        codes = frames[:, 1:].T.contiguous()
        wav = decode_to_audio(codes.cuda(), codec).float().cpu().numpy() if codes.shape[1] else np.zeros(0, np.float32)
    else:
        lane = lane_pool.get()
        try:
            with torch.cuda.stream(lane.stream):
                frames, finish = lane.generate(prompt, limit, seed=body.get("seed"), **sampling)
        finally:
            lane_pool.put(lane)
        codes = frames[:, 1:].T.contiguous()
        # 소리 풀기도 공용 스트림에서 — 줄 스트림마다 풀기 임시 메모리를 쌓지 않게(lanes.py)
        with prefill_lock, torch.cuda.stream(shared_stream()):
            wav = (decode_to_audio(codes.cuda(), codec).float().cpu().numpy() if codes.shape[1]
                   else np.zeros(0, np.float32))
    gen_s = time.time() - t
    pcm = (np.clip(wav, -1, 1) * 32767).astype("<i2").tobytes()
    return {"codes": codes.tolist(), "finish": finish, "wav": base64.b64encode(pcm).decode(), "sr": SR,
            "seconds": len(wav) / SR, "gen_s": gen_s, "history_used": len(history)}


@torch.inference_mode()
def chat(body: dict) -> dict:
    """글만 이어 쓰기(탐욕 디코드). 소리 토큰·끝 표시가 나오면 멈춘다."""
    use(body.get("voice", "base"))
    text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in body["messages"])
    text += "<|im_start|>assistant\n" + body.get("prefix", "")
    ids = model.tokenizer.encode(text).ids
    bb = model.backbone
    bb.setup_caches(1, len(ids) + int(body.get("max_tokens", 120)) + 8)
    model.cache_capacity = 0
    model.decode_graphs = None
    x = torch.tensor(ids, device="cuda")
    h = bb(x[None], input_pos=torch.arange(len(ids), device="cuda"))[0, -1:]
    out = []
    for i in range(int(body.get("max_tokens", 120))):
        nxt = int(bb.compute_logits(h).float().argmax(-1))
        if nxt == model.config.eos_token_id or model.config.semantic_start_token_id <= nxt:
            break
        out.append(nxt)
        h = bb(torch.tensor([[nxt]], device="cuda"), input_pos=torch.tensor([len(ids) + i], device="cuda"))[0, -1:]
    return {"text": model.tokenizer.decode(out, skip_special_tokens=False), "tokens": len(out)}


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            if lane_pool is not None:
                if self.path != "/gen":
                    raise ValueError("줄 여럿 모드에선 /gen 만 받는다")
                out = gen(body)
            else:
                with lock:
                    out = gen(body) if self.path == "/gen" else chat(body)
            data, code = json.dumps(out).encode(), 200
        except Exception as e:  # noqa: BLE001 — 한 줄 실패가 서버를 죽이지 않게
            data, code = json.dumps({"error": f"{type(e).__name__}: {e}"}).encode(), 500
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
