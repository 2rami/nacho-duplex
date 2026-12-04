"""생각 쪽을 Qwen 으로 — 틱 줄(build_ticks.py 의 꼴) 한 줄을 쥐고 「지금 말할까」와 대답 글을 낸다.

train_think.py 가 가르친 판(RUN_DIR: experts.pt · think.json · lora.safetensors)을 올린다. 글 시험지(think_sheet.py)와 실시간
엔진(duplex_rt.py --qwen)이 같은 줄을 쓴다 — 줄 꼴이 학습과 한 글자라도 다르면 배운 적 없는 글이 된다.
LoRA 는 올릴 때 무게에 합친다(250곳을 걸음마다 따로 곱하면 글 한 토큰이 79ms 였다). fast 로 올리면 나쵸 목소리 서버의 빠른 길과
같은 꼴로 줄인다: 전문가는 fish_omni 의 블록 FP8(32 → 16GB), 그 밖의 큰 선형층은 fastpath.FP8Linear. 글 한 토큰은 CUDA graph 로 돈다.

    python qwen_think.py RUN_DIR      자르고 합치고 전문가를 FP8 로 바꾼 본체를 RUN_DIR/packed.safetensors 로 뜬다(pack)

DGX Spark 처럼 256개를 bf16 으로 올릴 메모리(64GB)가 없는 기계는 그 파일을 바로 올린다 — load 가 RUN_DIR 에 그 파일이 있으면 그걸 쓴다.
"""
import json
import os
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.environ["FISH_SPEECH"])
from fish_speech.models.text2semantic.fish_omni.backbone import FishOmniBackbone, backbone_name, load_backbone_weights  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.config import FishOmniTextConfig  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.fp8_moe import FP8_BLOCK_SIZE, FP8_DTYPE, FP8_MAX, FP8_MIN_SCALE  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.model import iter_checkpoint_tensors  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from build_ticks import DRAMA, QWEN, TICK, TICK_TOKEN, qwen, result_text, spec, system_text  # noqa: E402, F401  (TICK 은 엔진이 가져다 쓴다)

CAP = 4096
PACKED = "packed.safetensors"
# 학습 재료에 없던 도구 — 설명만 얹어 준다(Qwen 이 원래 가진 도구 능력으로 부른다)
EXTRA = [{"type": "function", "function": {"name": "hang_up", "description": "통화를 끊는다. 끝인사를 한 뒤에 부른다", "parameters": {"type": "object", "properties": {}}}},
         {"type": "function", "function": {"name": "press_keys", "description": "통화 중에 키패드 번호를 누른다", "parameters": {
             "type": "object", "properties": {"digits": {"type": "string"}}, "required": ["digits"]}}}]


def fp8_blocks(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """전문가 무게 [E, 줄, 칸] → fish_omni 의 블록 FP8(128×128 블록마다 배율 하나)과 그 배율 [E, 줄/128, 칸/128]"""
    e, rows, cols = w.shape
    blocks = w.float().view(e, rows // FP8_BLOCK_SIZE, FP8_BLOCK_SIZE, cols // FP8_BLOCK_SIZE, FP8_BLOCK_SIZE)
    scale = (blocks.abs().amax(dim=(2, 4)) / FP8_MAX).clamp(min=FP8_MIN_SCALE)
    q = (blocks / scale[:, :, None, :, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
    return q.view(e, rows, cols).contiguous(), scale.contiguous()


@torch.no_grad()
def fp8_experts(body: FishOmniBackbone) -> None:
    """전문가를 제자리에서 블록 FP8 버퍼로 바꾼다 — fish_omni 가 W8A8 커널로 곱한다."""
    for layer in body.model.layers:
        ex = layer.mlp.experts
        for name in ("w13", "w2"):
            q, scale = fp8_blocks(getattr(ex, f"{name}_weight").data)
            delattr(ex, f"{name}_weight")
            ex.register_buffer(f"{name}_weight", q)
            ex.register_buffer(f"{name}_scale_inv", scale)
        ex.fp8 = True
    torch.cuda.empty_cache()


@torch.no_grad()
def fp8_linears(body: FishOmniBackbone) -> None:
    """큰 선형층을 fastpath.FP8Linear 로 — 출력층(어휘 전체)·라우터 같은 fastpath.SKIP 자리와 128 로 안 나뉘는 층은 그대로 둔다."""
    sys.path.insert(0, os.environ.get("FASTPATH_DIR", str(Path.home() / "nachovoice/ft/serve")))
    import fastpath
    for name, mod in list(body.named_modules()):
        if isinstance(mod, torch.nn.Linear) and not name.endswith(fastpath.SKIP) and mod.out_features >= 128 and not mod.in_features % 128:
            parent, _, attr = name.rpartition(".")
            setattr(body.get_submodule(parent), attr, fastpath.FP8Linear(mod))
    torch.cuda.empty_cache()


def skeleton(experts: int | None, fp8: bool) -> FishOmniBackbone:
    """무게 없는 뼈대 — drama-3 의 글 본체 설정에 Qwen 의 어휘 수(전문가 수를 주면 그 수로)"""
    text = json.load(open(Path(DRAMA) / "config.json"))["text_config"]
    text["vocab_size"] = json.load(open(Path(QWEN) / "config.json"))["text_config"]["vocab_size"]
    if experts:
        text["num_experts"] = experts
    with torch.device("meta"):
        return FishOmniBackbone(FishOmniTextConfig.from_dict(text), fp8_experts=fp8, dtype=torch.bfloat16)


@torch.no_grad()
def pack(run: Path, step: int = 0) -> Path:
    """자르고 LoRA 를 합치고 전문가를 FP8 로 바꾼 본체를 파일 하나로 뜬다. FP8 값은 바이트 그대로 uint8 로 적는다."""
    body = load(run, step, packed=False)
    fp8_experts(body)
    state = {k: (v.view(torch.uint8) if v.dtype == FP8_DTYPE else v).contiguous().cpu() for k, v in body.state_dict().items()}
    save_file(state, str(run / PACKED), metadata={"experts": str(body.model.layers[0].mlp.experts.num_experts), "step": str(step)})
    return run / PACKED


@torch.no_grad()
def load_packed(path: Path) -> FishOmniBackbone:
    """pack 이 뜬 파일을 GPU 로 바로 올린다 — 텐서를 하나씩 옮겨 파일 크기만큼만 든다."""
    with safe_open(str(path), "pt", device="cuda") as f:
        body = skeleton(int(f.metadata()["experts"]), fp8=True)
        body.materialize(["cuda"])
        for name, t in body.state_dict().items():
            (t.view(torch.uint8) if t.dtype == FP8_DTYPE else t).copy_(f.get_tensor(name))
    return body


def load(run: Path, step: int = 0, fast: bool = False, packed: bool = True) -> FishOmniBackbone:
    """판을 올린다. step: 0 끝 판 · N 중간 판(step-N) · -1 LoRA 없이(학습 전 Qwen 이 틱 줄에서 어떤지).
    fast 로 끝 판을 올릴 때 RUN 에 pack 이 뜬 파일이 있으면 그걸 쓴다."""
    if packed and fast and step == 0 and (run / PACKED).exists():
        body = load_packed(run / PACKED)
        fp8_linears(body)
        return body.eval()
    body = skeleton(None, fp8=False)
    body.materialize(["cpu"])
    load_backbone_weights(body, iter_checkpoint_tensors(Path(QWEN), skip_prefixes=("model.visual", "mtp.")))
    order = torch.load(run / "experts.pt")
    for i, layer in enumerate(body.model.layers):
        keep = order[i].sort().values
        mlp, ex = layer.mlp, layer.mlp.experts
        mlp.gate.weight = torch.nn.Parameter(mlp.gate.weight[keep].clone(), requires_grad=False)
        ex.w13_weight = torch.nn.Parameter(ex.w13_weight[keep].clone(), requires_grad=False)
        ex.w2_weight = torch.nn.Parameter(ex.w2_weight[keep].clone(), requires_grad=False)
        ex.num_experts = len(keep)
    # 256개를 다 GPU 에 올렸다 자르면 64GB 가 잠깐 필요하다 — 같은 카드에 학습이 돌면 못 올린다. 자른 뒤에 옮긴다
    body.to("cuda")
    if step >= 0:
        got = load_file(str((run / f"step-{step}" if step else run) / "lora.safetensors"))
        named = dict(body.named_parameters())
        with torch.no_grad():
            for key in sorted({k.rsplit(".", 1)[0] for k in got}):
                w = named[backbone_name(key)]
                w.copy_((w.float() + got[f"{key}.B"].cuda() @ got[f"{key}.A"].cuda()).to(w.dtype))
    if fast:
        fp8_experts(body)
        fp8_linears(body)
    return body.eval()


class Step:
    """글 한 토큰 — 본체 한 줄 + 어휘 전체 출력층을 KV 길이 칸마다 CUDA graph 로(duplex_rt.ThinkStep 과 같은 꼴)"""

    BUCKETS = (1024, 2048, CAP)

    @torch.inference_mode()
    def __init__(self, body: FishOmniBackbone):
        self.body = body
        self.ids = torch.zeros((1, 1), dtype=torch.long, device="cuda")
        self.pos = torch.zeros(1, dtype=torch.long, device="cuda")
        self.graphs, self.out = {}, {}
        for kv in self.BUCKETS:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self.run(kv)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self.run(kv)
            self.graphs[kv] = graph

    def run(self, kv: int) -> None:
        hidden = self.body(input_ids=self.ids, input_pos=self.pos, static_kv_len=kv)
        self.out[kv] = self.body.compute_logits(hidden[:, -1]).float()[0]

    def __call__(self, token: int, pos: int) -> torch.Tensor:
        kv = next(b for b in self.BUCKETS if b >= pos + 2)
        self.ids.fill_(token)
        self.pos.fill_(pos)
        self.graphs[kv].replay()
        return self.out[kv].clone()


class Line:
    """통화 한 줄 — 토큰을 넣을 때마다 다음 토큰 확률을 쥔다."""

    def __init__(self, body: FishOmniBackbone):
        self.body, self.tok = body, qwen
        self.end, self.tick_id = qwen.convert_tokens_to_ids("<|im_end|>"), qwen.convert_tokens_to_ids(TICK_TOKEN)
        self.n, self.logits, self.opener = 0, None, ""
        # 기억은 한 번만 잡는다 — graph 가 그 자리를 읽으니 통화마다 새로 잡으면 graph 가 옛 기억을 본다
        body.setup_caches(1, CAP)
        self.states = [t for m in body.modules() for k in ("conv_state", "recurrent_state") if isinstance(t := getattr(m, k, None), torch.Tensor)]
        self.step = Step(body)

    def start(self, profile: str, extra: list | None = None, tags: bool = False) -> None:
        """새 통화 — 옛 프롬프트 글(역할·통화·아는 것·도구)에서 칸을 뽑아 머리를 넣고 사람 차례를 연다."""
        system, tools = system_text(profile, tags)
        head = qwen.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": "x"}],
                                        tools=([spec(t) for t in tools] + (extra or [])) or None,
                                        tokenize=False, add_generation_prompt=True, enable_thinking=False)
        mark = "<|im_start|>user\nx<|im_end|>\n"
        cut = head.rindex(mark)
        # 대답을 여는 머리(생각 칸 비움 포함)는 채팅 틀이 붙이는 그대로
        self.opener = head[cut + len(mark):]
        # 선형 어텐션의 이어 가는 상태만 비운다(KV 기억은 앞에서부터 덮어쓴다) — graph 를 잡으며 돌린 걸음도 이 상태를 더럽힌다
        for t in self.states:
            t.zero_()
        self.n, self.logits = 0, None
        self.put(head[:cut] + "<|im_start|>user\n")

    def ids(self, text: str) -> list[int]:
        return qwen(text, add_special_tokens=False)["input_ids"]

    @torch.inference_mode()
    def feed(self, ids: list[int]) -> None:
        if len(ids) == 1:
            self.logits = self.step(ids[0], self.n)
            self.n += 1
            return
        x = torch.tensor([ids], device="cuda")
        hidden = self.body(input_ids=x, input_pos=torch.arange(self.n, self.n + len(ids), device="cuda"))
        self.n += len(ids)
        self.logits = self.body.compute_logits(hidden[:, -1]).float()[0]

    def put(self, text: str) -> None:
        self.feed(self.ids(text))

    def p_end(self) -> float:
        """사람 차례를 지금 닫을(= 말을 열) 확률"""
        return float(self.logits.softmax(-1)[self.end])

    def open(self) -> None:
        self.put("<|im_end|>\n" + self.opener)

    def next(self) -> int:
        """대답 글 한 토큰 — 닫는 표시가 나오면 대답이 끝난 것이다(그것도 줄에 들어간다)"""
        nxt = int(self.logits.argmax())
        self.feed([nxt])
        return nxt

    def back(self) -> list[int]:
        """대답 뒤 사람 차례를 다시 여는 글"""
        return self.ids("\n<|im_start|>user\n")

    def result(self, text: str) -> list[int]:
        return self.ids(result_text(text))


if __name__ == "__main__":
    made = pack(Path(sys.argv[1]))
    print(f"PACK-DONE {made} {made.stat().st_size / 2**30:.1f}GB", flush=True)
