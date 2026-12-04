"""한 프로세스에서 drama-3 생성을 여러 줄 동시에 — 무게는 같이 쓰고 캐시·CUDA 그래프·스트림만 줄(lane)마다 따로 둔다.

fish 의 generate_drama3 는 한 줄씩 작은 커널을 수천 개 띄워 B300 에서도 GPU 가 대부분 논다. 일꾼 프로세스를 늘리면
GPU 를 번갈아 써서(시분할) 거의 안 빨라졌고, 컨테이너에선 MPS 가 rc=100 으로 안 떴다(2026-11-24). 같은 프로세스의
서로 다른 스트림에서 재생한 CUDA 그래프는 GPU 위에서 실제로 겹쳐 돈다.

캐시는 모듈 속성(FullAttention·TowerAttention 의 k/v_cache, GatedDeltaNet 의 conv/recurrent_state)이라 줄마다 새로 잡아
붙잡아 두고, 그래프는 그 줄의 캐시를 꽂은 채로 잡는다. 그래프 재생은 잡을 때의 주소를 쓰니 속성을 바꿔 꽂아도 상관없고,
속성을 읽는 prefill 만 잠금 안에서 그 줄의 캐시를 꽂고 돈다.

줄끼리 같이 쓰면 안 되는 것이 둘 더 있었다(2026-11-24, 8줄 동시 통화 절반이 말을 더듬거나 일찍 끊김).
- 난수: 그래프 안의 샘플링은 생성기 상태의 씨앗·위치 칸을 읽는데, 기본 생성기 하나면 모든 줄이 그 칸을 같이 덮어쓴다.
  줄마다 상태를 복제해(clone_state) 그 상태로 그래프를 잡는다. 씨앗도 그 줄 상태에만 건다.
- cuBLAS 작업 공간: torch.cuda.graph 는 모든 그래프를 같은 캡처 스트림에서 잡아 작업 공간 주소가 줄끼리 같다.
  부르는 쪽이 torch 를 쓰기 전에 CUBLAS_WORKSPACE_CONFIG=:0:0 으로 작업 공간을 없앤다(drama_worker).

prefill·소리 풀기는 공용 스트림 하나(shared_stream)에서 돈다 — 캐시 할당기는 스트림마다 블록을 따로 쌓아, 줄 8개가 제 스트림에서
긴 맥락 prefill 을 하면 임시 메모리를 8벌 쥐어 일꾼이 40GB 에서 90GB 로 불었다(2026-11-24).
"""
import contextlib
import threading

import torch
from fish_speech.models.text2semantic.fish_omni.generate import DRAMA3_PREFILL_CHUNK_SIZE, Drama3DecodeGraphs
from fish_speech.models.text2semantic.fish_omni.layers import FullAttention, GatedDeltaNet
from fish_speech.models.text2semantic.fish_omni.tower import TowerAttention

CACHE_ATTRS = ((FullAttention, ("k_cache", "v_cache")), (GatedDeltaNet, ("conv_state", "recurrent_state")),
               (TowerAttention, ("k_cache", "v_cache")))
prefill_lock = threading.Lock()
_shared: list = []


def shared_stream() -> torch.cuda.Stream:
    if not _shared:
        _shared.append(torch.cuda.Stream())
    return _shared[0]


class Lane:
    def __init__(self, model) -> None:
        self.model = model
        capacity = Drama3DecodeGraphs.graph_capacity(model)
        model.backbone.setup_caches(max_batch_size=1, max_seq_len=capacity)
        model.audio_decoder.setup_caches(capacity)
        self.slots = [(m, a) for m in model.modules() for cls, attrs in CACHE_ATTRS if isinstance(m, cls) for a in attrs]
        self.tensors = [getattr(m, a) for m, a in self.slots]
        self.stream = torch.cuda.Stream()
        self.graphs = Drama3DecodeGraphs(model)
        self.gen = torch.cuda.default_generators[model.audio_decoder.device.index or 0]
        self.rng = self.gen.clone_state()
        with torch.cuda.device(model.audio_decoder.device), self.own_rng():
            for kv_len in self.graphs.buckets:
                self.graphs.capture(kv_len)
            # 복제한 상태는 씨앗까지 같아 씨앗 없는 요청이 줄마다 똑같은 소리를 낸다
            self.gen.seed()
        self.capacity = capacity

    @contextlib.contextmanager
    def own_rng(self):
        outer = self.gen.graphsafe_get_state()
        self.gen.graphsafe_set_state(self.rng)
        try:
            yield
        finally:
            self.gen.graphsafe_set_state(outer)

    def install(self) -> None:
        for (m, a), t in zip(self.slots, self.tensors):
            setattr(m, a, t)

    @torch.inference_mode()
    def generate(self, prompt: torch.Tensor, max_new_tokens: int, temperature: float, top_k: int, top_p: float,
                 seed: int | None = None):
        """generate_drama3 와 같은 일을 이 줄의 캐시·그래프·스트림으로. 부르는 쪽이 torch.cuda.stream(self.stream) 안에서 부른다."""
        model = self.model
        backbone, tower = model.backbone, model.audio_decoder
        rows = len(prompt)
        assert rows + max_new_tokens <= self.capacity
        frames = torch.zeros((rows + max_new_tokens, prompt.shape[1]), dtype=torch.long, device=tower.device)
        frames[:rows] = prompt.to(tower.device)
        positions = torch.arange(rows + max_new_tokens, device=tower.device)
        with prefill_lock:
            if seed is not None:
                with self.own_rng():
                    self.gen.manual_seed(seed)
            self.install()
            lane, shared = torch.cuda.current_stream(), shared_stream()
            shared.wait_stream(lane)
            with torch.cuda.stream(shared):
                for start in range(0, rows, DRAMA3_PREFILL_CHUNK_SIZE):
                    end = min(start + DRAMA3_PREFILL_CHUNK_SIZE, rows)
                    chunk = frames[start:end]
                    embeddings = tower.embed_backbone(chunk, backbone.embed(chunk[:, 0]))
                    hidden = backbone(inputs_embeds=embeddings[None], input_pos=positions[start:end])[0].to(tower.device)
                    paired_end = min(end, rows - 1)
                    if paired_end > start:
                        tower.prefill(hidden[: paired_end - start], positions[start:paired_end],
                                      frames[start:paired_end], frames[start + 1: paired_end + 1])
                self.graphs.start(hidden[-1:], rows - 1, frames[:rows], temperature, top_k, top_p)
            lane.wait_stream(shared)
        produced, finish = 0, "length"
        for step in range(max_new_tokens):
            position = rows - 1 + step
            sampled, main = self.graphs.step(position)
            if main == model.config.eos_token_id:
                finish = "eos"
                break
            frames[position + 1] = sampled[0]
            produced += 1
        return frames[rows: rows + produced].cpu(), finish
