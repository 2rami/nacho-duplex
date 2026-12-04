"""학습 중 drama-3 전문가 계산을 묶음 행렬곱 한 번으로 — fish 의 forward_grouped 는 전문가마다 파이썬 반복이라
층 40개 × (앞·다시 계산·뒤) 마다 작은 곱셈 수만 번이 돌아 B300 에서도 한 걸음 94초였다(2026-11-24).
torch._grouped_mm 은 같은 계산을 출력 상대오차 2e-8·기울기 0.5% 로 27배 빠르게 한다(전문가 256·토큰 6000·top-8 시험).
bf16 전문가(FISH_DRAMA3_FP8_EXPERTS=0)에서만 쓴다 — FP8 전문가는 fish 의 Triton 커널(역전파 없음) 길이다.
"""
import torch
import torch.nn.functional as F
from fish_speech.models.text2semantic.fish_omni.moe import MoEExperts


def grouped_forward(self: MoEExperts, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
    tokens, top_k = topk_ids.shape
    flat = topk_ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    rows = order // top_k
    offs = torch.cumsum(torch.bincount(flat, minlength=self.num_experts), 0).to(torch.int32)
    h = torch._grouped_mm(x[rows], self.w13_weight.transpose(-2, -1), offs=offs)
    gate, up = h.chunk(2, dim=-1)
    out = torch._grouped_mm(F.silu(gate) * up, self.w2_weight.transpose(-2, -1), offs=offs)
    weighted = out.float() * topk_weights.reshape(-1)[order][:, None].float()
    return torch.zeros(tokens, self.hidden, dtype=torch.float32, device=x.device).index_add_(0, rows, weighted).to(x.dtype)


def patch() -> None:
    fast = MoEExperts.forward
    MoEExperts.forward = lambda self, x, ids, w: (
        grouped_forward(self, x, ids, w) if torch.is_grad_enabled() and not self.fp8 else fast(self, x, ids, w))
