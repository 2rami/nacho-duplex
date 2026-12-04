"""본체에 붙이는 LoRA — 전이중 학습(train_duplex.py)과 Qwen 생각 쪽 학습(train_think.py)이 같은 자리에 같은 꼴로 붙인다."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRA(nn.Module):
    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))

    @property
    def weight(self):
        return self.base.weight

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x):
        y = self.base(x)
        return y + F.linear(F.linear(x.float(), self.A), self.B).to(y.dtype)

    def merged(self):
        return (self.base.weight.float() + self.B @ self.A).to(self.base.weight.dtype)


def wrap_backbone(layers, rank: int, loras: dict, cls=LoRA) -> None:
    """본체 층마다 공유 전문가와 어텐션 투영에 LoRA 를 끼운다 — 열쇠는 체크포인트의 가중치 이름.
    cls 는 끼울 LoRA 꼴(켜고 끄는 스위치가 달린 것 등)."""
    def wrap(parent, attr, key):
        loras[key] = cls(getattr(parent, attr), rank)
        setattr(parent, attr, loras[key])

    for i, layer in enumerate(layers):
        pre = f"model.language_model.layers.{i}"
        for proj in ("gate_proj", "up_proj", "down_proj"):
            wrap(layer.mlp.shared_expert, proj, f"{pre}.mlp.shared_expert.{proj}.weight")
        if layer.layer_type == "full_attention":
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                wrap(layer.self_attn, proj, f"{pre}.self_attn.{proj}.weight")
        else:
            for proj in ("in_proj_qkv", "in_proj_z", "out_proj"):
                wrap(layer.linear_attn, proj, f"{pre}.linear_attn.{proj}.weight")
