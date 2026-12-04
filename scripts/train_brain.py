"""틱 통화로 작은 모델에 LoRA 를 붙인다. 틱마다 비서 답(said)과 <|im_end|> 에만, 틱 종류별 가중치로 손실을 건다.

    python train_brain.py --model DIR --data DIR --out DIR [--epochs 2] [--max-tokens 8192] [--steps N]

렌더링은 MicroTurn 과 같은 날 ChatML 이다(생각 칸 없음). 서빙 쪽(llama-server /completion)이 같은 글을 보내야 한다.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = ("You are a voice assistant in a live phone call; both sides can talk at the same time. Every 0.6 seconds "
          "you get what the microphone heard in that moment, as a streaming transcript fragment, or <no voice>. You "
          "reply with up to three new words to say next, or <listen> to add nothing. When you need live information "
          "or an action, reply <ask> and the request; its answer arrives later as <result>.")


TEMPLATES = {  # (시스템 머리, 사람 틱 + 비서 머리, 비서 끝(손실 O), 비서 꼬리(손실 X)) — eval_closed.py 와 같은 글이어야 한다
    "chatml": ("<|im_start|>system\n{s}<|im_end|>\n", "<|im_start|>user\n{h}<|im_end|>\n<|im_start|>assistant\n",
               "<|im_end|>", "\n"),
    "inkling": ("<|message_system|><|content_text|>{s}<|end_message|>"
                "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>",
                "<|message_user|><|content_text|>{h}<|end_message|><|message_model|><|content_text|>",
                "<|end_message|>", "<|content_model_end_sampling|>"),
}


def render(tok, ticks: list[dict], max_tokens: int, template: str = "chatml") -> list[tuple[list[int], list[float], list[str]]]:
    """한 통화를 max_tokens 안의 창 여러 개로. 창마다 시스템 지시로 시작한다."""
    head_t, turn_t, end_t, tail_t = TEMPLATES[template]
    enc = lambda x: tok(x, add_special_tokens=False)["input_ids"]
    head = enc(head_t.format(s=SYSTEM))
    end_ids, tail = enc(end_t), enc(tail_t)
    wins = []
    ids, ws, tags = list(head), [0.0] * len(head), [""] * len(head)
    for t in ticks:
        u = enc(turn_t.format(h=t["heard"]))
        a = enc(t["said"]) + end_ids
        piece = u + a + tail
        if len(ids) + len(piece) > max_tokens:
            wins.append((ids, ws, tags))
            ids, ws, tags = list(head), [0.0] * len(head), [""] * len(head)
        ids += piece
        ws += [0.0] * len(u) + [t["w"]] * len(a) + [0.0] * len(tail)
        tags += [""] * len(u) + [t["tag"]] * len(a) + [""] * len(tail)
    if len(ids) > len(head):
        wins.append((ids, ws, tags))
    return wins


def load(path: Path, tok, max_tokens: int, template: str):
    out = []
    for line in path.open():
        out += render(tok, json.loads(line)["ticks"], max_tokens, template)
    return out


@torch.no_grad()
def evaluate(model, data, tok, dev) -> dict:
    """틱 종류별 손실, 그리고 첫 토큰으로 본 듣기/말하기 판단 정확도(P('<') ≥ 0.3 이면 듣기)."""
    model.eval()
    lt = tok("<", add_special_tokens=False)["input_ids"][0]
    loss_sum, n_sum = defaultdict(float), defaultdict(int)
    hit, tot = defaultdict(int), defaultdict(int)
    for ids, ws, tags in data:
        x = torch.tensor([ids], device=dev)
        pos = [i for i in range(len(ids) - 1) if tags[i + 1]]
        if not pos:
            continue
        keep = torch.tensor(pos, device=dev)
        logits = model(input_ids=x, logits_to_keep=keep).logits[0].float()
        nll = torch.nn.functional.cross_entropy(logits, x[0, keep + 1], reduction="none")
        p_lt = logits.softmax(-1)[:, lt]
        prev_i = -2
        for j, i in enumerate(pos):
            tg = tags[i + 1]
            loss_sum[tg] += nll[j].item()
            n_sum[tg] += 1
            if i != prev_i + 1 or tags[i] != tg:  # 답의 첫 토큰 = 듣기/말하기 판단
                listen_true = ids[i + 1] == lt
                listen_pred = p_lt[j].item() >= 0.3
                hit[tg] += int(listen_true == listen_pred)
                tot[tg] += 1
            prev_i = i
        del logits
    model.train()
    return {tg: {"loss": round(loss_sum[tg] / n_sum[tg], 3), "acc": round(hit[tg] / max(tot[tg], 1), 3), "n": tot[tg]}
            for tg in sorted(n_sum)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--steps", type=int, default=0, help="0 이 아니면 이만큼만(속도 재기)")
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--resume", help="이어 할 adapter 폴더")
    p.add_argument("--start-step", type=int, default=0)
    p.add_argument("--template", default="chatml", choices=list(TEMPLATES))
    p.add_argument("--eval-windows", type=int, default=1000, help="평가에 쓸 보류 창 수(느린 모델은 줄인다)")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(a.model)
    train = load(Path(a.data) / "calls_train.jsonl", tok, a.max_tokens, a.template)
    held = load(Path(a.data) / "calls_heldout.jsonl", tok, a.max_tokens, a.template)[: a.eval_windows]
    print(f"train windows {len(train)} tokens {sum(len(w[0]) for w in train)} heldout windows {len(held)}", flush=True)

    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(dev)
    except ValueError:  # Inkling 처럼 CausalLM 으로 안 묶인 다중모달 모델
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).to(dev)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    # 글 쪽 선형층만 — 시각 탑·라우터(gate)·출력층은 건드리지 않는다
    skip = ("vision", "visual", "mm_projector", "lm_head", "router")
    # 끝 이름만 주면 시각 탑의 같은 이름 층도 걸리니 전체 이름으로 준다
    targets = sorted(n for n, m in model.named_modules()
                     if isinstance(m, torch.nn.Linear) and not any(k in n for k in skip) and not n.endswith(".gate"))
    print("lora targets", len(targets), sorted({n.split(".")[-1] for n in targets}), flush=True)
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, target_modules=targets))
    model.print_trainable_parameters()
    if a.resume:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(str(Path(a.resume) / "adapter_model.safetensors")))
        print("resumed", a.resume, "from step", a.start_step, flush=True)

    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=a.lr, weight_decay=0.0)
    total = a.steps or math.ceil(len(train) * a.epochs / a.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    rng = random.Random(0)
    order: list[int] = []
    step, t0, run_loss = a.start_step, time.time(), 0.0
    for _ in range(a.start_step):
        sched.step()
    rng_skip = a.start_step * a.accum  # 같은 순서를 다시 밟지 않게 그만큼 뽑아 버린다
    while rng_skip > 0:
        if not order:
            order = list(range(len(train)))
            rng.shuffle(order)
        order.pop()
        rng_skip -= 1
    model.train()
    log = (out / "train.log").open("a")
    while step < total:
        for _ in range(a.accum):
            if not order:
                order = list(range(len(train)))
                rng.shuffle(order)
            ids, ws, _ = train[order.pop()]
            x = torch.tensor([ids], device=dev)
            # 손실이 걸린 자리의 어휘 확률만 만든다 — 24만 어휘 × 전체 길이를 다 만들면 메모리가 두 배가 된다
            keep = torch.tensor([i for i in range(len(ids) - 1) if ws[i + 1] > 0], device=dev)
            w = torch.tensor([ws[i + 1] for i in keep.tolist()], device=dev)
            logits = model(input_ids=x, logits_to_keep=keep).logits[0].float()
            nll = torch.nn.functional.cross_entropy(logits, x[0, keep + 1], reduction="none")
            loss = (nll * w).sum() / w.sum().clamp(min=1.0)
            (loss / a.accum).backward()
            run_loss += loss.item() / a.accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % a.log_every == 0:
            msg = f"step {step}/{total} loss {run_loss / a.log_every:.4f} lr {sched.get_last_lr()[0]:.2e} {(time.time() - t0) / max(step - a.start_step, 1):.1f}s/step mem {torch.cuda.max_memory_allocated() / 1e9:.1f}GB"
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
            run_loss = 0.0
        if step % 20 == 0 or step == total:
            model.save_pretrained(out / "adapter")
            (out / "adapter" / "step.txt").write_text(str(step))
        if step % a.eval_every == 0 or step == total:
            ev = evaluate(model, held, tok, dev)
            print("eval", json.dumps(ev, ensure_ascii=False), flush=True)
            log.write("eval " + json.dumps(ev, ensure_ascii=False) + "\n")
            log.flush()
            model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")


if __name__ == "__main__":
    main()
