"""말하기 쪽(drama-3 나쵸)의 전문가를 줄여도 같은 소리를 내나 — 2단계에서 억양 전문가를 128개로 줄이는 근거.

    FISH_SPEECH=… FASTPATH_DIR=… python talk_prune.py CKPT NACHO RUN MIXGATE --calls private/calls-sec5 --to private/prune-1

대본의 나쵸 대사 N개를 나쵸 목소리로 읽히고, 그 줄(글 + 나온 소리)을 통째로 다시 넣어 층마다 라우터가 고른 전문가를 센다
(글 칸·소리 칸 따로). 많이 불린 K개만 남긴 셈으로 라우터를 가린다 — 안 남긴 전문가의 점수에 큰 음수를 더하면
전문가 표를 잘라 낸 것(fastpath.prune_experts)과 같은 계산이다. 순서(--by)는 소리 칸만 본 것(sound)과 글 칸·소리 칸의 몫을
더한 것(both). 소리 칸만 보고 128개를 남기면 글 칸에서 불리던 전문가의 46%가 빠져(글을 읽는 쪽이 다른 전문가를 쓴다) 손실이
+8.8%, 24문장 중 2개가 끝없이 이어졌다. 견주는 것:
- 같은 줄에서 다음 소리 토큰을 맞히는 손실이 256개 때보다 얼마나 느나, 가장 높은 토큰이 256개 때와 같은 몫
- K개로 같은 문장을 다시 읽힌 소리(길이·끝없이 이어진 횟수) — 받아쓰기 견줌은 귀가 있는 기계에서(OUT/keep-K.wav + keep-K.json)
--teach N 은 재지 않고, 줄이기 전 모델이 대사 N개를 읽은 줄(글 줄 + 나온 소리 줄)을 OUT/teach-SKIP.pt 에 남긴다 — 줄인 모델을
되살리는 학습(train_talk_prune.py)의 본보기. 한 문장 2초쯤이라 --skip 으로 나눠 여러 개를 같이 돌린다.
--lora RUN 은 그 학습의 결과를 얹어 본다: LoRA 를 말 패스 무게에 합치고 RUN/prune.json 의 수·순서대로 가린 뒤, --like 의 문장들
(앞서 잰 keep-256.json)을 같은 씨앗으로 다시 읽혀 OUT/keep-K-lora.wav 로 남긴다 — 256개·학습 전 K개 소리와 받아쓰기로 견준다.
--read K 는 재지 않고 K개만 남겨(256 이면 안 줄인 모델) 대사 --n 개를 걸러 내지 않고 다 읽힌다. 판을 견줄 땐 이걸로 한다:
재는 길(기본)은 256개 모델이 제대로 못 읽은 문장을 빼고 시작해 256개 쪽 실패가 가려지고, 문장마다 한 번만 뽑으니 80문장으로는
끝없이 이어짐 0~3번이 판 차이인지 우연인지 못 가른다(줄이기 전 모델도 본보기 1,800줄 가운데 2.3%를 못 읽었다).
--tag 이름=[지시] 는 읽힐 문장마다 앞에 연기 지시를 붙인다(OUT/keep-K-…-이름) — 지시가 읽기를 해치는지(첫머리·끝이 빠짐, 끝없이
이어짐)를 지시 없이 읽은 같은 문장들과 견준다. 읽힌 소리 코드 줄은 OUT/이름.rows.pt 에도 남는다 — 「끝없이 이어짐」은 잡음이 아니라
앞 마디만 말하고 침묵에 갇혀 끝(EOS)을 못 내는 것이라, 그 자리를 코드로 볼 때 쓴다.
--boost W 는 --tag 와 같이 쓴다: 지시를 붙인 줄과 안 붙인 줄을 나란히 돌려, 칸마다 다음 소리 토큰 점수의 차이(지시가 바꾼 몫)를
W 배로 키워 뽑는다. 나쵸판은 지시를 붙여도 높이 ±1.5반음·세기 ±1.4dB 밖에 안 움직여 귀(tone_ear.py)가 못 가린다 — 방향은 맞으니
그 몫만 키운 소리를 만들어 본다(걸음마다 본체를 한 번 더 돌려 실시간 엔진에는 못 쓴다).
--lora 와 --teach 를 같이 주면 되살린 판이 읽은 줄을 OUT/tone-이름-SKIP.pt 에 남긴다(--tag·--boost 를 얹어) — 말투 학습의 본보기다.
--as [지시] 는 그 본보기를 배울 때 학생에게 보일 지시(비우면 --tag 의 지시): 「[단호하게]」처럼 그대로는 말투가 안 바뀌는 지시에
잘 먹는 다른 지시(「[화가 나서 단호하게]」)의 소리를 가르칠 때 쓴다.
--call 은 엔진이 통화에서 읽는 꼴(문장마다 따로, 지시도 문장마다, 한 줄에 이어서)로 읽힌다(OUT/…-call) — 엔진의 침묵 감시
(duplex_rt 의 --stall, 0 이면 끔)가 갇힌 문장을 다시 읽혀 살리는지 같은 씨앗으로 켜고 끈 것을 견준다.
"""
import argparse
import json
import random
import sys
from pathlib import Path

mine = argparse.ArgumentParser()
mine.add_argument("--calls", required=True)
mine.add_argument("--to", required=True)
mine.add_argument("--n", type=int, default=80)
mine.add_argument("--speak", type=int, default=24)
mine.add_argument("--lora", default="")
mine.add_argument("--step", type=int, default=0, help="--lora 의 중간 판(step-N). 0 이면 끝 판")
mine.add_argument("--like", default="", help="다시 읽힐 문장들(앞서 남긴 keep-256.json). 비우면 대사 --n 개 전부")
mine.add_argument("--read", type=int, default=0, help="재지 않고 전문가 이만큼만 남겨 대사를 읽힌다(256 이면 안 줄인 모델)")
mine.add_argument("--order", default="", help="--read 의 전문가 순서(usage.pt). --lora 면 그 판의 prune.json 것을 쓴다")
mine.add_argument("--tag", default="", help="읽힐 때(--read·--lora) 문장 앞에 붙일 연기 지시, 이름=[지시] 꼴. 채점할 글에는 안 넣는다")
mine.add_argument("--boost", type=float, default=0.0, help="--tag 의 지시가 바꾼 몫을 이만큼 곱해 읽힌다(1 이면 지시만 붙인 것과 같다)")
mine.add_argument("--as", dest="shown", default="", help="--lora --teach 의 본보기를 배울 때 학생에게 보일 지시(비우면 --tag 의 지시)")
mine.add_argument("--call", action="store_true", help="읽힐 때 엔진이 통화에서 하는 꼴로: 문장마다 따로(지시도 문장마다) 한 줄에 이어 읽힌다")
mine.add_argument("--teach", type=int, default=0)
mine.add_argument("--skip", type=int, default=0)
mine.add_argument("--by", choices=("sound", "both"), default="both")
mine.add_argument("--keeps", default="192,160,128", help="다시 읽혀 볼 전문가 수들")
my, rest = mine.parse_known_args()
sys.argv = [sys.argv[0]] + rest
sys.path.insert(0, str(Path(__file__).parent))
import duplex_rt as R  # noqa: E402  (나쵸판을 올린다 — 남은 인자는 엔진 것)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

L = R.L
out = Path(my.to)
out.mkdir(parents=True, exist_ok=True)
torch.set_grad_enabled(False)
# 빠른 길(FP8)로 바꾸기 전에 합친다
healed = R.heal_talker(Path(my.lora), my.step) if my.lora else {}
R.make_fast()
TOP, S, SOUNDS = R.cfg.text.num_experts_per_tok, R.S, R.cfg.audio_decoder.vocab_size


class Masked(nn.Module):
    """라우터 점수에 가림값을 더하고, 세는 중이면 고른 전문가를 칸 갈래(0 글 · 1 소리)마다 센다"""

    # 지금 넣는 줄의 칸마다 갈래 — 세는 중일 때만 채운다(말 걸음 graph 를 잡을 때는 비어 있어야 세는 계산이 graph 에 안 든다)
    kinds: torch.Tensor | None = None

    def __init__(self, gate: nn.Linear):
        super().__init__()
        self.gate = gate
        self.mask = torch.zeros(gate.out_features, device=gate.weight.device, dtype=gate.weight.dtype)
        self.picked = torch.zeros((2, gate.out_features), dtype=torch.long, device=gate.weight.device)

    def forward(self, x):
        y = self.gate(x) + self.mask
        if Masked.kinds is not None:
            ids = y.float().topk(TOP, -1).indices
            for kind in (0, 1):
                self.picked[kind] += torch.bincount(ids[Masked.kinds == kind].flatten(), minlength=self.picked.shape[1])
        return y


# 엔진을 짓기 전에 끼운다 — 말 걸음 graph 가 가림값 더하기까지 잡아야 가린 채로 읽힌다(가림값은 같은 자리를 고쳐 쓴다)
gates = []
for layer in R.backbone.model.layers:
    layer.mlp.gate = Masked(layer.mlp.gate)
    gates.append(layer.mlp.gate)
eng = R.Engine()
talker, spare = eng.talker, eng.thinker.caches

lines, seen = [], set()
for f in sorted(f for d in my.calls.split(",") for f in Path(d).glob("*-dialog.json")):
    for s in json.loads(f.read_text())["segs"]:
        t = s["text"].strip()
        if s["spk"] == "nacho" and 8 <= len(t) <= 60 and "<" not in t and t not in seen:
            seen.add(t)
            lines.append(t)
    if not my.teach and len(lines) >= 4 * my.n:
        break
random.Random(0).shuffle(lines)
if my.teach and not my.lora:
    made = []
    for i, text in enumerate(lines[my.skip: my.skip + my.teach]):
        torch.manual_seed(my.skip + i)
        prompt, rows = talker.aloud(text)
        if 5 <= len(rows) < 690:
            made.append({"text": text, "prompt": prompt.cpu(), "rows": torch.cat(rows).cpu()})
        if i % 100 == 99:
            torch.save(made, out / f"teach-{my.skip}.pt")
            print(f"본보기 {len(made)}/{i + 1}", flush=True)
    torch.save(made, out / f"teach-{my.skip}.pt")
    print("TEACH-DONE", len(made), f"(대사 {len(lines)}개 중 {my.skip}~)", flush=True)
    sys.exit()
lines = lines if my.teach else lines[: my.n]
if my.lora or my.read:
    kept = my.read or healed["keep"]
    order = torch.load(my.order or healed["order"])["order"].cuda()
    for layer, g in enumerate(gates):
        g.mask[order[layer, kept:]] = -1e4
    label, _, tag = my.tag.partition("=")

    def boosted(text: str, limit: int = 700) -> list[torch.Tensor]:
        head = R.backbone.lm_head
        talker.reset()
        talker.started = True
        talker.feed(R.build_drama3_prompt(f"{tag} {text}", R.tok, R.cfg, history=[]).cuda())
        plain = R.build_drama3_prompt(text, R.tok, R.cfg, history=[]).cuda()
        # 지시 없는 줄은 안 쓰는 기억(생각 패스 것)에 넣는다 — 말 패스 기억은 talker.step 이 걸음마다 되돌려 쥔다
        spare.use()
        spare.clear()
        bare = R.backbone(inputs_embeds=L.embed_rows(plain)[None], input_pos=L.POSITIONS[: len(plain)])[0][-1:]
        at = len(plain)
        talker.graphs.start(talker.hidden, talker.last, talker.recent, L.args.temperature, L.args.top_k, L.args.top_p)
        talker.active = True
        rows = []
        for _ in range(limit):
            told, base = (head.full(h).float()[0, S: S + SOUNDS].log_softmax(-1) for h in (talker.hidden, bare))
            push = (my.boost - 1) * (told - base)
            # 끝 표시는 건드리지 않는다: 키운 뒤에도 소리 토큰 전체의 무게가 지시 붙인 줄 그대로여야 끝을 제때 낸다
            talker.lean[S: S + SOUNDS] = (push - torch.logsumexp(told + push, -1)).to(talker.lean)
            talker.lay()
            row = talker.step()
            if row is None:
                break
            rows.append(row)
            spare.use()
            bare = R.backbone(inputs_embeds=L.embed_rows(row)[None], input_pos=L.POSITIONS[at: at + 1])[0][-1:]
            at += 1
        talker.active = False
        talker.lean.zero_()
        talker.lay()
        return rows

    def read(text: str) -> list[torch.Tensor]:
        if my.boost:
            return boosted(text)
        if not my.call:
            return talker.aloud(f"{tag} {text}".strip())[1]
        parts = L.sentences(text)
        talker.reset()
        for part in parts:
            talker.push(f"{tag} {part}".strip())
        rows = []
        while (talker.active or talker.queue) and len(rows) < 700 * len(parts):
            row = talker.step()
            rows.append(row if row is not None else L.SILENT)
        return rows

    if my.teach:
        def prompt_of(said: str) -> torch.Tensor:
            return R.build_drama3_prompt(said.strip(), R.tok, R.cfg, history=[]).cpu()

        made = []
        for i, text in enumerate(lines[my.skip: my.skip + my.teach]):
            torch.manual_seed(my.skip + i)
            rows = read(text)
            if 5 <= len(rows) < 690:
                # prompt 는 학생이 볼 줄, told·plain 은 본보기가 지시를 붙이고·떼고 본 줄(학습 때 지시가 바꾼 몫을 칸마다 다시 잰다)
                made.append({"text": text, "boost": my.boost, "prompt": prompt_of(f"{my.shown or tag} {text}"), "told": prompt_of(f"{tag} {text}"),
                             "plain": prompt_of(text), "rows": torch.cat(rows).cpu()})
            if i % 100 == 99:
                print(f"본보기 {len(made)}/{i + 1}", flush=True)
        torch.save(made, out / f"tone-{label or 'none'}-{my.skip}.pt")
        print("TONE-TEACH-DONE", label or "none", len(made), flush=True)
        sys.exit()
    gap, parts, cuts, at, runaway, mute, stalls, pushes = np.zeros(int(0.5 * L.SR), np.float32), [], [], 0.0, 0, 0, 0, 0
    drawn = []
    for text in [c["text"] for c in json.loads(Path(my.like).read_text())] if my.like else lines:
        torch.manual_seed(lines.index(text))
        rows = read(text)
        drawn.append(torch.cat(rows).cpu() if rows else None)
        stalls += len(talker.stalls)
        pushes += talker.pushes
        runaway += len(rows) >= 700 * (len(L.sentences(text)) if my.call else 1)
        mute += not rows
        x = R.audio_of([r[0, 1:] for r in rows]) if rows else gap
        cuts.append({"text": text, "start": round(at, 3), "end": round(at + len(x) / L.SR, 3)})
        at += (len(x) + len(gap)) / L.SR
        parts += [x, gap]
    name = f"keep-{kept}" + (f"-lora{my.step or ''}" if my.lora else "") + (f"-{label}" if label else "") + ("-call" if my.call else "")
    sf.write(out / f"{name}.wav", np.concatenate(parts), L.SR)
    torch.save(drawn, out / f"{name}.rows.pt")
    (out / f"{name}.json").write_text(json.dumps(cuts, ensure_ascii=False, indent=1))
    print("읽힘", name, {"문장": len(cuts), "끝없이 이어짐": int(runaway), "소리 없음": int(mute), "긴 쉼 끊음": pushes, "갇혀서 다시 읽힘": stalls,
                       "길이 합": round(sum(c["end"] - c["start"] for c in cuts), 1)}, flush=True)
    print("PRUNE-DONE", out, flush=True)
    sys.exit()


def whole(prompt: torch.Tensor, rows: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """읽힌 줄을 통째로 다시 넣는다 — 소리 칸마다 다음 소리 토큰의 점수 [칸, 소리 어휘] 와 실제로 나온 토큰"""
    line = torch.cat([prompt] + rows)
    P, n = len(prompt), len(line)
    # 말 패스의 기억을 건드리지 않게 안 쓰는 기억(생각 패스 것)에 넣는다
    spare.use()
    spare.clear()
    h = R.backbone(inputs_embeds=L.embed_rows(line)[None], input_pos=L.POSITIONS[:n])[0]
    return R.backbone.lm_head.full(h[P - 1: n - 1]).float()[:, S: S + SOUNDS], line[P:, 0] - S


base = []
for i, text in enumerate(lines):
    torch.manual_seed(i)
    prompt, rows = talker.aloud(text)
    if not 5 <= len(rows) < 690:
        continue
    Masked.kinds = (torch.arange(len(prompt) + len(rows), device="cuda") >= len(prompt)).long()
    logits, target = whole(prompt, rows)
    Masked.kinds = None
    base.append((i, text, prompt, rows, logits.argmax(-1)))
picked = torch.stack([g.picked for g in gates])
part = picked.float() / picked.sum(-1, keepdim=True)
order = (part[:, 1] if my.by == "sound" else part.sum(1)).argsort(-1, descending=True)
torch.save({"order": order.cpu(), "picked": picked.cpu()}, out / "usage.pt")
share = {k: [round(float((picked[:, kind].gather(1, order[:, :k]).sum(1) / picked[:, kind].sum(1)).mean()), 4) for kind in (1, 0)]
         for k in (64, 96, 128, 160, 192)}
print(f"문장 {len(base)} · 소리 칸 {int(picked[0, 1].sum()) // TOP} · 글 칸 {int(picked[0, 0].sum()) // TOP}", flush=True)
print("많이 불린 K개의 몫(소리 칸, 글 칸)", share, flush=True)


def keep(k: int) -> None:
    for layer, g in enumerate(gates):
        g.mask.zero_()
        g.mask[order[layer, k:]] = -1e4


table = {}
for k in (256, 192, 160, 128, 96, 64):
    keep(k)
    loss, same, n = 0.0, 0, 0
    for _, _, prompt, rows, top in base:
        logits, target = whole(prompt, rows)
        loss += float(F.cross_entropy(logits, target, reduction="sum"))
        same += int((logits.argmax(-1) == top).sum())
        n += len(target)
    table[k] = {"손실": round(loss / n, 4), "같은 토큰": round(same / n, 4)}
    print(k, table[k], flush=True)

gap, spoken = np.zeros(int(0.5 * L.SR), np.float32), {}
for k in [256] + [int(k) for k in my.keeps.split(",")]:
    keep(k)
    parts, cuts, at, runaway, mute = [], [], 0.0, 0, 0
    for i, text, _, _, _ in base[: my.speak]:
        torch.manual_seed(i)
        rows = talker.aloud(text)[1]
        runaway += len(rows) >= 700
        mute += not rows
        x = R.audio_of([r[0, 1:] for r in rows]) if rows else gap
        cuts.append({"text": text, "start": round(at, 3), "end": round(at + len(x) / L.SR, 3)})
        at += (len(x) + len(gap)) / L.SR
        parts += [x, gap]
    sf.write(out / f"keep-{k}.wav", np.concatenate(parts), L.SR)
    (out / f"keep-{k}.json").write_text(json.dumps(cuts, ensure_ascii=False, indent=1))
    spoken[k] = {"문장": len(cuts), "끝없이 이어짐": int(runaway), "소리 없음": int(mute), "길이 합": round(sum(c["end"] - c["start"] for c in cuts), 1)}
    print("읽힘", k, spoken[k], flush=True)
keep(256)
(out / "result.json").write_text(json.dumps({"문장": len(base), "순서": my.by, "몫": share, "표": table, "읽힘": spoken}, ensure_ascii=False, indent=1))
print("PRUNE-DONE", out, flush=True)
