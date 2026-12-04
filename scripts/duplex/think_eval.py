"""생각 패스 시험지 — 학습에 안 쓴 통화(kind eval)의 나쵸 차례마다 그때까지의 진짜 대화를 넣고 두 가지를 잰다.

    FISH_SPEECH=… python think_eval.py CKPT NACHO RUN SAMPLES.pt OUT.json [--think-extra 글되살림.safetensors] [--n 8]

- 말 열기: 사람이 말하는 동안 열 확률(끼어들기)과, 마지막 어절을 들은 뒤 나쵸가 입을 다문 채 --after 초 안에 열 확률(대답).
  원래 차례 자리부터는 나쵸 소리 줄을 침묵으로 바꾸고 속말 덩이를 뺀다 — 원래 대답이 줄에 있으면 이미 연 것이라 잴 수 없다.
  칸마다 그 확률로 뽑는 duplex_listen --start-sample 과 같은 셈이다.
- 속말: 원래 차례 자리에서 여는 틀을 넣고 --n 개를 뽑는다(duplex_listen 과 같은 뽑기). judge_eval.py 가 로컬 모델로 매긴다.
- 모델 안 귀(--ear, train_duplex --ear --hear-self 판): self 갈래는 사람 말 글을 바깥에서 주지 않고, 통화를 처음부터 칸마다 들으며
  모델이 스스로 받아적은 글을 그 자리에 넣는다(나쵸 말은 원래 것). 받아적기 오류율을 통화마다 같이 남긴다(OUT 옆 .hear.json).
  스스로 받아적는 판은 글 몫에 받아적기도 있어 말 열기 확률을 <|im_end|> 하나의 몫으로 잰다.
  --split train 이면 같은 것을 학습 통화에서 뽑아 강화학습 재료로 쓴다(train_duplex --prefs, 토큰과 칸 자리를 같이 남긴다).
생각 패스 무게 = 나쵸판 + --think-extra + 학습한 LoRA 를 합친 무게(merged.safetensors, 학습 때 base 가 나쵸판 + --extra).
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("FISH_DRAMA3_FP8_EXPERTS", "0")
sys.path.insert(0, os.environ.get("FISH_SPEECH", "/workspace/drama3-lab/fish-speech"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.backbone import backbone_name  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.tower import TOWER_CHECKPOINT_PREFIXES, sample_top_k_top_p  # noqa: E402
from fish_speech.models.text2semantic.inference import load_codec_model  # noqa: E402
from fish_speech.models.text2semantic.sampling import DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_TOP_P  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from build_duplex import encode, heard_phrases  # noqa: E402
from textnorm import cer  # noqa: E402
from hearing import Hearing  # noqa: E402

SYSTEM = "<|im_start|>system\nfull-duplex phone call. speaker 0 is 나쵸, the assistant.<|im_end|>\n<|im_start|>assistant\n<|voice|>"
MAX_TEXT_RUN = 120
GIVEN, TEXT, EAR = 0, 1, 4
# 스스로 받아적을 때 한 번에 보는 칸 수와 앞에 깔아 두는 칸 수 — 학습 창(1000칸)보다 길게 이어 듣지 않는다
HEAR_SEG, HEAR_WARM = 1200, 400

p = argparse.ArgumentParser()
p.add_argument("ckpt"), p.add_argument("nacho"), p.add_argument("run"), p.add_argument("samples"), p.add_argument("out")
p.add_argument("--think-extra", nargs="*", default=[])
p.add_argument("--n", type=int, default=8)
p.add_argument("--calls", type=int, default=20, help="합성 통화와 진짜 박자 통화를 번갈아 이만큼")
p.add_argument("--split", default="eval", help="eval(학습에 안 쓴 통화) 또는 train(강화학습 재료 — 통화를 섞어 고른다)")
p.add_argument("--variants", default="heard,audio")
p.add_argument("--window", type=int, default=900, help="차례 앞으로 보는 칸 수 — 학습 창(1000칸)보다 조금 짧게")
p.add_argument("--after", type=float, default=2.0)
p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
p.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
p.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--ear", default="", help="ear_features.py 가 뽑은 소리 인코더 토큰 폴더 — 판에 귀 연결층(ear.*)이 있을 때")
p.add_argument("--hear-self", action="store_true", help="스스로 받아적는 판(train_duplex --hear-self) — 말 열기 확률을 <|im_end|> 몫으로")
p.add_argument("--hear-phrase", type=float, default=0.0, help="숨마다 덩이로 받아적는 판(train_duplex --hear-phrase 와 같은 초)")
p.add_argument("--hear-margin", type=float, default=1.0, help="받아적기 몫이 다음 칸 몫보다 이만큼(로그) 커야 적는다")
p.add_argument("--hear-only", action="store_true", help="스스로 받아적기와 그 오류율만 잰다(차례마다 뽑기 없음)")
p.add_argument("--hear-shift", type=int, default=0, help="학습 때 늦춘 칸 수(train_duplex --hear-shift) — heard 갈래 글도 그만큼 늦춘다")
args = p.parse_args()

t0 = time.time()
ckpt, run = Path(args.ckpt), Path(args.run)
model = FishOmniModel.from_pretrained(args.ckpt, devices=["cuda"], tower_device="cuda", dtype=torch.bfloat16)
model.requires_grad_(False)
backbone, tower, cfg, tok = model.backbone, model.audio_decoder, model.config, model.tokenizer
bb_params, tw_params = dict(backbone.named_parameters()), dict(tower.named_parameters())


def param(key):
    if key.startswith("audio_decoder"):
        old, new = next((o, n) for o, n in TOWER_CHECKPOINT_PREFIXES.items() if key.startswith(o))
        return tw_params[new + key[len(old):]]
    return bb_params[backbone_name(key)]


with torch.no_grad():
    for path in [args.nacho, *args.think_extra, run / "merged.safetensors"]:
        for key, value in load_file(str(path)).items():
            q = param(key)
            q.copy_(value.to(q.device, q.dtype))
del bb_params, tw_params
ad = {k: v.cuda().float() for k, v in load_file(str(run / "adapters.safetensors")).items()}
turn_bias = float(ad["turn.bias"])
TURN_ID = tok.encode("<|im_end|>\n").ids[0]
OPEN = [i for part in ("<|im_end|>\n", "<|im_start|>user\n", "<|speaker:0|>") for i in tok.encode(part).ids]
SP0, SP1 = tok.token_to_id("<|speaker:0|>"), tok.token_to_id("<|speaker:1|>")
VOICE_ID = tok.token_to_id("<|voice|>")
picker = Hearing(tok, cfg.semantic_start_token_id, SP1, TURN_ID, args.hear_margin, args.hear_phrase > 0) if args.hear_self else None
S = cfg.semantic_start_token_id
W = 1 + cfg.audio_decoder.num_codebooks
PREFIX = torch.tensor(tok.encode(SYSTEM).ids)
P = len(PREFIX)
codec = load_codec_model(ckpt / "codec.pth", "cuda", torch.bfloat16)
SR, FPS = codec.sample_rate, codec.sample_rate / codec.frame_length
AFTER = int(args.after * FPS)


def rows_of(codes: torch.Tensor) -> torch.Tensor:
    codes = codes.long()
    return torch.cat((codes[:1] + S, codes)).T


def embed_rows(rows: torch.Tensor) -> torch.Tensor:
    return tower.embed_backbone(rows, backbone.embed(rows[:, 0]))


SILENT = rows_of(encode(codec, np.zeros(SR, np.float32), SR))[10]
del codec
backbone.setup_caches(max_batch_size=args.n, max_seq_len=8192)
print(f"loaded {time.time() - t0:.0f}s", flush=True)


def adapter(x: torch.Tensor) -> torch.Tensor:
    x = x.float() - ad["user.mean"]
    return ad["user.g"] * x + F.linear(F.linear(x, ad["user.A"]), ad["user.B"])


def ear_of(sample):
    if "_ear" not in sample:
        base = Path(args.ear) / sample["name"]
        sample["_ear"] = (np.load(f"{base}.feat.npy", mmap_mode="r"), np.load(f"{base}.avail.npy"))
    return sample["_ear"]


def ear_tokens(sample, a: int, b: int) -> list[tuple[int, list[int]]]:
    """칸 a..b 에서 쓸 수 있게 되는 인코더 토큰 번호들(칸, 번호들) — 귀가 없으면 빈 것."""
    if not args.ear:
        return []
    cut = np.searchsorted(ear_of(sample)[1], np.arange(a, b + 1) / FPS, side="right")
    return [(a + i, list(range(cut[i], cut[i + 1]))) for i in np.nonzero(cut[1:] > cut[:-1])[0]]


def ear_embed(sample, tokens: list[int]) -> torch.Tensor:
    x = torch.from_numpy(np.asarray(ear_of(sample)[0][tokens], dtype=np.float32)).cuda()
    x = F.gelu(F.linear(F.layer_norm(x, (x.shape[-1],)), ad["ear.p1.weight"], ad["ear.p1.bias"]))
    return F.linear(x, ad["ear.p2.weight"], ad["ear.p2.bias"])


def open_prob(logits: torch.Tensor) -> torch.Tensor:
    return picker.open_prob(logits) if args.hear_self else logits.softmax(-1)[..., :S].sum(-1)


def build(sample, a: int, f: int, end: int, heard: list | None):
    """칸 a..end 의 줄 — 칸 f 부터는 나쵸가 입을 다문 것으로 둔다(침묵 소리 줄, 속말·도구 결과 없음). heard 는 넣을 사람 말 글.
    줄들, 나쵸 소리 줄 자리, 칸마다 말을 열지 고르는 자리(그 칸의 바깥 글을 다 받은 뒤), 귀 줄 자리와 인코더 토큰 번호."""
    extra: dict[int, list[tuple[int, int]]] = {}
    streams = ((sample["inject_events"], GIVEN, f), (ear_tokens(sample, a, end), EAR, end), (heard or [], GIVEN, end),
               (sample["text_events"], TEXT, f))
    for events, k, upto in streams:
        for fr, ids in events:
            if a <= fr < min(end, upto):
                extra.setdefault(fr - a, []).extend((i, k) for i in ids)
    counts = torch.ones(end - a, dtype=torch.long)
    given = torch.zeros(end - a, dtype=torch.long)
    for fr, toks in extra.items():
        counts[fr] += len(toks)
        given[fr] = sum(k in (GIVEN, EAR) for _, k in toks)
    first = P + torch.cumsum(counts, 0) - counts
    rows = torch.zeros((P + int(counts.sum()), W), dtype=torch.long)
    rows[:P, 0] = PREFIX
    ear_at, ear_tok = [], []
    for fr, toks in extra.items():
        o = int(first[fr])
        rows[o: o + len(toks), 0] = torch.tensor([VOICE_ID if k == EAR else i for i, k in toks])
        for n, (i, k) in enumerate(toks):
            if k == EAR:
                ear_at.append(o + n), ear_tok.append(i)
    self_at = first + counts - 1
    own = rows_of(sample["self"][:, a:end])
    own[f - a:] = SILENT.cpu()
    rows[self_at] = own
    return rows.cuda(), self_at.cuda(), (first + given - 1).cuda(), ear_at, ear_tok


def text_rows(ids) -> torch.Tensor:
    ids = torch.as_tensor(ids, device="cuda")
    rows = torch.zeros((len(ids), W), dtype=torch.long, device="cuda")
    rows[:, 0] = ids
    return rows


def logits_at(hidden: torch.Tensor) -> torch.Tensor:
    logits = backbone.compute_logits(hidden).float()
    logits[..., TURN_ID] += turn_bias
    return logits


@torch.inference_mode()
def transcribe(sample) -> list[tuple[int, list[int]]]:
    """모델 안 귀로 통화를 처음부터 칸마다 들으며 사람 말을 스스로 받아적는다 — 칸의 바깥 글 뒤에서 받아적기 몫이 다음 칸(소리) 몫보다
    크면 글 토큰(가장 큰 것)을 낸다. 나쵸 말(덩이·소리)은 원래 것. HEAR_SEG 칸마다 새로 시작하되 앞 HEAR_WARM 칸은 이미 적은 글과 함께 깔아 둔다."""
    T = sample["self"].shape[1]
    inject, burst = {}, {}
    for events, into in ((sample["inject_events"], inject), (sample["text_events"], burst)):
        for fr, ids in events:
            into.setdefault(fr, []).extend(ids)
    out: dict[int, list[int]] = {}
    picker.reset()
    for s0 in range(0, T, HEAR_SEG):
        w0, s1 = max(0, s0 - HEAR_WARM), min(T, s0 + HEAR_SEG)
        backbone.setup_caches(max_batch_size=1, max_seq_len=P + 4 * (s1 - w0) + 2048)
        pos = 0

        def run(emb):
            nonlocal pos
            h = backbone(inputs_embeds=emb.to(torch.bfloat16)[None], input_pos=torch.arange(pos, pos + len(emb), device="cuda"))[0]
            pos += len(emb)
            return h

        hidden = run(embed_rows(text_rows(PREFIX)).float())
        own = embed_rows(rows_of(sample["self"][:, w0:s1]).cuda()).float()
        own += adapter(embed_rows(rows_of(sample["user"][:, w0:s1]).cuda()))
        ears = dict(ear_tokens(sample, w0, s1))
        for fr in range(w0, s1):
            if fr in inject:
                hidden = run(embed_rows(text_rows(inject[fr])).float())
            if fr in ears:
                hidden = run(ear_embed(sample, ears[fr]))
            if fr < s0:
                if fr in out:
                    hidden = run(embed_rows(text_rows(out[fr])).float())
            else:
                while (tid := picker.pick(logits_at(hidden[-1]), fr, len(out.get(fr, [])))) is not None:
                    out.setdefault(fr, []).append(tid)
                    hidden = run(embed_rows(text_rows([tid])).float())
            if fr in burst:
                hidden = run(embed_rows(text_rows(burst[fr])).float())
            hidden = run(own[fr - w0: fr - w0 + 1])
    backbone.setup_caches(max_batch_size=args.n, max_seq_len=8192)
    return sorted(out.items())


@torch.inference_mode()
def probe(sample, a: int, f: int, end: int, heard: list | None) -> tuple[np.ndarray, list[list[int]]]:
    rows, self_at, decide, ear_at, ear_tok = build(sample, a, f, end, heard)
    emb = embed_rows(rows).float()
    emb[self_at] += adapter(embed_rows(rows_of(sample["user"][:, a:end]).cuda()))
    if ear_at:
        emb[torch.tensor(ear_at, device="cuda")] = ear_embed(sample, ear_tok)
    hidden = backbone(inputs_embeds=emb.to(torch.bfloat16)[None])[0]
    p_open = open_prob(logits_at(hidden[decide])).cpu().numpy()
    # 원래 차례 자리(칸 f 의 바깥 글 뒤)에서 여는 틀을 넣고 --n 개를 한 묶음으로 뽑는다
    pre = torch.cat((emb[: int(decide[f - a]) + 1], embed_rows(text_rows(OPEN)).float())).to(torch.bfloat16)
    hidden = backbone(inputs_embeds=pre[None].expand(args.n, -1, -1).contiguous())
    logits = logits_at(hidden[:, -1])
    said, done = [[] for _ in range(args.n)], torch.zeros(args.n, dtype=torch.bool)
    for t in range(MAX_TEXT_RUN):
        logits[:, S:] = -1e9
        pick = sample_top_k_top_p(logits, args.temperature, args.top_k, args.top_p)
        for i, v in enumerate(pick.tolist()):
            if not done[i]:
                done[i] = v == TURN_ID
                if not done[i]:
                    said[i].append(v)
        if done.all():
            break
        pos = torch.tensor([len(pre) + t], device="cuda")
        hidden = backbone(inputs_embeds=embed_rows(text_rows(pick)).to(torch.bfloat16)[:, None], input_pos=pos)
        logits = logits_at(hidden[:, -1])
    return p_open, said


def said_of(ids: list[int]) -> str:
    rest = ids[ids.index(SP0) + 1:]
    return tok.decode(rest[: rest.index(TURN_ID)] if TURN_ID in rest else rest).strip()


def heard_text(events) -> str:
    return tok.decode([i for _, ids in events for i in ids if i != SP1]).strip()


def hearing_cer(sample, mine: list) -> tuple[float, str, str]:
    """스스로 받아적은 글의 오류율 — 소리가 글과 맞는 사람 말 조각만(heard_bad 아님), 조각 칸 범위 안에 적은 글끼리 견준다."""
    bad = sample.get("heard_bad") or [False] * len(sample["heard_events"])
    pieces = []
    for (fr, ids), b in zip(sample["heard_events"], bad):
        if ids[0] == SP1 or not pieces:
            pieces.append([b, []])
        pieces[-1][1].append((fr, ids))
    errs, chars, gold_all, mine_all = 0.0, 0, [], []
    for b, events in pieces:
        if b:
            continue
        gold = heard_text(events)
        lo, hi = events[0][0] - 10, events[-1][0] + 10 + args.hear_shift
        said = heard_text([(fr, ids) for fr, ids in mine if lo <= fr <= hi])
        errs += cer(gold, said) * len(gold)
        chars += len(gold)
        gold_all.append(gold), mine_all.append(said)
    return errs / max(1, chars), " / ".join(gold_all), " / ".join(mine_all)


def transcript(sample, a: int, f: int) -> list[str]:
    events = [(fr, 0, ids) for fr, ids in sample["heard_events"] if a <= fr <= f]
    events += [(fr, 1, ids) for fr, ids in sample["inject_events"] if a <= fr < f]
    events += [(fr, 2, ids) for fr, ids in sample["text_events"] if a <= fr < f]
    lines = []
    for _, kind, ids in sorted(events, key=lambda e: (e[0], e[1])):
        if kind == 0:
            words = tok.decode([i for i in ids if i != SP1])
            if ids[0] == SP1 or not lines or not lines[-1].startswith("사람:"):
                lines.append("사람: " + words.strip())
            else:
                lines[-1] += words
        elif kind == 1:
            lines.append("[도구 결과] " + tok.decode(ids))
        else:
            lines.append("나쵸: " + said_of(ids))
    return lines


data = [d for d in torch.load(args.samples) if d["kind"] == args.split]
if args.split == "train":
    random.Random(args.seed).shuffle(data)
real = [d for d in data if d["name"].endswith("-real")]
synth = [d for d in data if not d["name"].endswith("-real")]
chosen = [d for pair in zip(synth, real) for d in pair] + synth[len(real):] + real[len(synth):]
chosen = chosen[: args.calls]
variants = args.variants.split(",")
records, hearing = [], {}
for d in chosen:
    t1 = time.time()
    gap = round(args.hear_phrase * FPS) if args.hear_phrase else -1
    bad = d.get("heard_bad") or [False] * len(d["heard_events"])
    heard_of = {"heard": [(fr, ids) for fr, ids, _ in heard_phrases(d["heard_events"], bad, SP1, gap, args.hear_shift)], "audio": None}
    if "self" in variants:
        heard_of["self"] = transcribe(d)
        rate, gold, mine = hearing_cer(d, heard_of["self"])
        hearing[d["name"]] = {"cer": round(rate, 4), "gold": gold, "self": mine}
        Path(args.out).with_suffix(".hear.json").write_text(json.dumps(hearing, ensure_ascii=False, indent=1))
        print(f"{d['name']}: 받아적기 오류율 {hearing[d['name']]['cer']:.3f} · {time.time() - t1:.0f}초", flush=True)
    if args.hear_only:
        continue
    T = d["self"].shape[1]
    heard_frames = sorted(fr for fr, _ in d["heard_events"])
    prev = -1
    for f, ids in sorted(d["text_events"], key=lambda e: e[0]):
        hs = [h for h in heard_frames if prev < h <= f]
        prev = f
        if f >= T:
            continue
        a, end = max(0, f - args.window), min(T, f + AFTER)
        u, h = (max(a, hs[0]), max(a, hs[-1])) if hs else (f, f)
        lines = transcript(d, a, f)
        for variant in variants:
            torch.manual_seed(args.seed)
            p_open, said = probe(d, a, f, end, heard_of[variant])
            records.append({
                "call": d["name"], "variant": variant, "sec": round(f / FPS, 2), "kind": "response" if hs else "other",
                "gap": round((f - h) / FPS, 2), "context": lines, "reference": said_of(ids),
                "samples": [tok.decode(s).strip() for s in said], "sample_ids": said, "frame": f, "start": a,
                "p_gold": round(float(p_open[f - a]), 4),
                "p_early": round(float(1 - np.prod(1 - p_open[u - a: h - a])), 4),
                "p_answer": round(float(1 - np.prod(1 - p_open[h - a:])), 4)})
    Path(args.out).write_text(json.dumps(records, ensure_ascii=False, indent=1))
    print(f"{d['name']}: 차례 {len(d['text_events'])} · {time.time() - t1:.0f}초", flush=True)

if hearing:
    print(f"받아적기 오류율 평균 {np.mean([h['cer'] for h in hearing.values()]):.3f}", flush=True)
for variant in variants:
    r = [x for x in records if x["variant"] == variant and x["kind"] == "response"]
    print(f"{variant}: 대답 차례 {len(r)} · {args.after:g}초 안에 열 확률 {np.mean([x['p_answer'] for x in r]):.2f} · "
          f"사람 말 도중 열 확률 {np.mean([x['p_early'] for x in r]):.2f}", flush=True)
print("EVAL-DONE", args.out, flush=True)
