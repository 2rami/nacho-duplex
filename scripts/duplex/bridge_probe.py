"""2단계 첫 걸음 — 말하기 쪽(drama-3 나쵸)이 글 대신 생각 쪽(Qwen)의 상태를 읽어도 같은 말을 하나.

    FISH_SPEECH=… FASTPATH_DIR=… python bridge_probe.py CKPT NACHO RUN MIXGATE --qwen THINK_RUN --ticks private/ticks-2.pt --to private/bridge-1

1단계는 두 쪽을 글로 잇는다: 생각 쪽이 쓴 토큰을 말하기 쪽이 제 임베딩 표로 다시 읽는다. 한 줄로 합치려면 말하기 쪽이 생각 쪽의
상태(숨은 값)를 직접 읽어야 하는데, 두 모델은 속으로 쓰는 말이 달라(같은 자리 가중치 코사인 0.1~0.7) 그대로는 못 읽는다.
여기서는 가장 싼 다리 하나를 본다 — 선형 변환 하나로 Qwen 의 상태를 drama-3 의 글 임베딩 자리에 옮긴다.
- 맞추기: 통화 줄(틱 줄)의 대답 토큰마다 (그 토큰을 읽은 뒤의 Qwen 상태, drama-3 의 그 토큰 임베딩) 짝으로 최소제곱을 푼다.
- 재기: 안 쓴 통화에서 옮긴 상태가 제 토큰의 임베딩에 가장 가까운 몫, 그리고 그 줄을 말하기 쪽에 글 대신 넣어 낸 소리.
토큰이 무엇인지만 옮겨지면 글로 잇는 것과 같다 — 이 다리가 서야 그 위에 「대화 흐름까지 읽는」 학습을 얹을 수 있다.
잰 것(think-4, 안 쓴 통화 40개 11,219토큰): 제 토큰으로 알아보는 몫이 입력 임베딩 99.8% → 4층 뒤 96.7% → 8층 89.1% → 16층 78.9% →
40층 뒤 73.0% → 끝 상태 69.5%. 깊이 갈수록 「지금 토큰」이 흐려진다(다음 토큰을 맞히는 쪽으로 쏠린다) — 무슨 말을 할지는 글(입력
임베딩)로 넘기고, 깊은 상태는 문맥으로 덧붙여야 한다. 그 꼴(「임베딩+끝 상태」)은 임베딩 다리를 먼저 풀고 남은 것을 상태로 푼다 —
둘을 이어 붙여 한 번에 풀면 값이 큰 상태 쪽에 능선 값이 맞춰져 임베딩 쪽이 눌린다(81%로 떨어졌다).
"""
import argparse
import json
import sys
from pathlib import Path

mine = argparse.ArgumentParser()
mine.add_argument("--ticks", required=True)
mine.add_argument("--to", required=True)
mine.add_argument("--fit", type=int, default=300)
mine.add_argument("--test", type=int, default=40)
mine.add_argument("--speak", type=int, default=5)
my, rest = mine.parse_known_args()
sys.argv = [sys.argv[0]] + rest
sys.path.insert(0, str(Path(__file__).parent))
import duplex_rt as R  # noqa: E402  (두 모델을 올린다 — 남은 인자는 엔진 것)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.generate import build_drama3_prompt  # noqa: E402

from build_ticks import TEXT  # noqa: E402

L = R.L
out = Path(my.to)
out.mkdir(parents=True, exist_ok=True)
R.make_fast()
torch.set_grad_enabled(False)
eng = R.QwenEngine()
body, qwen = eng.q.body, eng.q.tok
# 보통 낱말 토큰만 — 그 위 번호는 두 토크나이저가 따로 붙인 표시(틱·도구·소리)라 뜻이 다르다
PLAIN = min(qwen.get_added_vocab().values())
# 다리는 두 토크나이저가 보통 낱말에 같은 번호를 쓴다는 데 기댄다
probe = "안녕하세요, 내일 오후 세 시에 봬요."
assert R.tok.encode(probe).ids == qwen(probe, add_special_tokens=False)["input_ids"], "두 토크나이저의 번호가 다르다"
rows = torch.load(my.ticks)
# 층을 나온 값(잔차 줄)을 깊이마다 잡는다
TAPS = (3, 7, 11, 15, 23, 31, 39)
tapped: dict[int, torch.Tensor] = {}
for i in TAPS:
    body.model.layers[i].register_forward_hook(lambda m, x, y, i=i: tapped.__setitem__(i, y[0].float()))
number = lambda r: int("".join(c for c in r["name"] if c.isdigit()) or 1)  # noqa: E731
held = [r for r in rows if number(r) % 20 == 0][: my.test]
fit = [r for r in rows if number(r) % 20][: my.fit]


def states(row: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """통화 한 줄을 통째로 읽힌 Qwen 상태 [T, H], 토큰 [T], 대답 글의 보통 토큰 자리 [T]"""
    ids = row["ids"].long().cuda()
    said = (row["what"].long().cuda() == TEXT) & (ids < PLAIN)
    return body(input_ids=ids[None])[0].float(), ids, said


def pairs(some: list[dict]) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """(다리에 넣을 것마다의 값, drama-3 임베딩, 토큰) — 대답 글 토큰마다"""
    xs: dict[str, list[torch.Tensor]] = {}
    ys, ts = [], []
    for row in some:
        h, ids, said = states(row)
        e = body.embed(ids[said]).float()
        for name, x in (("입력 임베딩", e), ("끝 상태", h[said]), *((f"{i + 1}층 뒤", tapped[i][said]) for i in TAPS)):
            xs.setdefault(name, []).append(x)
        ys.append(R.backbone.embed(ids[said]).float())
        ts.append(ids[said])
    return {k: torch.cat(v) for k, v in xs.items()}, torch.cat(ys), torch.cat(ts)


def solve(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """y ≈ (x − xm) W + ym 의 최소제곱(작은 능선 값으로 붙든다)"""
    xm, ym = x.mean(0), y.mean(0)
    xc, yc = (x - xm).double(), (y - ym).double()
    gram = xc.T @ xc
    w = torch.linalg.solve(gram + 1e-3 * gram.diagonal().mean() * torch.eye(len(gram), device=x.device, dtype=torch.float64), xc.T @ yc)
    return w.float(), xm, ym


def score(pred: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> dict:
    table = torch.nn.functional.normalize(R.backbone.model.embed_tokens.weight[:PLAIN].float(), dim=-1)
    near = torch.cat([(torch.nn.functional.normalize(p, dim=-1) @ table.T).argmax(-1) for p in pred.split(2048)])
    return {"cos": round(float(torch.nn.functional.cosine_similarity(pred, y).mean()), 4), "top1": round(float((near == t).float().mean()), 4), "n": len(t)}


xs, y, _ = pairs(fit)
bridges = {name: solve(x, y) for name, x in xs.items()}
xt, yt, tt = pairs(held)
result = {"맞춘 토큰": len(y), "통화": [len(fit), len(held)]}
for name, x in xt.items():
    w, xm, ym = bridges[name]
    result[name] = score((x - xm) @ w + ym, yt, tt)
    print(name, result[name], flush=True)
# 토큰은 임베딩으로, 남은 것만 상태로
w, xm, ym = bridges["입력 임베딩"]
more = solve(xs["끝 상태"], y - ((xs["입력 임베딩"] - xm) @ w + ym))
result["임베딩+끝 상태"] = score((xt["입력 임베딩"] - xm) @ w + ym + (xt["끝 상태"] - more[1]) @ more[0] + more[2], yt, tt)
print("임베딩+끝 상태", result["임베딩+끝 상태"], flush=True)
torch.save({k: {"w": v[0].cpu(), "xm": v[1].cpu(), "ym": v[2].cpu()} for k, v in bridges.items()}, out / "bridge.pt")


def speak(prompt: torch.Tensor, emb: torch.Tensor) -> np.ndarray:
    """말하기 쪽에 줄(prompt) 대신 그 임베딩(emb)을 넣고 끝까지 읽힌다 — duplex_rt.Talker.feed·read 와 같은 차례"""
    t, n = eng.talker, len(prompt)
    t.reset()
    t.caches.use()
    hid = R.backbone(inputs_embeds=emb[None], input_pos=L.POSITIONS[:n])[0]
    R.tower.prefill(hid[:-1], L.POSITIONS[: n - 1], prompt[:-1], prompt[1:])
    t.last, t.hidden, t.recent = n - 1, hid[-1:], torch.cat((t.recent, prompt))[-64:]
    torch.manual_seed(0)
    t.graphs.start(t.hidden, t.last, t.recent, L.args.temperature, L.args.top_k, L.args.top_p)
    t.active = True
    codes = []
    for _ in range(700):
        row = t.step()
        if row is None:
            break
        codes.append(row[0, 1:])
    return R.audio_of(codes)


# 소리로는 토큰을 가장 잘 옮긴 꼴(입력 임베딩 다리)을 듣는다 — 글로 읽힌 것 · 다리로 읽힌 것 차례로
gap, parts, spoken, skipped = np.zeros(int(0.6 * L.SR), np.float32), [], [], {"도구·길이": 0, "토큰 갈림": 0}
for row in held:
    _, ids, said = states(row)
    at = said.nonzero()[:, 0].tolist()
    # 대답 덩이(이어진 자리)마다
    runs, run = [], []
    for p in at:
        if run and p != run[-1] + 1:
            runs.append(run)
            run = []
        run.append(p)
    for run in runs + [run] * bool(run):
        if len(spoken) >= my.speak:
            break
        text = qwen.decode(ids[run].tolist()).strip()
        if "<" in text or "function" in text or not 8 <= len(text) <= 120:
            skipped["도구·길이"] += 1
            continue
        prompt = build_drama3_prompt(text, R.tok, R.cfg).cuda()
        line, want = prompt[:, 0].tolist(), ids[run].tolist()
        start = next((i for i in range(len(line) - len(want) + 1) if line[i: i + len(want)] == want), None)
        if start is None:
            # 대답 글을 따로 떼어 토큰으로 가르면 줄 안에서와 달리 갈리는 때가 있다(앞뒤 띄어쓰기)
            skipped["토큰 갈림"] += 1
            continue
        plain = L.embed_rows(prompt)
        moved = plain.clone()
        moved[start: start + len(want)] = ((body.embed(ids[run]).float() - xm) @ w + ym).to(plain.dtype)
        a, b = speak(prompt, plain), speak(prompt, moved)
        parts += [a, gap, b, gap, gap]
        spoken.append({"text": text, "글": round(len(a) / L.SR, 2), "다리": round(len(b) / L.SR, 2),
                       "cos": round(float(torch.nn.functional.cosine_similarity(moved[start: start + len(want)].float(), plain[start: start + len(want)].float()).mean()), 4)})
        print(spoken[-1], flush=True)
print("건너뜀", skipped, flush=True)
result["읽힌 문장"] = spoken
if parts:
    sf.write(out / "speak.wav", np.concatenate(parts), L.SR)
(out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
print("BRIDGE-DONE", out, flush=True)
