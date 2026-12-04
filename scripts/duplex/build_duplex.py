"""구운 두 채널 통화(+ align_calls 의 어절 시각)를 drama 전이중(한 모델) 학습 꼴로 바꾼다.

    python build_duplex.py CALLS_DIR SAMPLES.pt CKPT_DIR [--phone 0.7]

- self[10, T]  칸(2048 표본 = 0.046초)마다 나쵸 채널을 코덱으로 다시 인코딩한 코드 — 모델이 낼 것이자 다음 칸 입력. 침묵도 코드로 둔다.
- user[10, T]  사람 채널 코드 — 전화 음질 흉내(대역 제한·잡음·크기)를 확률 --phone 으로 씌운 뒤 인코딩.
- weight[T]    소리 손실 칸 무게: 말 시작·끝 언저리를 무겁게, 긴 침묵을 가볍게.
글은 (칸, 토큰들) 덩이로 두고 학습이 그 칸 소리 줄 앞에 글 줄로 끼운다(train_duplex.interleave).
- text_events  나쵸 속말 — 차례마다 그 차례에 소리 낸 말 전체를 말 시작 LEAD 초 앞 한 칸에 drama-3 본디 TTS 꼴로 몰아 둔다:
               <|im_end|> <|im_start|>user <|speaker:0|> 말 <|im_end|> <|im_start|>assistant <|voice|>. 첫 <|im_end|> 가 「말 시작」이다.
               이 꼴이면 학습 안 한 나쵸판도 대화 중간에서 덩이를 읽는다(오류율 0.19, 꼴 없는 맨 덩이는 0.99 — read_native.py).
               (칸마다 한 토큰씩 흩어 두면 토큰마다 소리 줄 숨은 상태에서 맞혀야 해 200걸음 뒤에도 글 손실 7 — 앞 글을 안 읽었다.)
               끼어들어 끊긴 말은 소리 낸 어절까지만, 맞장구도 적는다. 맡기기는 그 말 뒤에 <ask>…</ask> 를 잇는다 — 도구 부르기다.
- inject_events 바깥에서 들어오는 글(도구 결과 <result>…</result>) — 입력만.
- heard_events  사람 말 받아쓰기 — 어절마다 끝나고 HEARD_DELAY 뒤 칸에(차례 첫머리 <|speaker:1|>), 입력만.
2026-11-24 관문 시험에서 drama-3 본체가 글 대화(맡기기 포함)와 나쵸 소리를 함께 배울 수 있음을 확인한 뒤의 꼴이다.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.environ.get("FISH_SPEECH", "/workspace/drama3-lab/fish-speech"))
from fish_speech.models.text2semantic.inference import load_codec_model  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from textnorm import clean, mismatched, norm, squash  # noqa: E402
from ear_noise import Noise  # noqa: E402

LEAD = 0.3
# 흘려 받아쓰기는 어절이 끝난 뒤에야 글이 나온다
HEARD_DELAY = 0.3
SPEAKER = {"nacho": "<|speaker:0|>", "user": "<|speaker:1|>"}
SYSTEM_DEFAULT = "full-duplex phone call. speaker 0 is 나쵸, the assistant."


def system_prompt(text: str = "") -> str:
    """줄 맨 앞에 넣는 시스템 프롬프트 — 통화마다 다른 글(주인·통화 종류·미리 아는 것·도구, gen_dialogues --secretary 의 "system")을
    받는다. 비우면 그 전 판들이 배운 한 줄. 학습(train_duplex)과 듣기(duplex_listen·duplex_rt)가 같은 글을 써야 한다."""
    return f"<|im_start|>system\n{text or SYSTEM_DEFAULT}<|im_end|>\n<|im_start|>assistant\n<|voice|>"
SPEECH_W, SILENCE_W, EDGE_W, EDGE = 1.0, 0.3, 2.0, 3


def phone(x: np.ndarray, sr: int, rng: random.Random) -> np.ndarray:
    """통화 쪽 소리 — 광대역(16k)·협대역(8k) 대역 제한, 바닥 잡음, 크기 흔들기."""
    import soxr

    band = rng.choice([8000, 16000, 16000])
    y = soxr.resample(soxr.resample(x, sr, band), band, sr)[: len(x)]
    y = y * 10 ** (rng.uniform(-12, 3) / 20)
    y = y + np.random.default_rng(rng.randrange(1 << 30)).normal(0, 10 ** (rng.uniform(-70, -45) / 20), len(y))
    return np.clip(y, -1, 1).astype(np.float32)


def heard_pieces(text: str, words: list[dict]) -> list[str]:
    """정렬 조각마다 생각 패스에 넣을 글 — 원문의 띄어쓰기와 문장부호를 되살린다(새 어절이면 앞에 공백).
    정렬기는 낱말 안도 쪼개고(「병원이었나」 → 「병원」「이었나」) 부호를 뗀다. 조각마다 공백을 붙여 넣던 판은 자유 통화 사람 줄
    1,185개 중 698개에 가짜 띄어쓰기를 만들었고(「누구 야 사람 이야」) 물음표도 없었다 — 실시간 받아쓰기는 「누구야? 사람이야?」로
    들어와 학습과 달랐다(2026-12-01). 조각을 원문에 못 맞추는 줄은 옛 꼴(조각마다 공백)로 둔다."""
    whole, out, i = clean(text), [], 0
    for w in words:
        key, start = squash(w["w"]), i
        while i < len(whole) and whole[i].isspace():
            i += 1
        j, got = i, ""
        while j < len(whole) and len(got) < len(key):
            got += squash(whole[j])
            j += 1
        if not key or got != key:
            return [" " + x["w"] for x in words]
        while j < len(whole) and not whole[j].isspace() and not squash(whole[j]):
            j += 1
        out.append((" " if i > start else "") + whole[i:j])
        i = j
    return out


def heard_events(tok, segs: list[dict], fps: float, offset: float = 0.0, noise=None) -> list[tuple[int, list[int]]]:
    """noise(ear_noise.Noise)를 주면 어절마다 흘림 귀가 틀리게 듣는 꼴·쪼개 보내는 꼴로 바꿔 넣는다 — 조각이 어절 그대로인 통화
    (사람 줄을 소리 없이 구운 것)에만 쓴다. 쪼갠 조각은 한 칸에 이어 넣되 조각마다 따로 토큰으로 바꾼다(실시간이 그렇게 넣는다)."""
    out = []
    for s in segs:
        if s["spk"] == "nacho":
            continue
        words = s.get("words", [])
        # 원문 없이 어절만 오는 길(duplex_try 의 Whisper 어절)은 어절마다 띄운다
        texts = heard_pieces(s["text"], words) if "text" in s else [" " + w["w"] for w in words]
        spoken = [(w, t) for w, t in zip(words, texts) if w["spoken"]]
        for j, (w, t) in enumerate(spoken):
            if noise:
                parts = noise.word(t.strip())
                parts[0] = ("" if j == 0 else " ") + parts[0]
                ids = [i for part in parts for i in tok.encode(part).ids]
            else:
                ids = tok.encode(t.lstrip() if j == 0 else t).ids
            out.append((int((w["end"] - offset + HEARD_DELAY) * fps), [tok.token_to_id(SPEAKER["user"])] * (j == 0) + ids))
    return out


def heard_phrases(events: list[tuple[int, list[int]]], bad: list[bool], speaker: int, gap: int, shift: int = 0) -> list[tuple[int, list[int], bool]]:
    """어절마다의 사람 말 글을 숨(어절 글 칸 사이가 gap 칸 넘게 벌어진 곳)·차례 첫머리마다 끊어, 덩이의 마지막 어절 칸 + shift 에
    한꺼번에 둔다 — 모델 안 귀가 덩이를 다 듣고 받아적게. 어절마다 그 칸에 적게 하면 뒤 말을 못 듣고 앞뒤로 짐작해
    「삼 분은」을 「산부인과는」으로 적었다(duplex-24 혼자 받아적기 CER 0.64). (칸, 토큰들, 덩이 안에 어긋난 조각이 있나)"""
    out = []
    for (f, ids), b in zip(events, bad):
        if out and ids[0] != speaker and f - out[-1][0] <= gap:
            out[-1] = (f, out[-1][1] + ids, out[-1][2] or b)
        else:
            out.append((f, list(ids), b))
    return [(f + shift, ids, b) for f, ids, b in out]


def heard_bad(segs: list[dict], limit: float) -> list[bool]:
    """heard_events 와 같은 차례로 어절마다 그 조각 소리가 글과 어긋났나(받아쓰기 CER > limit) — 진짜 박자 통화는 사람 쪽을 한 번만
    구워 조각의 38%가 0.15 를 넘는다. 모델 안 귀가 받아적기를 배울 때 이런 조각의 글은 맞힐 거리에서 뺀다."""
    out = []
    for s in segs:
        if s["spk"] == "nacho":
            continue
        bad = "asr" in s and len(norm(s["text"])) > 3 and mismatched(s["text"], s["asr"], limit)
        out += [bad] * sum(w["spoken"] for w in s.get("words", []))
    return out


def turn_burst(tok, said: str, who: str = "nacho") -> list[int]:
    """차례 하나를 본디 TTS 꼴 덩이로 — 글 조각마다 따로 토큰화한다(이어 붙이면 이음매 토큰이 바뀐다, build_drama3_prompt).
    who 가 "user" 면 상대 차례다: 그 뒤에 상대의 소리 줄을 이어 넣으면 drama-3 의 이력(앞 차례의 글 + 소리) 꼴이 된다."""
    parts = ("<|im_end|>\n", "<|im_start|>user\n", f"{SPEAKER[who]} {said}", "<|im_end|>\n", "<|im_start|>assistant\n<|voice|>")
    return [i for part in parts for i in tok.encode(part).ids]


# 속말 덩이(나쵸 첫 마디 LEAD 전)가 앞 사람 마지막 어절(HEARD_DELAY 뒤 글)보다 HEARD_MARGIN 은 늦게 오도록 나쵸 차례를 늦춘다.
# 원래 틈(상황극 중앙값 0.44초)대로면 덩이의 74%(공개 대담 영상 36%)가 질문 끝을 못 듣고 쓰였고 27% 는 사람이 말하는 도중에 열려,
# 생각 패스가 들은 말 대신 틀말을 쓰고 사람 말 위에 말을 얹었다. 맞장구처럼 짧은 겹침(BACKCHANNEL 초 이하)은 그대로 둔다
HEARD_MARGIN = 0.1
BACKCHANNEL = 1.0


def retime(stereo: np.ndarray, sr: int, segs: list[dict], rng: random.Random | None = None,
           late: tuple[float, float] = (0.0, 0.0)) -> tuple[np.ndarray, list[dict], float]:
    """두 채널에 침묵을 끼워(나쵸는 그 차례 시작, 사람은 앞 차례 끝 — 둘 다 그 채널이 조용한 자리) 같은 길이만큼 늘린다.
    late = (확률, 최대 초): 그 확률로 나쵸 차례를 0~최대 초 더 늦춘다. 대본의 나쵸는 늘 말 끝 0.7초 뒤에 열어, 모델이 그 한 묶음
    (0.37초)에서만 말을 열고 거기서 안 열면 확률이 0.00 으로 떨어져 끝내 대답하지 않았다(실시간 call0100 세 번째 질문)."""
    ins = {"nacho": [], "user": []}

    def shift(spk: str, t: float) -> float:
        return t + sum(d for ti, d in ins[spk] if ti <= t)

    for i, s in enumerate(segs):
        sp = [w for w in s.get("words", []) if w["spoken"]] if s["spk"] == "nacho" else []
        prev = next((u for u in reversed(segs[:i]) if u["spk"] != "nacho" and any(w["spoken"] for w in u.get("words", []))), None)
        if not sp or prev is None:
            continue
        uend, start = [w for w in prev["words"] if w["spoken"]][-1]["end"], sp[0]["start"]
        need = shift("user", uend) + HEARD_DELAY + HEARD_MARGIN + LEAD - shift("nacho", start)
        if start < uend and s["end"] - s["start"] <= BACKCHANNEL:
            continue
        extra = rng.uniform(0, late[1]) if rng is not None and rng.random() < late[0] else 0.0
        if need <= 0 and extra == 0:
            continue
        need = max(need, 0.0) + extra
        ins["nacho"].append((start, need))
        ins["user"].append((uend + 1e-4, need))
    out = []
    for c, spk in enumerate(("user", "nacho")):
        x, pieces, at = stereo[:, c], [], 0
        for ti, d in sorted(ins[spk]):
            k = min(len(x), int(round(ti * sr)))
            pieces += [x[at:k], np.zeros(int(round(d * sr)), np.float32)]
            at = k
        out.append(np.concatenate(pieces + [x[at:]]))
    n = min(map(len, out))
    new = json.loads(json.dumps(segs))
    for s in new:
        spk = "nacho" if s["spk"] == "nacho" else "user"
        s["start"], s["end"] = shift(spk, s["start"]), shift(spk, s["end"])
        for w in s.get("words", []):
            w["start"], w["end"] = shift(spk, w["start"]), shift(spk, w["end"])
        for e in s.get("events", []):
            if "result_at" in e:
                e["result_at"] = shift("nacho", e["result_at"])
    return np.stack([o[:n] for o in out], 1), new, sum(d for _, d in ins["nacho"])


def nacho_events(tok, segs: list[dict], fps: float) -> tuple[list[tuple[int, list[int]]], list[tuple[int, list[int]]]]:
    """나쵸 차례마다 속말 덩이, 도구 결과 덩이."""
    text, inject = [], []
    for s in segs:
        if s["spk"] != "nacho":
            continue
        words = s.get("words", [])
        spoken = [w for w in words if w["spoken"]]
        # 다 말한 차례는 문장부호가 살아 있는 원래 글, 끊긴 차례는 소리 낸 어절만
        said = s["text"] if spoken and len(spoken) == len(words) else " ".join(w["w"] for w in spoken)
        said += "".join(f" <ask>{e['ask']}</ask>" for e in s.get("events", []) if "ask" in e)
        if said.strip():
            text.append((int(((spoken[0]["start"] if spoken else s["start"]) - LEAD) * fps), turn_burst(tok, said.strip())))
        inject += [(int(e["result_at"] * fps), tok.encode(f"<result>{e['result']}</result>").ids)
                   for e in s.get("events", []) if "result" in e]
    return text, inject


@torch.inference_mode()
def encode(codec, x: np.ndarray, sr: int) -> torch.Tensor:
    assert sr == codec.sample_rate
    wav = torch.from_numpy(x).cuda()[None, None].to(next(codec.parameters()).dtype)
    idx, lens = codec.encode(wav, torch.tensor([len(x)], device="cuda"))
    return idx[0, :, : lens[0]].cpu()


def main() -> None:
    global HEARD_DELAY
    ap = argparse.ArgumentParser()
    ap.add_argument("calls")
    ap.add_argument("samples")
    ap.add_argument("ckpt")
    ap.add_argument("--phone", type=float, default=0.7)
    ap.add_argument("--max-cer", type=float, default=0.15)
    ap.add_argument("--max-cer-real", type=float, default=0.35,
                    help="진짜 박자 통화(-real) 문턱 — 군말·끊긴 말이 많아 0.15 면 2분 반 덩어리가 조각 하나로 통째로 빠진다")
    ap.add_argument("--heard-delay", type=float, default=HEARD_DELAY,
                    help="어절이 끝나고 글이 나오기까지(초) — 모델 안 귀(소리 인코더)가 스스로 받아적으면 인코더 늦음만큼 늘린다")
    ap.add_argument("--user-wav", default="", help="사람 채널(늦춤·전화 음질까지 씌운 것)을 16kHz 로 통화마다 적을 폴더 — 소리 인코더 재료")
    ap.add_argument("--ear-noise", default="", help="흘림 귀가 틀리는 꼴의 표(ear_noise.py) — 사람 줄을 소리 없이 구운 통화의 사람 말 글에 섞는다")
    ap.add_argument("--noise-p", type=float, default=0.7, help="그 표를 쓸 통화 비율(나머지는 대본 글 그대로). 쓰는 통화의 절반은 조각으로도 쪼갠다")
    ap.add_argument("--late", type=float, nargs=2, default=(0.0, 0.0), metavar=("확률", "최대초"),
                    help="나쵸 차례를 그 확률로 0~최대초 더 늦춘다(retime) — 늦게 열어도 되는 것을 배우게")
    a = ap.parse_args()
    HEARD_DELAY = a.heard_delay
    table = json.loads(Path(a.ear_noise).read_text()) if a.ear_noise else None
    if a.user_wav:
        import soxr

        Path(a.user_wav).mkdir(parents=True, exist_ok=True)
    ckpt = Path(a.ckpt)
    codec = load_codec_model(ckpt / "codec.pth", "cuda", torch.bfloat16)
    tok = Tokenizer.from_file(str(ckpt / "tokenizer.json"))
    assert all(tok.token_to_id(t) is not None for t in SPEAKER.values()), SPEAKER
    fps = codec.sample_rate / codec.frame_length
    samples, dropped = [], 0
    for meta_path in sorted(Path(a.calls).glob("call*.json")):
        meta = json.loads(meta_path.read_text())
        segs = meta["segs"]
        # 사람 줄을 소리 없이 구운 통화는 사람 줄에 어절 시각이 처음부터 있다 — 나쵸 줄까지 정렬이 끝났는지 본다
        # (안 끝난 통화를 묶으면 나쵸 차례의 속말이 비어, 말은 하는데 글이 없는 통화가 된다)
        if not all("words" in s for s in segs if norm(clean(s["text"]))):
            print(f"{meta_path.stem}: 어절 시각 없음 — align_calls 먼저", flush=True)
            continue
        # 받아쓰기로 망친 줄(글을 빼먹거나 지어냄)이 하나라도 있으면 통째로 뺀다 — 끊긴 조각은 끊기 전 소리로 쟀다.
        # 「음」「응」 같은 세 글자 이하는 받아쓰기가 서로 헷갈려 보지 않는다
        # 진짜 박자 통화는 나쵸 쪽만 본다 — 사람 쪽은 한 번만 구워(render_timed TRIES) 0.8 넘게 망친 줄이 흔해
        # 사람 쪽까지 보면 143조각 중 23개만 남았다(나쵸 쪽만 보면 96개). 사람 쪽은 생각 패스가 받는 소리라 조금 어긋나도 덜 아프다
        real = meta_path.stem.endswith("-real")
        limit = a.max_cer_real if real else a.max_cer
        if any(mismatched(s["text"], s["asr"], limit) for s in segs
               if "asr" in s and len(norm(s["text"])) > 3 and not (real and s["spk"] != "nacho")):
            dropped += 1
            continue
        rng = random.Random(meta["id"] * 7 + len(meta["history"]))
        stereo, sr = sf.read(meta_path.with_suffix(".wav"), dtype="float32")
        stereo, segs, added = retime(stereo, sr, segs, rng, tuple(a.late))
        # 사람 줄을 안 구운 통화(render_call --mute-user)는 사람 채널이 통째로 침묵 — 잡음을 씌우지 않고 「글만」 통화로 적어 둔다
        mute = not stereo[:, 0].any()
        noise = Noise(table, rng, rng.random() < 0.5) if table and mute and rng.random() < a.noise_p else None
        user = phone(stereo[:, 0], sr, rng) if not mute and rng.random() < a.phone else stereo[:, 0]
        self_codes, user_codes = encode(codec, stereo[:, 1].copy(), sr), encode(codec, user, sr)
        T = min(self_codes.shape[1], user_codes.shape[1])
        if a.user_wav:
            u16 = soxr.resample(user[: T * codec.frame_length], sr, 16000)
            sf.write(Path(a.user_wav) / f"{meta_path.stem}.wav", u16, 16000, subtype="PCM_16")
        text, inject = nacho_events(tok, segs, fps)
        speaking = torch.zeros(T, dtype=torch.bool)
        for s in segs:
            if s["spk"] == "nacho":
                speaking[int(s["start"] * fps): int(s["end"] * fps) + 1] = True
        speaking = speaking[:T]
        weight = torch.where(speaking, SPEECH_W, SILENCE_W)
        for e in torch.nonzero(speaking[1:] != speaking[:-1]).flatten().tolist():
            weight[max(0, e - EDGE): e + EDGE + 1] = EDGE_W
        samples.append({"name": meta_path.stem, "self": self_codes[:, :T].short(), "user": user_codes[:, :T].short(),
                        "text_events": text, "inject_events": inject, "heard_events": heard_events(tok, segs, fps, noise=noise),
                        "heard_bad": heard_bad(segs, a.max_cer), "system": meta.get("system", ""), "mute": mute,
                        "weight": weight.half(), "seconds": float(T / fps),
                        "kind": "eval" if meta["id"] % 20 == 0 else "train"})
        print(f"{meta_path.stem}: {T}칸({T / fps:.0f}초) · 속말 {len(text)}덩이 {sum(len(i) for _, i in text)}토큰 · "
              f"결과 {len(inject)}덩이 · 나쵸 말 칸 {speaking.float().mean():.0%} · 늦춘 {added:.1f}초", flush=True)
    torch.save(samples, a.samples)
    hours = sum(s["seconds"] for s in samples) / 3600
    print(f"{len(samples)}통({hours:.1f}시간) → {a.samples} · 망친 줄로 뺀 통화 {dropped}", flush=True)


if __name__ == "__main__":
    main()
