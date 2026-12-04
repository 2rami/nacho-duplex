"""대본 하나를 두 채널 통화 소리로 굽는다(왼쪽 사람·오른쪽 나쵸). 전이중 학습 재료의 시험판.

    python render_call.py DIALOGUES.jsonl OUT_DIR --ids 22,19 [--history none|self|dialog] [--worker http://127.0.0.1:9301]

사람 목소리는 drama-3 바탕판이 참조 없이 뽑은 합성 목소리 하나를 그 통화 내내 참조로 쓴다(실존 인물을 흉내 내지 않는다).
나쵸 줄은 --history 로 맥락을 준다: none = 줄만, self = 나쵸 앞말, dialog = 사람이 방금 한 말(speaker:1) + 나쵸 앞말.
끼어들기·맞장구·생각 쉼·위험 끊기는 장면 종류(kind)에 따라 시간축에서 겹치거나 자른다.
어절 시각은 아직 음절 비례로 어림한다 — 학습용 속말 글 시각은 강제 정렬로 따로 단다.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
import re
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from textnorm import cer, mismatched, norm, squash  # noqa: E402

SR = 44_100
FRAME = 2048 / SR
BACKCHANNELS = ["응", "네", "아~", "음", "아 네네", "그쵸", "아 진짜요?", "헐", "오~"]
USER_REACTIONS_FALLBACK = ["응", "어", "음", "아~"]
# 사람 목소리 참조 — 2초짜리 「여보세요? 아 네, 잠깐만요.」였을 땐 긴 줄도 「여보세요.」에서 끊는 일이 잦았다(2026-11-24)
SEED_LINE = "여보세요? 아 네, 잠깐만요. 지금 밖이라 좀 시끄러운데, 말씀하셔도 괜찮아요."
MAX_PAUSE = 1.5
MAX_CER = 0.15
SHORT = 3  # 이 글자 수 이하(「음」「응」)는 받아쓰기가 못 미더워 오류율을 안 본다
TRIES = {"nacho": 3, "base": 3}  # 5번이던 사람 목소리는 자유 통화 짧은 줄에서 굽기를 두 배로 늘려 3번으로


@dataclass
class Seg:
    spk: str
    text: str
    start: float
    audio: np.ndarray
    kind: str
    cut: bool = False
    events: list = field(default_factory=list)
    whole: np.ndarray | None = None  # 끊기 전 소리 — 강제 정렬은 이걸로 하고 끊긴 시각 뒤 어절은 안 한 말로 친다

    @property
    def end(self) -> float:
        return self.start + len(self.audio) / SR


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    out = json.load(urllib.request.urlopen(req, timeout=600))
    if "error" in out:
        raise RuntimeError(out["error"])
    return out


def pcm(out: dict) -> np.ndarray:
    return np.frombuffer(base64.b64decode(out["wav"]), "<i2").astype(np.float32) / 32768


def trim(x: np.ndarray, thr: float = 0.01) -> np.ndarray:
    """앞뒤 무음을 걷는다 — 간격은 시간축에서 따로 준다."""
    v = np.flatnonzero(np.abs(x) > thr * max(1e-6, np.abs(x).max()))
    if not len(v):
        return x[:0]
    a, b = max(0, v[0] - int(0.03 * SR)), min(len(x), v[-1] + int(0.06 * SR))
    return x[a:b]


def longest_pause(x: np.ndarray) -> float:
    """말 사이 가장 긴 쉼(초) — 앞뒤 무음은 뺀다. 가장 큰 칸보다 30dB 작으면 쉼으로 친다."""
    hop = int(0.05 * SR)
    if len(x) < 2 * hop:
        return 0.0
    rms = np.sqrt(np.mean(x[: len(x) // hop * hop].reshape(-1, hop) ** 2, axis=1))
    loud = np.flatnonzero(rms > 0.03 * rms.max())
    return float(np.diff(loud).max() - 1) * 0.05 if len(loud) > 1 else 0.0


def word_end_time(text: str, audio: np.ndarray, n_words: int) -> float:
    """n_words 어절이 끝나는 시각(초) — 음절 수 비례 어림."""
    words = text.split()
    syl = [max(1, len(re.findall(r"[가-힣A-Za-z0-9]", w))) for w in words]
    return len(audio) / SR * sum(syl[:n_words]) / max(1, sum(syl))


def prefix_time(text: str, prefix: str, audio: np.ndarray) -> float:
    total = max(1, len(re.findall(r"[가-힣A-Za-z0-9]", text)))
    head = len(re.findall(r"[가-힣A-Za-z0-9]", prefix))
    return len(audio) / SR * head / total


def speakable(text: str) -> str:
    """앞머리 말줄임표는 drama-3 가 엉뚱한 말로 읽는다(「... 아 그리고」 → 「그런데 그날 아침에」) — 떼고 읽힌다."""
    return re.sub(r"^[\s.…·]+", "", text).strip()


def clauses(text: str) -> list[str]:
    """사람 줄을 문장·쉼표 마디로 나눠 따로 굽게 한다 — drama-3 base 목소리는 긴 줄을 첫 마디(「어,」「여보세요,」「…사람이야?」)에서
    끝내는 일이 잦아, 씨앗을 세 번 바꿔도 잘린 채 남은 줄 때문에 자유 통화 295개 중 86개를 버렸다
    (「음, 사실 어머니가 요즘 무릎이 …」 → 「응.」, 2026-12-01). 두 글자 이하 토막(「어,」「아 네,」)은 다음 마디에 붙인다 —
    한두 음절만 따로 구우면 그것도 엉뚱하게 읽는다. 붙일 때 쉼표는 뗀다 — 「음,」 뒤 쉼표에서 끝내는 게 잘림의 가장 흔한 꼴이었다."""
    out, carry = [], ""
    for piece in re.split(r"(?<=[.?!…~,])\s+", text.strip()):
        piece = carry + piece
        if len(squash(piece)) < 3:
            carry = piece.rstrip(",") + " "
            continue
        out.append(piece)
        carry = ""
    if carry:
        out[-1:] = [f"{out[-1]} {carry.strip()}"] if out else [carry.strip()]
    return out


def fade_cut(x: np.ndarray, at: float, fade: float = 0.08) -> np.ndarray:
    n = max(0, min(len(x), int(at * SR)))
    y = x[:n].copy()
    k = min(len(y), int(fade * SR))
    if k:
        y[-k:] *= np.linspace(1, 0, k, dtype=np.float32)
    return y


class Call:
    def __init__(self, args, rng: random.Random, call_id: int):
        self.a, self.rng = args, rng
        self.segs: list[Seg] = []
        self.t = 0.4
        self.nacho_hist: list[dict] = []
        self.last_user: dict | None = None
        self.seeds = random.Random(call_id * 31 + 1)
        self.retries = 0
        self.loose = False
        self.gen_s = 0.0
        # 참조가 무너지면 그 통화 사람 줄이 다 따라 무너지니 참조 줄도 검사를 거친다
        if not args.mute_user:
            seed = self.speak(f"{args.user_worker or args.worker}/gen", {"text": SEED_LINE, "voice": "base", "max_frames": 500})
            self.user_ref = {"text": SEED_LINE, "codes": seed["codes"]}

    def gap(self) -> float:
        if self.rng.random() < 0.1:
            return -self.rng.uniform(0.05, 0.2)
        return float(np.clip(self.rng.gauss(0.38, 0.15), 0.08, 0.9))

    def speak(self, url: str, body: dict) -> dict:
        """흠 있는 판은 씨앗을 바꿔 TRIES[목소리] 번까지 다시 굽고, 다 흠이 있으면 가장 덜한 판을 쓴다.
        drama-3 는 같은 줄도 씨앗에 따라 가끔 쉼에 갇히거나(6초 말이 12~18초), 일찍 끝내거나, 웅얼거림으로 늘인다(2026-11-24)."""
        best = None
        for _ in range(TRIES[body["voice"]]):
            out = post(url, {**body, "seed": self.seeds.randrange(1 << 30)})
            self.gen_s += out["gen_s"]
            flaw = self.flaw(body["text"], out, body["voice"])
            if flaw == 0:
                return out
            self.retries += 1
            if best is None or flaw < best[0]:
                best = (flaw, out)
        return best[1]

    def flaw(self, text: str, out: dict, voice: str = "") -> float:
        """0 이면 흠 없음 — 길이 한도로 끝남, MAX_PAUSE 넘는 쉼, 받아쓰기 오류율 MAX_CER 초과를 더한다.
        「못 알아들을 말」 장면(unclear)의 사람 줄은 일부러 뭉갠 글이라 받아쓰기와 맞을 수 없어 받아쓰기는 안 본다 —
        보면 줄마다 5번씩 다시 구워 자유 통화 굽기가 두 배로 느려졌다."""
        flaw = float(out["finish"] != "eos") + max(0.0, longest_pause(pcm(out)) - MAX_PAUSE)
        if self.a.asr and len(norm(text)) > SHORT and not (self.loose and voice == "base"):
            heard = post(f"{self.a.asr}/asr", {"wav": out["wav"], "sr": out["sr"]})["text"]
            flaw += cer(text, heard) if mismatched(text, heard, MAX_CER) else 0.0
        return flaw

    def user_say(self, text: str) -> tuple[np.ndarray, dict]:
        if self.a.mute_user:
            # 사람 줄은 소리 없이 길이만 잡는다 — 음절마다 0.15~0.2초, 문장·쉼표 사이 숨 0.25초
            syl = len(re.findall(r"[가-힣A-Za-z0-9]", text))
            seconds = max(0.3, syl * self.rng.uniform(0.15, 0.2) + 0.25 * (len(clauses(text)) - 1))
            self.last_user = None
            return np.zeros(int(seconds * SR), np.float32), {"text": text, "codes": None}
        outs = [self.speak(f"{self.a.user_worker or self.a.worker}/gen",
                           {"text": c, "voice": "base", "refs": [self.user_ref], "max_frames": 900}) for c in clauses(text)]
        parts = []
        for o in outs:
            if parts:
                parts.append(np.zeros(int(self.rng.uniform(0.1, 0.3) * SR), np.float32))
            parts.append(trim(pcm(o)))
        rec = {"text": text, "codes": [sum((o["codes"][q] for o in outs), []) for q in range(len(outs[0]["codes"]))]}
        self.last_user = rec
        return np.concatenate(parts), rec

    def nacho_say(self, text: str) -> tuple[np.ndarray, dict]:
        hist = []
        if self.a.history in ("self", "dialog"):
            hist += [{"text": f"<|speaker:0|> {h['text']}", "codes": h["codes"]} for h in self.nacho_hist[-1:]]
        if self.a.history == "dialog" and self.last_user and self.last_user["codes"]:
            hist.append({"text": f"<|speaker:1|> {self.last_user['text']}", "codes": self.last_user["codes"]})
        out = self.speak(f"{self.a.worker}/gen", {"text": text, "voice": "nacho", "history": hist, "max_frames": 900})
        rec = {"text": text, "codes": out["codes"]}
        self.nacho_hist.append(rec)
        return trim(pcm(out)), rec

    def add(self, spk: str, text: str, audio: np.ndarray, start: float, kind: str, **kw) -> Seg:
        s = Seg(spk, text, max(0.0, start), audio, kind, **kw)
        self.segs.append(s)
        return s

    def user_turn(self, text: str, kind: str) -> Seg:
        text = speakable(text)
        audio, _ = self.user_say(text)
        s = self.add("user", text, audio, self.t, kind)
        self.t = s.end
        return s

    def nacho_turn(self, text: str, kind: str) -> Seg:
        audio, _ = self.nacho_say(text)
        s = self.add("nacho", text, audio, self.t + self.gap(), kind)
        self.t = s.end
        return s

    def turn(self, tr: dict) -> None:
        k, u, a = tr["kind"], speakable(tr["user"]), tr.get("assistant") or ""
        self.loose = tr.get("scene") == "unclear"
        rng = self.rng
        if k == "barge_in" and squash(tr["barge"]) == squash(tr["user"]):
            # 대본 모델이 끼어드는 말을 앞 말 그대로 베낀 차례 — 끼어들기로 쓰면 같은 말을 두 번 하는 통화가 된다
            k = "question"
        if k == "pause" and tr.get("pause_after"):
            head = tr["pause_after"]
            self.user_turn(head, k)
            self.t += rng.uniform(1.0, 2.2)
            self.user_turn(tr["user"][len(head):].strip(), k)
            self.nacho_turn(a, k)
        elif k == "story":
            s = self.user_turn(u, k)
            if not a:
                # 이야기 중간 쉼 — 나쵸가 가끔 짧게 맞장구, 사람 말 끝에 살짝 겹치게
                if rng.random() < 0.6:
                    bc = rng.choice(BACKCHANNELS)
                    audio, _ = self.nacho_say(bc)
                    self.add("nacho", bc, audio, s.end - rng.uniform(0.0, 0.15), "backchannel")
                self.t = s.end + rng.uniform(0.5, 0.9)
            else:
                self.nacho_turn(a, k)
        elif k == "barge_in":
            self.user_turn(u, k)
            audio, _ = self.nacho_say(a)
            start = self.t + self.gap()
            t_b = word_end_time(a, audio, int(tr["barge_after_words"]))
            stop = t_b + rng.uniform(0.25, 0.5)  # 끼어든 말을 알아채고 멈추기까지
            n = self.add("nacho", a, fade_cut(audio, stop), start, k, cut=True, whole=audio)
            n.events.append({"barge_at": round(start + t_b, 3)})
            self.t = start + t_b
            self.user_turn(tr["barge"], "barge")
            self.nacho_turn(tr["barge_reply"], "barge_reply")
        elif k == "explain":
            self.user_turn(u, k)
            n = self.nacho_turn(a, k)
            for r in tr.get("user_reactions") or []:
                text = r.get("text") or rng.choice(USER_REACTIONS_FALLBACK)
                audio, _ = self.user_say(text)
                at = n.start + word_end_time(a, n.audio, int(r["after_words"])) + rng.uniform(0.05, 0.3)
                self.add("user", text, audio, at, "reaction")
        elif k == "delegate":
            self.user_turn(u, k)
            f = self.nacho_turn(tr["filler"], "filler")
            f.events.append({"ask": tr["ask"]})
            wait = rng.uniform(1.5, 4.0)
            if tr.get("wait_chat"):
                self.t += rng.uniform(0.6, 1.2)
                self.user_turn(tr["wait_chat"], "wait_chat")
                wait = max(0.3, wait - (self.t - f.end))
            self.t = max(self.t, f.end) + wait
            r = self.nacho_turn(a, "relay")
            r.events.append({"result": tr["result"], "result_at": round(r.start - 0.3, 3)})
        elif k == "hazard":
            audio, _ = self.user_say(u)
            s0 = self.t
            t_c = prefix_time(u, tr["cut_after"], audio)
            n_audio, _ = self.nacho_say(tr["interjection"])
            n_start = s0 + t_c + rng.uniform(0.1, 0.35)
            stop = n_start - s0 + rng.uniform(0.3, 0.6)  # 사람이 경고를 듣고 멈추기까지
            self.add("user", u, fade_cut(audio, stop), s0, k, cut=True, whole=audio)
            n = self.add("nacho", tr["interjection"], n_audio, n_start, "interjection")
            self.t = n.end
            self.nacho_turn(a, k)
        else:
            self.user_turn(u, k)
            if a:
                self.nacho_turn(a, k)

    def mix(self) -> np.ndarray:
        end = max(s.end for s in self.segs) + 0.6
        out = np.zeros((int(end * SR) + 1, 2), np.float32)
        for s in self.segs:
            ch = 0 if s.spk == "user" else 1
            i = int(s.start * SR)
            out[i: i + len(s.audio), ch] += s.audio
        return np.clip(out, -1, 1)


def silent_words(s: Seg) -> list[dict]:
    """소리 없이 길이만 잡은 사람 줄의 어절 시각 — 음절 수에 비례해 나눈다(정렬기는 소리가 있어야 한다)."""
    words = s.text.split()
    syl = np.cumsum([0] + [max(1, len(re.findall(r"[가-힣A-Za-z0-9]", w))) for w in words])
    whole = len(s.whole if s.whole is not None else s.audio) / SR
    at = [s.start + whole * n / syl[-1] for n in syl]
    return [{"w": w, "start": round(at[i], 3), "end": round(at[i + 1], 3), "spoken": bool(at[i + 1] <= s.end + 0.05)}
            for i, w in enumerate(words)]


def save(call: Call, out: Path, name: str, info: dict) -> None:
    """두 채널 소리·조각 flac 을 쓰고 json 은 마지막에 쓴다 — json 이 있으면 끝난 통화라 다시 돌릴 때 건너뛴다."""
    mix = call.mix()
    sf.write(out / f"{name}.wav", mix, SR)
    seg_dir = out / "segs" / name
    seg_dir.mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(call.segs):
        sf.write(seg_dir / f"{i:03d}.flac", s.whole if s.whole is not None else s.audio, SR)
    meta = {**info, "seconds": len(mix) / SR, "gen_s": round(call.gen_s, 1), "retries": call.retries,
            "segs": [{"spk": s.spk, "text": s.text, "kind": s.kind, "start": round(s.start, 3),
                      "end": round(s.end, 3), "cut": s.cut, "events": s.events,
                      **({"words": silent_words(s)} if call.a.mute_user and s.spk == "user" else {})} for s in call.segs]}
    (out / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"{name}: {meta['seconds']:.0f}초 소리, 생성 {meta['gen_s']}초, 조각 {len(call.segs)}, 다시 구운 줄 {call.retries}",
          flush=True)


def claim(out: Path, name: str) -> bool:
    """이 통화를 내가 굽겠다고 잡는다 — 두 굽기가 같은 통화를 같이 쓰면 소리는 이쪽, 시각(json)은 저쪽 것이 남는다.
    잡은 프로세스 번호를 적어 둬, 죽은 굽기가 잡아 둔 통화는 render_mps.sh 가 바퀴 첫머리에 푼다."""
    try:
        fd = os.open(out / ".claim" / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dialogues")
    p.add_argument("out")
    p.add_argument("--ids", default="")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--history", default="dialog", choices=["none", "self", "dialog"])
    p.add_argument("--worker", default="http://127.0.0.1:9301")
    p.add_argument("--user-worker", default="", help="사람 목소리(바탕판) 일꾼 — 비우면 --worker 가 맞바꿔 둘 다 낸다")
    p.add_argument("--asr", default="", help="받아쓰기 서버(asr_server.py) — 주면 줄마다 글과 맞는지 보고 다시 굽는다")
    p.add_argument("--claim", action="store_true",
                   help="대본 전부를 돌되 통화마다 먼저 잡고(claim) 굽는다 — 일꾼마다 붙인 굽기 여럿이 같은 대본을 나눠 굽게")
    p.add_argument("--mute-user", action="store_true",
                   help="사람 줄을 굽지 않고 그 길이의 침묵만 둔다(어절 시각은 음절 수로 나눔) — 실제 목소리 통화는 생각 패스에 사람 소리 대신 "
                        "침묵과 받아쓴 글을 넣으니(duplex_rt gain=0), 그 꼴로만 배울 통화는 사람 목소리가 필요 없다. 굽기가 절반으로 줄고 "
                        "사람 줄이 잘려 통화를 버리는 일도 없다")
    a = p.parse_args()
    rows = [json.loads(l) for l in open(a.dialogues)]
    want = {int(x) for x in a.ids.split(",") if x}
    rows = [r for r in rows if r["id"] in want] if want else rows if a.claim else rows[: a.n]
    if a.claim:
        # 굽기마다 다른 차례로 돌아 같은 통화를 잡으려 다투는 일을 줄인다
        random.Random(os.getpid()).shuffle(rows)
        (Path(a.out) / ".claim").mkdir(parents=True, exist_ok=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for d in rows:
        name = f"call{d['id']:04d}-{a.history}"
        if (out / f"{name}.json").exists() or (a.claim and not claim(out, name)):
            continue
        try:
            call = Call(a, random.Random(d["id"]), d["id"])
            for tr in d["turns"]:
                call.turn(tr)
            save(call, out, name, {"id": d["id"], "topic": d["topic"], "history": a.history, "system": d.get("system", "")})
        except Exception as e:  # noqa: BLE001 — 대본 하나의 이상한 칸이 몇 시간짜리 굽기를 멈추지 않게
            print(f"{name}: 건너뜀 {type(e).__name__}: {str(e)[:120]}", flush=True)
            # 못 구운 통화는 놓아 준다 — 다음 바퀴가 다시 굽게
            (out / ".claim" / name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
