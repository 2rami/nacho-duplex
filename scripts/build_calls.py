"""대본을 0.6초 틱으로 자른 통화로 만든다 — MicroTurn 데이터와 같은 꼴({heard, said, w, tag})에 맡기기를 더했다.

    python3 build_calls.py DIALOGUES.jsonl OUT_DIR [--heldout 0.1] [--seed 0]

사람 말은 어절마다 음절 수로 시각을 매기고, 끝난 뒤 받아쓰기 지연을 더해 그 틱의 「들린 조각」에 넣는다.
비서 글은 틱마다 세 어절씩 내보내고(소리보다 앞서 간다), 소리는 따로 시각을 매겨 사람이 언제 다시 말할지·끼어들지에만 쓴다.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path

TICK = 0.6
LISTEN, NOVOICE, ASK, RESULT = "<listen>", "<no voice>", "<ask>", "<result>"
WORDS_PER_TICK = 3
TTS_LAT = 0.35

W = {"listen_speech": 0.3, "speak": 2.0, "listen_idle": 0.2, "listen_done": 1.5, "listen_pause": 2.0,
     "listen_last": 0.5, "continuer": 1.5, "start": 6.0, "keep_talking": 2.0, "barge_listen": 1.0,
     "ask": 6.0, "wait": 1.5, "relay": 6.0}

CONT_OWNER = ["네.", "네네.", "음.", "아 네.", "아하.", "그렇군요."]
CONT_CALLER = ["네.", "네네.", "예.", "아 네."]


def syllables(w: str) -> float:
    return max(1.0, len(re.findall(r"[가-힣]", w)) + 1.5 * len(re.findall(r"\d", w)) + 0.4 * len(re.findall(r"[A-Za-z]", w)))


class Call:
    def __init__(self, rng: random.Random, caller: bool):
        self.rng = rng
        self.caller = caller
        self.heard: dict[int, list[str]] = {}
        self.said: dict[int, str] = {}
        self.tag: dict[int, str] = {}
        self.pause_ticks: set[int] = set()
        self.done_ticks: set[int] = set()
        self.t = rng.uniform(0.6, 3.0)  # 사람이 다음에 말을 꺼낼 수 있는 가장 이른 시각
        self.audio_end = 0.0
        self.last_tick = 0

    # ---- 사람 쪽 -------------------------------------------------------------
    def user_say(self, text: str, t0: float, stop_at: float | None = None) -> tuple[float, int]:
        """text 를 t0 부터 말한다. stop_at 이 있으면 그 시각 이후에 시작하는 어절은 말하지 않는다. (끝 시각, 마지막으로 들린 틱)"""
        rate = self.rng.uniform(5.0, 7.5)
        t = t0
        last = -1
        for w in text.split():
            if stop_at is not None and t > stop_at:
                break
            t += syllables(w) / rate
            emit = t + self.rng.uniform(0.15, 0.45)
            shown = self.asr(w)
            if shown:
                k = int(emit / TICK)
                self.heard.setdefault(k, []).append(shown)
                if last >= 0:
                    self.pause_ticks.update(range(last + 1, k))  # 한 사람 말 도중 받아쓰기가 빈 틱 — 끼어들면 안 된다
                last = max(last, k)
            if w.endswith(("...", "…")):
                t += self.rng.uniform(0.6, 1.2)
            elif w.endswith((".", "?", "!")):
                t += self.rng.uniform(0.25, 0.6)
            elif w.endswith(","):
                t += self.rng.uniform(0.1, 0.3)
        self.last_tick = max(self.last_tick, last)
        return t, last

    def asr(self, w: str) -> str:
        w = w.replace("…", "...").rstrip(".") if w.endswith("...") else w
        if re.fullmatch(r"[음어그]+[.,]*", w) and self.rng.random() < 0.3:
            return ""
        if w.endswith(",") and self.rng.random() < 0.6:
            w = w[:-1]
        elif w.endswith(".") and self.rng.random() < 0.3:
            w = w[:-1]
        return w

    # ---- 비서 쪽 -------------------------------------------------------------
    def speak(self, text: str, k0: int, first_tag: str = "start", cut_tick: int | None = None) -> tuple[int, list[float], float]:
        """k0 틱부터 세 어절씩 글을 낸다. cut_tick 부터는 내지 않는다. (글이 끝난 틱, 어절별 소리 끝 시각, 소리 끝)"""
        words = text.split()
        k = k0
        for i in range(0, len(words), WORDS_PER_TICK):
            if cut_tick is not None and k >= cut_tick:
                break
            while k in self.said:  # 이미 정해진 틱(맡기기 등)은 건너뛴다
                k += 1
            self.said[k] = " ".join(words[i:i + WORDS_PER_TICK])
            self.tag[k] = first_tag if i == 0 else "speak"
            k += 1
        rate = self.rng.uniform(5.5, 7.0)
        a = max(k0 * TICK + TICK + TTS_LAT, self.audio_end)
        ends = []
        for w in words:
            a += syllables(w) / rate + (0.3 if w.endswith((".", "?", "!")) else 0.0)
            ends.append(a)
        self.audio_end = ends[-1] if ends else self.audio_end
        self.last_tick = max(self.last_tick, k)
        return k, ends, self.audio_end

    def mark_done(self, k_text_end: int, audio_end: float) -> None:
        # 막 끝낸 직후만 무겁게 — 소리가 길게 남아도 그 뒤 빈 틱은 평범한 쉼으로 둔다
        for k in range(k_text_end, min(int((audio_end + 1.2) / TICK) + 1, k_text_end + 6)):
            self.done_ticks.add(k)

    def next_start(self, lo: float = 0.4, hi: float = 1.5) -> float:
        return max(self.t, self.audio_end) + self.rng.uniform(lo, hi)

    # ---- 장면 --------------------------------------------------------------
    def continuers(self, text: str, t0: float, rate_hint: float = 6.2) -> None:
        """이야기 도중 절이 끊기는 자리에 맞장구를 넣는다(사람 말 위에 얹힌다)."""
        t = t0
        last_k = -10
        words = text.split()
        for i, w in enumerate(words[:-2]):
            t += syllables(w) / rate_hint
            if w.endswith((",", ".", "?")) and self.rng.random() < 0.3:
                k = int((t + 0.45) / TICK) + 1
                if k - last_k >= 4 and k not in self.said:
                    self.said[k] = self.rng.choice(CONT_CALLER if self.caller else CONT_OWNER)
                    self.tag[k] = "continuer"
                    last_k = k

    def answer_after(self, last_heard: int, text: str, first_tag: str = "start") -> None:
        k0 = last_heard + 1
        k_end, _, a_end = self.speak(text, k0, first_tag)
        self.mark_done(k_end, a_end)

    def turn(self, tr: dict, nxt: dict | None) -> None:
        kind, user, asst = tr["kind"], tr["user"], tr.get("assistant", "")
        t0 = self.next_start()
        if kind == "pause":
            head = tr["pause_after"]
            tail = user[len(head):].strip()
            t_end, last = self.user_say(head, t0)
            self.tag[last] = "listen_last"
            gap = self.rng.uniform(1.5, 3.0)
            for k in range(last + 1, int((t_end + gap) / TICK) + 1):
                self.pause_ticks.add(k)
            t_end, last = self.user_say(tail, t_end + gap)
            self.t = t_end
            self.answer_after(last, asst)
        elif kind == "story":
            self.continuers(user, t0)
            t_end, last = self.user_say(user, t0)
            self.t = t_end
            if asst:
                self.answer_after(last, asst)
            else:
                self.tag[last] = "listen_last"
                for k in range(last + 1, int((t_end + 1.4) / TICK) + 1):
                    self.pause_ticks.add(k)
                self.t = t_end + self.rng.uniform(0.3, 0.9)
                self.audio_end = min(self.audio_end, self.t)
        elif kind == "hazard":
            cut = tr["cut_after"]
            t_cut, last = self.user_say(cut, t0)
            k0 = last + 1
            inter_audio = k0 * TICK + TICK + TTS_LAT
            rest = user[len(cut):].strip()
            if rest:
                t_end, _ = self.user_say(rest, t_cut, stop_at=inter_audio + self.rng.uniform(0.0, 0.5))
            else:
                t_end = t_cut
            self.t = t_end
            k_end, _, a_end = self.speak(tr["interjection"] + " " + asst, k0)
            self.mark_done(k_end, a_end)
        elif kind == "barge_in":
            t_end, last = self.user_say(user, t0)
            self.t = t_end
            k0 = last + 1
            _, ends, _ = self.speak(asst, k0)  # 일단 다 내보낸 꼴로 소리 시각을 잰다
            n = min(tr["barge_after_words"], len(ends)) - 1
            tb = ends[max(n, 0)] + self.rng.uniform(-0.2, 0.3)
            for k in [k for k in self.said if k >= k0 and self.tag.get(k) in ("start", "speak")]:
                del self.said[k], self.tag[k]
            t_b_end, last_b = self.user_say(tr["barge"], tb)
            first_b = min(k for k, ws in self.heard.items() if k >= int(tb / TICK) and ws)
            self.audio_end = tb + 0.2  # 끼어들면 소리는 끊긴다
            self.speak(asst, k0, cut_tick=first_b)
            for k in range(first_b, first_b + 2):
                if k not in self.said:
                    self.said[k] = LISTEN
                    self.tag[k] = "barge_listen"
            self.audio_end = tb + 0.2
            self.t = t_b_end
            self.answer_after(last_b, tr["barge_reply"])
        elif kind == "explain":
            t_end, last = self.user_say(user, t0)
            self.t = t_end
            k0 = last + 1
            k_end, ends, a_end = self.speak(asst, k0)
            for r in tr.get("user_reactions", []):
                i = min(r["after_words"], len(ends)) - 1
                tr0 = ends[i] + self.rng.uniform(0.0, 0.4)
                _, kr = self.user_say(r["text"], tr0)
                if kr < k_end and self.tag.get(kr) == "speak":
                    self.tag[kr] = "keep_talking"
            self.mark_done(k_end, a_end)
        elif kind == "delegate":
            t_end, last = self.user_say(user, t0)
            self.t = t_end
            k0 = last + 1
            k_f, _, a_f = self.speak(tr["filler"], k0)
            k_ask = k_f
            self.said[k_ask] = f"{ASK} {tr['ask']}"
            self.tag[k_ask] = "ask"
            k_r = k_ask + max(2, math.ceil(self.rng.uniform(1.5, 6.0) / TICK))
            wait = tr.get("wait_chat", "").strip()
            if wait and self.rng.random() < 0.7:
                tw = a_f + self.rng.uniform(0.3, 0.8)
                tw_end, kw = self.user_say(wait, tw)
                k_r = max(k_r, kw + 2)
                self.t = tw_end
            for k in range(k_ask + 1, k_r):
                if k not in self.said:
                    self.said[k] = LISTEN
                    self.tag[k] = "wait"
            self.heard.setdefault(k_r, []).insert(0, f"{RESULT} {tr['result']}")
            k_end, _, a_end = self.speak(asst, k_r, first_tag="relay")
            self.mark_done(k_end, a_end)
        else:  # question, statement
            t_end, last = self.user_say(user, t0)
            self.t = t_end
            self.answer_after(last, asst)

    def finish(self) -> list[dict]:
        end = max([self.last_tick, int(self.audio_end / TICK) + 3, *self.said, *self.heard]) + self.rng.randint(2, 6)
        out = []
        for k in range(end + 1):
            heard = " ".join(self.heard.get(k, [])) or NOVOICE
            if k in self.said:
                said, tag = self.said[k], self.tag[k]
            elif heard != NOVOICE:
                said, tag = LISTEN, self.tag.get(k, "listen_speech")
            elif k in self.pause_ticks:
                said, tag = LISTEN, "listen_pause"
            elif k in self.done_ticks:
                said, tag = LISTEN, "listen_done"
            else:
                said, tag = LISTEN, "listen_idle"
            if said == LISTEN and tag in ("start", "speak", "relay", "ask", "keep_talking", "continuer"):
                tag = "listen_speech"
            out.append({"heard": heard, "said": said, "w": W[tag], "tag": tag})
        return out


STR_FIELDS = ("user", "assistant", "pause_after", "cut_after", "interjection", "barge", "barge_reply", "filler", "ask",
              "result", "wait_chat")


def usable(tr: dict) -> bool:
    if any(f in tr and tr[f] is not None and not isinstance(tr[f], str) for f in STR_FIELDS):
        return False
    return all(isinstance(r, dict) and isinstance(r.get("text"), str) for r in tr.get("user_reactions") or [])


def build(dlgs: list[dict], rng: random.Random, split: str) -> dict:
    caller = "전화" in dlgs[0].get("topic", "") and len(dlgs) == 1
    c = Call(rng, caller)
    for j, d in enumerate(dlgs):
        if j:
            c.t = max(c.t, c.audio_end) + rng.uniform(2.0, 8.0)
        turns = [tr for tr in d["turns"] if usable(tr)]
        for i, tr in enumerate(turns):
            c.turn(tr, turns[i + 1] if i + 1 < len(turns) else None)
    return {"split": split, "dialogues": [d["id"] for d in dlgs], "ticks": c.finish()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dialogues")
    p.add_argument("out")
    p.add_argument("--heldout", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeat", type=int, default=2, help="학습 대본을 시각만 바꿔 몇 번 쓸지")
    a = p.parse_args()
    rng = random.Random(a.seed)
    dlgs = [json.loads(l) for l in open(a.dialogues)]
    rng.shuffle(dlgs)
    n_h = max(1, int(len(dlgs) * a.heldout))
    held, train = dlgs[:n_h], dlgs[n_h:]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    caller = lambda d: "전화" in d.get("topic", "")
    calls = []
    for rep in range(a.repeat):
        pool = train[:]
        rng.shuffle(pool)
        while pool:
            d = pool.pop()
            group = [d]
            if not caller(d) and pool and not caller(pool[-1]) and rng.random() < 0.5:
                group.append(pool.pop())
            calls.append(build(group, rng, "train"))
    with (out / "calls_train.jsonl").open("w") as f:
        for c in calls:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with (out / "calls_heldout.jsonl").open("w") as f:
        for d in held:
            f.write(json.dumps(build([d], rng, "eval"), ensure_ascii=False) + "\n")
    tags: dict[str, int] = {}
    n = 0
    for c in calls:
        for t in c["ticks"]:
            tags[t["tag"]] = tags.get(t["tag"], 0) + 1
            n += 1
    print(f"train calls {len(calls)} ticks {n} ({n * TICK / 3600:.1f} h) heldout {len(held)}")
    for k, v in sorted(tags.items(), key=lambda x: -x[1]):
        print(f"  {k:14s} {v:7d} {100 * v / n:5.1f}%")


if __name__ == "__main__":
    main()
