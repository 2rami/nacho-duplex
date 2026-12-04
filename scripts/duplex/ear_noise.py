"""흘림 귀가 실제로 틀리는 꼴을 학습 글에 섞는다 — 전이중은 귀가 준 글을 고칠 수 없으니(뒤에 덧붙이기만 된다) 틀린 글을 견뎌야 한다.

    python ear_noise.py PAIRS.jsonl TABLE.json      # 표 만들기

PAIRS 는 같은 소리에 대한 (정답 글 ref, 흘림 귀가 들은 글 hyp, 조각 pieces[text,start,end,join]) 줄들(받아쓰기 쪽에서 뽑는다).
표에는 문장이 아니라 집계만 담는다:
  words  어절 → {흘림이 들은 꼴: 횟수}("" 는 그대로 들은 횟수) — 세 번 넘게 나온 어절만
  syl    음절 → {들은 음절: 횟수} — 길이가 같은 어절끼리 바뀐 자리에서 센다(처음 보는 어절에 쓴다)
  cut    어절 음절 수 → {조각 길이들 "1+2": 횟수} — 조각 모드가 어절을 어떻게 쪼개 보내나
  punct  정답에 문장부호가 있을 때 귀도 붙인 비율
Noise(table, rng).word(어절) → 조각들 — build_duplex 가 사람 말 글을 넣을 때 쓴다(사람 줄을 소리 없이 구운 통화만: 조각 = 어절이라 칸이 그대로다).
"""
import difflib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

PUNCT = ".?!,…~"
# 자료에 없는 이름은 쌍에 안 나온다 — 통화에서 본 것을 손으로 둔다(「나쵸야」→「낮춰야」「맞춰」, 「나쵸」→「나초」「낮초」「나출」)
NAMES = {"나쵸": ["낮춰", "나초", "맞춰", "낮초", "나출", "나쵸"]}


def bare(word: str) -> str:
    return word.strip(PUNCT + " ")


def build(pairs: Path) -> dict:
    words: dict[str, Counter] = defaultdict(Counter)
    syl: dict[str, Counter] = defaultdict(Counter)
    cut: dict[int, Counter] = defaultdict(Counter)
    kept = had = 0
    for line in pairs.open():
        d = json.loads(line)
        ref, hyp = d["ref"].split(), d["hyp"].split()
        if not hyp:
            continue
        if ref and ref[-1][-1:] in ".?!":
            had += 1
            kept += d["hyp"].strip()[-1:] in ".?!"
        r, h = [bare(w) for w in ref], [bare(w) for w in hyp]
        for op, i0, i1, j0, j1 in difflib.SequenceMatcher(a=r, b=h, autojunk=False).get_opcodes():
            if op == "equal":
                for w in r[i0:i1]:
                    words[w][""] += 1
            elif op == "replace" and i1 - i0 == j1 - j0:
                for w, v in zip(r[i0:i1], h[j0:j1]):
                    if w and v:
                        words[w][v] += 1
                        if len(w) == len(v):
                            for a, b in zip(w, v):
                                syl[a][b] += 1
        # 조각이 어절을 어떻게 가르나 — join 이 아닌 조각이 새 어절을 연다
        group: list[int] = []
        for p in d["pieces"] + [{"join": False, "text": ""}]:
            if not p["join"] and group:
                cut[sum(group)]["+".join(map(str, group))] += 1
                group = []
            n = len(bare(p["text"]))
            if n:
                group.append(n)
    for w in list(words):
        if sum(words[w].values()) < 3 or len(words[w]) < 2:
            del words[w]
    return {"words": {w: dict(c) for w, c in words.items()}, "syl": {s: dict(c) for s, c in syl.items() if sum(c.values()) >= 5},
            "cut": {str(n): dict(c.most_common(12)) for n, c in cut.items() if n <= 8}, "punct": round(kept / max(1, had), 3)}


class Noise:
    def __init__(self, table: dict, rng: random.Random, pieces: bool):
        self.t, self.rng, self.pieces = table, rng, pieces
        # 처음 보는 어절의 음절을 바꿀 확률 — 아는 어절들이 틀리게 들린 몫에 맞춘다
        seen = [(sum(c.values()), sum(v for k, v in c.items() if k)) for c in table["words"].values()]
        self.rate = sum(b for _, b in seen) / max(1, sum(a for a, _ in seen))

    def pick(self, options: dict[str, int]) -> str:
        return self.rng.choices(list(options), weights=list(options.values()))[0]

    def word(self, word: str) -> list[str]:
        """어절 하나 → 귀가 보낼 조각들(첫 조각 앞의 공백은 부른 쪽이 붙인다). 문장부호는 귀가 붙이는 비율만큼만 남긴다."""
        core = bare(word)
        tail = word[len(word.rstrip(PUNCT)):] if self.rng.random() < self.t["punct"] else ""
        if not core:
            return [word]
        name = next((n for n in NAMES if core.startswith(n)), None)
        if name:
            core = self.rng.choice(NAMES[name]) + core[len(name):]
        elif core in self.t["words"]:
            core = self.pick(self.t["words"][core]) or core
        elif self.rng.random() < self.rate:
            i = self.rng.randrange(len(core))
            if core[i] in self.t["syl"]:
                core = core[:i] + self.pick(self.t["syl"][core[i]]) + core[i + 1:]
        cuts = self.t["cut"].get(str(len(core)))
        if not (self.pieces and cuts):
            return [core + tail]
        out, i = [], 0
        for n in map(int, self.pick(cuts).split("+")):
            out.append(core[i: i + n])
            i += n
        out[-1] += tail
        return out


if __name__ == "__main__":
    table = build(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(table, ensure_ascii=False))
    noise = Noise(table, random.Random(0), True)
    print(f"어절 {len(table['words'])} · 음절 {len(table['syl'])} · 틀리게 들린 몫 {noise.rate:.3f} · 문장부호 남는 비율 {table['punct']}", flush=True)
    for text in ("나쵸야, 내 말 들려?", "오늘 회의가 세 개나 있어서 너무 피곤해.", "근데 너 누구야? 사람이야?", "네, 그럼 메모 좀 남겨 주세요."):
        print(" ", text, "→", " ".join("·".join(noise.word(w)) for w in text.split()))
