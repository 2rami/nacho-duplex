"""받아쓰기 검사용 글 맞추기 — 대본은 「삼백 킬로와트시」, 받아쓰기는 「300킬로와트시」처럼 숫자를 다르게 적어
멀쩡한 줄이 오류율 0.15 를 넘어 통화째 버려졌다(2026-11-24). 아라비아 숫자를 한자어 읽기로 바꾼 뒤 견준다.
고유어 읽기(「다섯 분」↔「5분」)는 여전히 다르게 나오지만 드물다.
"""
import re
import unicodedata

TAG = re.compile(r"\[[^\]]*\]|<\|[^|>]*\|>")
DIGITS = "영일이삼사오육칠팔구"
SMALL = ["", "십", "백", "천"]
BIG = ["", "만", "억", "조"]


def sino(n: int) -> str:
    if n == 0:
        return "영"
    out, group = "", 0
    while n:
        n, chunk = divmod(n, 10000)
        part = ""
        for i, d in enumerate(map(int, reversed(str(chunk)))):
            if d:
                part = ("" if d == 1 and i else DIGITS[d]) + SMALL[i] + part
        if part:
            out = ("" if part == "일" and group == 1 else part) + BIG[group] + out
        group += 1
    return out


def spell_numbers(s: str) -> str:
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    # 전화번호는 한 자리씩 읽는다 — 대본은 「공일공 이삼사오 육칠팔구」, 받아쓰기는 「01023456789」「010-2345-6789」로 적어
    # 번호를 되짚는 비서 대본(용건 받기 706차례)의 멀쩡한 줄이 오류율 0.5 를 넘겨 줄마다 세 번씩 다시 구웠다.
    # 0 으로 시작하거나 일곱 자리 넘는 숫자열을 그렇게 본다
    s = re.sub(r"(?<![\d.])(?:\d[\d-]{5,}\d|0\d+)", lambda m: "".join("공일이삼사오육칠팔구"[int(c)] for c in m[0] if c.isdigit()), s)
    s = re.sub(r"(\d+)\.(\d+)", lambda m: sino(int(m[1])) + "점" + "".join(DIGITS[int(c)] for c in m[2]), s)
    return re.sub(r"\d+", lambda m: sino(int(m[0])), s)


def clean(text: str) -> str:
    """소리로 읽히지 않는 꼬리표([laugh]·<|…|>)를 걷은 글 — 정렬기에 넣는 글이자, 정렬 조각을 원문에 되맞출 때의 원문."""
    return re.sub(r"\s+", " ", TAG.sub(" ", text)).strip()


def squash(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text)


def norm(s: str) -> str:
    # 받아쓰기는 「나쵸」를 「나초」「나 초」로 적는다 — 「나쵸야, 들려?」 같은 짧은 줄이 이것 하나로 0.2 가 돼,
    # 굽기에서는 매번 다시 구웠고 묶기에서는 자유 통화 295개 중 41개를 통째로 버렸다(duplex-28). 띄어 적기도 해 공백을 걷은 뒤 맞춘다
    s = spell_numbers(unicodedata.normalize("NFKC", TAG.sub("", s)))
    return squash(s).lower().replace("나초", "나쵸")


def cer(ref: str, hyp: str) -> float:
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i, a in enumerate(r, 1):
        p, d[0] = d[0], i
        for j, b in enumerate(h, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a != b))
    return d[len(h)] / max(len(r), 1)


def mismatched(text: str, heard: str, limit: float) -> bool:
    """받아쓰기가 글과 어긋났나 — 짧은 줄은 한 글자만 틀려도 limit 을 넘어 한 글자까지는 봐준다.
    굽기(render_call)만 봐주고 묶기(build_duplex)는 안 봐줘, 굽기가 통과시킨 줄(「음, 순서부터?」 → 「순서부터.」) 때문에 통화를 통째로 버렸다."""
    return cer(text, heard) > max(limit, 1.01 / max(1, len(norm(text))))
