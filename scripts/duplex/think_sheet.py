"""Qwen 생각 쪽(train_think.py 의 판)을 글 통화로 시험한다 — 틱이 흐르는 줄에 사람 말을 어절마다 흘려 넣고, 언제 차례를 잡아
무슨 말을 하는지 본다. 엔진에 넣기 전에 「말 도중에 끼어드나」「말이 끝나면 얼마 만에 여나」「도구·기억이 남았나」를 가른다.

    FISH_SPEECH=…/fish-speech python think_sheet.py RUN_DIR [--step 500] [--new-tools]

사람 말의 박자는 어절마다 글자 수에 비례한 칸으로 흉내 낸다 — 어절이 온 칸에는 틱이 없고, 어절이 길어 비는 칸에만 틱이 들어간다.
나쵸가 말하는 동안에도 틱은 흐른다 — 그동안 또 열려 하면 엔진처럼 막는다. --new-tools 는 학습에 없던 도구(끊기·번호 누르기)를
설명만 얹어 준다: LoRA 가 Qwen 의 원래 도구 능력을 깎지 않았는지 본다.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_ticks import TICK  # noqa: E402
from qwen_prompt import CALLS  # noqa: E402
from qwen_think import EXTRA, Line, load  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("run")
p.add_argument("--step", type=int, default=0, help="중간 판(step-N) — 0 이면 끝 판, -1 이면 LoRA 없이(학습 전 Qwen 이 틱 줄에서 어떤지)")
p.add_argument("--new-tools", action="store_true")
p.add_argument("--only", default="", help="이 이름의 통화만(qwen_prompt.CALLS 의 열쇠)")
p.add_argument("--tags", action="store_true", help="연기 지시를 쓰라는 줄을 시스템 글에 얹는다")
p.add_argument("--fast", action="store_true", help="FP8 로 줄인 본체로(엔진이 쓰는 꼴) — 줄여도 같은 대답을 하는지 본다")
p.add_argument("--open", type=float, default=0.5, help="닫는 표시 확률이 이보다 크면 차례를 잡는다")
a = p.parse_args()
SEC = TICK * 2048 / 44100
PROFILE = """full-duplex phone call. speaker 0 is 나쵸, the assistant.
역할: 김지호 님 대신 전화를 받고 거는 AI 비서. 사람인 척하지 않고, 모르는 것은 지어내지 않는다.
지금 통화: 주인 본인과 통화
주인 호칭: 지호님
미리 아는 것:
- 오늘 오후 다섯 시에 회사 오층 회의실에서 주간 회의
- 내일 오후 두 시에 강남역 근처 치과 예약이 있음
도구: 검색, 메모"""


def answer(call: str) -> str:
    """도구 결과는 정해 둔 글이다(바깥을 안 부른다)"""
    if "memo" in call:
        return "저장됨"
    if "hang_up" in call:
        return "끊음"
    if "press_keys" in call:
        return "눌렀음"
    if "schedule" in call:
        return "달력이 연결되어 있지 않아 일정을 볼 수 없음"
    if "모레" in call:
        return "부산광역시 모레 비, 최저 6도 최고 11도, 비 올 확률 80퍼센트"
    if "부산" in call:
        return "부산광역시 내일 맑음, 최저 8도 최고 15도, 비 올 확률 0퍼센트"
    return "서울특별시 오늘 비, 최저 3도 최고 10도, 비 올 확률 100퍼센트, 지금 8도" if "날씨" in call or "서울" in call else "확인하지 못함"


line = Line(load(Path(a.run), a.step, a.fast))


def write() -> str:
    """차례를 잡고 대답을 쓴다 — 닫는 표시가 나올 때까지"""
    line.open()
    out = []
    for _ in range(200):
        nxt = line.next()
        if nxt == line.end:
            break
        out.append(nxt)
    line.feed(line.back())
    return line.tok.decode(out, skip_special_tokens=False).strip()


def ticks(n: int, quiet: bool = False) -> int:
    """틱 n 개를 흘린다. quiet 가 아니면 열려 하는 첫 틱에서 멈추고 몇 번째였는지 돌려준다(안 열면 -1)"""
    for k in range(n):
        line.feed([line.tick_id])
        if not quiet and line.p_end() > a.open:
            return k
    return -1


for title, asks in CALLS.items():
    if a.only and title != a.only:
        continue
    print(f"--- {title}", flush=True)
    line.start(PROFILE, EXTRA if a.new_tools else None, a.tags)
    ticks(3, quiet=True)
    for ask in asks:
        words, early = ask.split(), ""
        for i, word in enumerate(words):
            line.put(" " + word)
            if i < len(words) - 1:
                if line.p_end() > a.open:
                    early = f" · 「{word}」 뒤 말 도중에 열려 함({line.p_end():.2f})"
                ticks(max(0, round(len(word) * 0.09 / SEC) - 1), quiet=True)
        opened = 0 if line.p_end() > a.open else 1 + ticks(16)
        print(f"  사람: {ask}{early}", flush=True)
        if opened == 0 and line.p_end() <= a.open:
            print("  나쵸: (3초 동안 안 엶)", flush=True)
            continue
        for _ in range(3):
            said = write()
            print(f"  나쵸(말 끝 {opened * SEC:.2f}초 뒤): {' '.join(said.split())}", flush=True)
            called = re.search(r"<tool_call>(.*?)(</tool_call>|$)", said, flags=re.S)
            # 말하는 동안에도 틱은 흐른다 — 한 글자 0.07초로 어림
            ticks(2 + round(len(re.sub(r"<tool_call>.*", "", said, flags=re.S)) * 0.07 / SEC), quiet=True)
            if not called:
                break
            result = answer(called.group(1))
            print(f"  결과: {result}", flush=True)
            line.feed(line.result(result))
            opened = 1 + ticks(16)
            if opened == 0:
                print("  나쵸: (결과를 받고 3초 동안 안 엶)", flush=True)
                break
print("SHEET-DONE", flush=True)
