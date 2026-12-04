"""글 통화 시험지 — 떠 있는 글 통화 엔진들(duplex_rt.py --chat 폴더)에 같은 물음을 넣고 대답을 판마다 나란히 찍는다.

    python chat_sheet.py SHEET.txt private/chat/이름1 private/chat/이름2 …

SHEET 는 한 줄에 물음 하나. 물음마다 새 통화를 열어 「여보세요?」 한 번 뒤에 묻는다 — 앞 물음의 대답이 다음 물음에 섞이지 않게.
한 줄 안의 「 / 」는 같은 통화에서 이어 하는 말이다(「치과 몇 시였지? / 아니 그게 아니라, 회의가 몇 시냐고.」) — 마지막 말의 대답만 찍는다.
엔진이 다 말하고 「쉼」을 적어야 다음 말을 넣는다(말하는 중에 넣으면 끼어들기가 된다). 새 통화를 연 직후에도 「쉼」이 한 번 찍히니
그것까지 기다린 뒤에 말을 넣는다 — 안 기다리면 그 「쉼」을 인사의 대답이 끝난 것으로 잘못 본다.
"""
import json
import sys
import time
from pathlib import Path

SHOW = {"말": "{}", "부름": "(도구: {})", "result": "(결과: {})", "멈춤": "(멈춤)", "한도": "(통화 길이 한도)"}


def lines(root: Path) -> list[dict]:
    return [json.loads(x) for x in (root / "log.jsonl").read_text().splitlines()]


def act(roots: list[Path], do, wait: float = 120.0) -> dict[Path, str]:
    """엔진마다 do(root) 를 하고 모두 「쉼」을 적을 때까지 기다려, 그 사이 엔진이 한 일을 한 줄로 돌려준다."""
    start = {r: len(lines(r)) for r in roots}
    for r in roots:
        do(r)
    until = time.time() + wait
    while time.time() < until and not all(any(e["ev"] == "쉼" for e in lines(r)[start[r]:]) for r in roots):
        time.sleep(0.4)
    return {r: " ".join(SHOW[e["ev"]].format(e["text"][:70]) for e in lines(r)[start[r]:] if e["ev"] in SHOW) or "(대답 없음)" for r in roots}


def say(roots: list[Path], text: str) -> dict[Path, str]:
    return act(roots, lambda r: (r / f"say-{len(list(r.glob('say-*.txt'))):03d}.txt").write_text(text))


def main() -> None:
    roots = [Path(p) for p in sys.argv[2:]]
    for row in Path(sys.argv[1]).read_text().splitlines():
        if not row.strip():
            continue
        act(roots, lambda r: (r / "reset").write_text(""), wait=30.0)
        say(roots, "여보세요?")
        *before, last = [part.strip() for part in row.split(" / ")]
        for part in before:
            say(roots, part)
        print("▶", row, flush=True)
        for r, text in say(roots, last).items():
            print(f"[{r.name}] {text}", flush=True)


if __name__ == "__main__":
    main()
