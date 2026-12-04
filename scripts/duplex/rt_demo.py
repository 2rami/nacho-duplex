"""음성 시험지 — 통화 서버에 마이크 대신 붙어 물음 소리를 차례로 넣고, 나쵸가 대답을 마치면 다음 물음을 넣는다.

    python rt_demo.py "ws://127.0.0.1:8799/t/TOKEN/ws?gain=0&ear=rich&profile=owner" BANK [--rec OUT.wav] "물음" "물음>1.5>끼어들 말" …

BANK/물음.wav 가 사람 쪽 소리다(나쵸 목소리가 아닌 것으로 미리 뽑아 둔다). 글 통화 시험지(chat_sheet.py)와 달리 귀(받아쓰기)와
말 패스까지 실제 통화 길을 다 지난다. 한 통화 안에서 이어 묻는다 — 앞 대답이 뒤 물음의 맥락이 된다.
서버와 같은 기계에서 돌리면 망이 끼지 않아, 받은 소리의 도착 박자가 엔진만의 박자다 — 통화 페이지 재생기와 같은 규칙으로
바닥(소리가 끊긴 횟수)을 센다. 브라우저로 잰 바닥에는 망의 출렁임이 섞여 엔진 몫을 가를 수 없었다.
--rec 는 그 재생기가 틀었을 박자 그대로(늦게 시작한 만큼 늦게, 바닥난 자리는 끊겨서) 사람 쪽 소리와 섞어 적는다 — 서버가 남기는 녹음
(rt/live/*.wav)은 나쵸 소리를 보낸 칸 자리에 놓은 것이라 대답이 실제보다 이르게 들린다.
"""
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from websockets.sync.client import connect

RATE, BLOCK, OUT_RATE = 16000, 640, 24000
# rt_page.html 재생기와 같은 값
PRE_STEP, PRE_BACK, PRE_MAX = 0.15, 0.03, 0.8
# 할 말이 다 떨어졌다는 알림(idle) 뒤 다음 물음까지 둘 틈 · 대답이 없다고 볼 시간 · 도구 결과를 전하러 열기를 기다릴 시간 · 물음 하나의 한도
QUIET, GIVE_UP, AFTER_RESULT, LIMIT = 1.5, 8.0, 6.0, 30.0

url, bank, asks = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
rec = asks[1] if asks[:1] == ["--rec"] else ""
asks = asks[2:] if rec else asks
ws = connect(url, max_size=None, open_timeout=30)
events: list[tuple[float, str, str]] = []
sound: list[tuple[float, float]] = []
chunks: list[np.ndarray] = []
spoke: list[tuple[float, np.ndarray]] = []
sents: list[float] = []
line, at, t0, closing = np.zeros(0, np.float32), 0, 0.0, False
lock = threading.Lock()


def now() -> float:
    return round(time.time() - t0, 2)


def listen() -> None:
    try:
        for msg in ws:
            if isinstance(msg, str):
                e = json.loads(msg)
                events.append((now(), e.get("type", "?"), e.get("text", "")))
            else:
                sound.append((now(), len(msg) / 2 / OUT_RATE))
                chunks.append(np.frombuffer(msg, dtype="<i2").astype(np.float32) / 32768)
    except Exception as e:  # noqa: BLE001  (서버가 통화를 끊으면 여기로 온다)
        events.append((now(), "끊김", type(e).__name__))


def send() -> None:
    """마이크처럼 실시간 박자로 흘린다 — 대사가 없을 때는 침묵."""
    global at
    sent = 0
    while not closing:
        with lock:
            block = line[at: at + BLOCK]
            if at < len(line) <= at + BLOCK:
                events.append((now(), "보냄끝", ""))
            at += BLOCK
        block = np.concatenate((block, np.zeros(BLOCK - len(block), np.float32)))
        try:
            ws.send((np.clip(block, -1, 1) * 32767).astype("<i2").tobytes())
        except Exception:  # noqa: BLE001
            return
        sent += BLOCK
        time.sleep(max(0.0, t0 + sent / RATE - time.time()))


def play(text: str) -> None:
    """대사 하나를 지금부터 흘린다 — 하던 대사가 있으면 바꾼다."""
    global line, at
    x, sr = sf.read(bank / f"{text}.wav", dtype="float32")
    with lock:
        line, at = soxr.resample(x, sr, RATE), 0
    spoke.append((now(), line))


def ask(row: str) -> None:
    """물음 하나를 흘리고 나쵸가 대답을 마칠 때까지(도구를 불렀으면 결과를 전하는 말까지) 기다려 한 줄로 찍는다.
    「물음>1.5>끼어들 말」이면 대답 첫 소리 1.5초 뒤에 끼어들 말을 흘린다 — 멈추는 데 걸린 시간을 같이 찍는다."""
    text, _, rest = row.partition(">")
    wait, _, barge = rest.partition(">")
    first, cut_in = len(events), None
    play(text)
    while True:
        time.sleep(0.05)
        evs = events[first:]
        ends = [t for t, k, _ in evs if k == "보냄끝"]
        if not ends:
            continue
        sent = ends[0]
        began = next((t for t, _ in sound if t >= evs[0][0]), None)
        if barge and cut_in is None:
            if began is not None and now() >= began + float(wait):
                cut_in = now()
                play(barge)
            elif began is None and now() - sent > GIVE_UP:
                break
            continue
        if barge and len(ends) < 2:
            continue
        acts = [(t, k) for t, k, _ in evs if k in ("said", "ask", "result", "idle") and t >= (cut_in or 0)]
        pending = sum(k == "ask" for _, k in acts) > sum(k == "result" for _, k in acts)
        idle = now() - (acts[-1][0] if acts else ends[-1])
        if (not acts and idle > GIVE_UP) or (acts and acts[-1][1] == "idle" and not pending and idle > QUIET) \
                or (acts and acts[-1][1] == "result" and idle > AFTER_RESULT) or now() - ends[-1] > LIMIT:
            break
    sents.append(sent)
    heard = "".join(x for _, k, x in evs if k == "heard")
    lag = "대답 없음" if began is None else "말 도중에 엶" if began < sent else f"{began - sent:.2f}초 뒤({sent:.1f}→{began:.1f})"
    if cut_in is not None:
        stop = next((t for t, k, _ in evs if k == "cut" and t >= cut_in), None)
        lag += f" · {cut_in:.1f}초에 끼어듦 → " + ("안 멈춤" if stop is None else f"{stop - cut_in:.2f}초 만에 멈춤")
    show = {"said": "{}", "ask": "(도구: {})", "result": "(결과: {})", "cut": "(멈춤)"}
    print(f"▶ {row}\n   들음 「{heard.strip()}」 · {lag}\n   " + " ".join(show[k].format(x[:80]) for _, k, x in evs if k in show), flush=True)


def playback(base: float) -> tuple[list[float], list[float], list[float | None], list[float]]:
    """받은 소리의 도착 박자를 통화 페이지 재생기(처음 쌓는 양 base 초)에 넣었다면 —
    바닥난 때들 · 틀기 시작한 때들 · 소리 조각마다 틀린 때(끼어들기에 버려진 조각은 None) · 끼어들기에 끊긴 때들(모두 통화 초)."""
    marks = [(t, k, -1) for t, k, _ in events if k in ("end", "cut")] + [(t, "소리", i) for i, (t, _) in enumerate(sound)]
    pre, started, fin, end = base, False, False, 0.0
    held: list[int] = []
    dry, begun, cuts = [], [], []
    played: list[float | None] = [None] * len(sound)
    for t, kind, i in sorted(marks):
        if started and end <= t:
            if fin:
                pre = max(base, pre - PRE_BACK)
            else:
                dry.append(round(end, 1))
                pre = min(PRE_MAX, pre + PRE_STEP)
            started, fin = False, False
        if kind == "cut":
            held, started, fin = [], False, False
            cuts.append(t)
        elif kind == "end":
            fin = started or bool(held)
        elif started:
            played[i], end = end, end + sound[i][1]
        else:
            held.append(i)
        if not started and held and (sum(sound[h][1] for h in held) >= pre or fin):
            started, end = True, t
            begun.append(t)
            for h in held:
                played[h], end = end, end + sound[h][1]
            held = []
    return dry, begun, played, cuts


def record(path: str, base: float = 0.2) -> None:
    """재생기가 틀었을 박자대로 나쵸 소리를 놓고 사람 쪽 소리와 섞어 적는다."""
    _, begun, played, cuts = playback(base)
    n = int((now() + 1) * OUT_RATE)
    user, voice = np.zeros(n, np.float32), np.zeros(n, np.float32)
    for t, x in spoke:
        y, at = soxr.resample(x, RATE, OUT_RATE), int(t * OUT_RATE)
        user[at: at + len(y)] += y[: n - at]
    for start, x in zip(played, chunks):
        if start is not None:
            at = int(start * OUT_RATE)
            voice[at: at + len(x)] = x[: n - at]
    for c in cuts:
        # 끼어들기에 멈추면 재생기는 쌓인 소리를 버린다 — 다음에 틀기 시작할 때까지 조용하다
        voice[int(c * OUT_RATE): int(next((b for b in begun if b > c), now()) * OUT_RATE)] = 0
    sf.write(path, np.clip(0.6 * user + voice, -1, 1), OUT_RATE, subtype="PCM_16")


threading.Thread(target=listen, daemon=True).start()
while not any(k == "status" for _, k, _ in events):
    time.sleep(0.1)
print(events[-1][2], flush=True)
t0 = time.time()
events.clear()
threading.Thread(target=send, daemon=True).start()
time.sleep(1.0)
for text in asks:
    ask(text)
closing = True
print(f"받은 소리 {sum(d for _, d in sound):.1f}초. 처음 쌓는 양(?buf=)마다 — 말 끝에서 들리기까지(중앙·가장 늦은) · 바닥(망 없이)")
for base in (0.12, 0.2, 0.35):
    dry, begun, _, _ = playback(base)
    lags = sorted(min(b for b in begun if b >= s) - s for s in sents if any(b >= s for b in begun))
    heard = f"{lags[len(lags) // 2]:.2f}초 · {lags[-1]:.2f}초" if lags else "말 끝 뒤에 시작한 대답 없음"
    print(f"  {base:.2f}초: {heard} · 바닥 {len(dry)}번{' — ' + ' '.join(map(str, dry)) + '초' if dry else ''}", flush=True)
    if base == 0.2:
        # 바닥 앞 2.5초의 소리 조각이 언제(통화 초) 얼마나(초) 왔나 — 도착이 벌어진 자리가 엔진이 밀린 칸이다
        for d in dry:
            print(f"    {d}초 앞: " + " ".join(f"{t:.2f}+{n:.2f}" for t, n in sound if d - 2.5 <= t <= d + 0.3), flush=True)
if rec:
    record(rec)
ws.close()
