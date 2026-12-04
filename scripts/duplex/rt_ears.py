"""실시간 전이중의 귀 — 사람 소리(16kHz)를 흘려 넣으면 굳은 글 조각을 (말 첫 어절인가, 앞 글에 그대로 이어 붙일 조각)으로 내준다.
조각은 어절 사이 띄어쓰기를 앞에 달고 온다(말 첫 어절과 갈린 어절의 뒷조각은 안 단다). 무게 없이 시험할 수 있게 엔진과 떼어 둔다.

    make_ear("http://127.0.0.1:8025")      # ear6 asr_server(말 단위)를 흘림처럼 — 임시
    make_ear("ws://127.0.0.1:8027/stream") # 바깥 흘림 받아쓰기 서버(어절마다 시각이 온다)
    make_ear("ws://127.0.0.1:8028/stream", rich=True)  # 같은 줄기에서 큰 귀 글(enrich)만 — 발화가 자라는 동안 중간 글이 온다

모두 feed(x16) · poll() · active() · echo() · close() · log 를 갖는다. 받아쓰기는 따로 실에서 해서 칸 걸음을 막지 않는다.
"""
import io
import json
import os
import queue
import re
import threading
import time
import urllib.request
import wave

import numpy as np

RATE = 16000
FALLBACK = os.environ.get("EAR_FALLBACK", "http://127.0.0.1:8025")


class Ear6:
    """바깥 받아쓰기 ear6(asr_server, 말 단위)을 흘림처럼 쓴다. 말하는 동안 PARTIAL 초마다 그때까지의 말을 다시 받아써,
    앞뒤 두 판이 같은 어절만 낸다(마지막 어절은 아직 바뀔 수 있어 뺀다). 쉼이 END 초 이어져 말이 끝나면 남은 어절을 다 낸다.
    어절 끝 시각이 없어 글이 도착한 칸에 넣는다. 그래서 학습(어절 끝 + 0.3초)보다 0.5~1초 늦다. 흘림 받아쓰기 서버가 붙으면 이 자리를 바꾼다.
    받아쓰기는 따로 실에서 한다 — 한 번에 0.3초쯤 걸려 칸 걸음을 막으면 안 된다."""

    WIN, RMS, END, PRE, PARTIAL, MIN_VOICED = 320, 0.015, 0.4, 0.3, 0.8, 0.12

    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self.step = self.WIN / RATE
        self.rest = np.zeros(0, np.float32)
        self.pre: list[np.ndarray] = []
        self.buf: list[np.ndarray] | None = None
        self.quiet = self.since = self.voiced = 0.0
        self.utt = 0
        self.jobs: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        self.ready: list[tuple[bool, str]] = []
        self.cur, self.prev, self.emitted = 0, [], 0
        self.log: list[dict] = []
        threading.Thread(target=self.work, daemon=True).start()

    def feed(self, x: np.ndarray) -> None:
        buf = np.concatenate((self.rest, x))
        n = len(buf) // self.WIN
        self.rest = buf[n * self.WIN:]
        for w in buf[: n * self.WIN].reshape(n, self.WIN):
            loud = float(np.sqrt(np.mean(w * w))) > self.RMS
            if self.buf is None:
                self.pre = (self.pre + [w])[-round(self.PRE / self.step):]
                if loud:
                    self.utt += 1
                    self.buf, self.quiet, self.since, self.voiced = list(self.pre), 0.0, 0.0, 0.0
                continue
            self.buf.append(w)
            self.quiet = 0.0 if loud else self.quiet + self.step
            self.voiced += self.step * loud
            self.since += self.step
            if self.quiet >= self.END:
                # 문 소리·딸깍 같은 짧은 소리는 받아쓰기가 「음.」을 지어낸다
                if self.voiced >= self.MIN_VOICED:
                    self.jobs.put((self.utt, np.concatenate(self.buf), True))
                self.buf, self.pre = None, []
            elif self.since >= self.PARTIAL:
                self.jobs.put((self.utt, np.concatenate(self.buf), False))
                self.since = 0.0

    def work(self) -> None:
        while True:
            jobs = [self.jobs.get()]
            while not self.jobs.empty():
                jobs.append(self.jobs.get_nowait())
            for i, job in enumerate(jobs):
                if job is None:
                    return
                utt, x, final = job
                if not final and any(j is not None and j[0] == utt for j in jobs[i + 1:]):
                    continue
                try:
                    words = self.ask(x).split()
                except Exception as e:  # noqa: BLE001  (받아쓰기가 죽어도 통화는 이어 간다)
                    print("ear6", type(e).__name__, e, flush=True)
                    words = []
                self.settle(utt, words, final)

    def ask(self, x: np.ndarray) -> str:
        b = io.BytesIO()
        with wave.open(b, "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
            w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
        req = urllib.request.Request(self.url + "/transcribe", data=b.getvalue(), headers={"Content-Type": "audio/wav"})
        with urllib.request.urlopen(req, timeout=10) as r:
            out = json.loads(r.read())
        self.log.append({"t": round(time.time(), 2), "sec": round(len(x) / RATE, 2), "text": out.get("plain", ""), "ms": out.get("ms")})
        # ear6 는 화자 표시(‹주›)를 글 앞에 붙이고 말 아닌 소리를 [잡음]·[웃음] 으로 적는다 — 학습한 사람 말 글에는 없다
        return re.sub(r"‹[^›]*›|\[[^\]]*\]", " ", out.get("plain", ""))

    def settle(self, utt: int, words: list[str], final: bool) -> None:
        if utt != self.cur:
            self.cur, self.prev, self.emitted = utt, [], 0
        if final:
            new = words[self.emitted:]
        else:
            c = 0
            while c < min(len(self.prev), len(words) - 1) and self.prev[c] == words[c]:
                c += 1
            new, self.prev = words[self.emitted: c], words
        with self.lock:
            self.ready += [(self.emitted + i == 0, w if self.emitted + i == 0 else " " + w) for i, w in enumerate(new)]
        self.emitted += len(new)

    def poll(self) -> list[tuple[bool, str]]:
        """새로 굳은 조각들 — (말 첫 어절인가, 이어 붙일 조각)."""
        with self.lock:
            out, self.ready = self.ready, []
        return out

    def active(self) -> bool:
        return False

    def echo(self, t: float, cut: bool = False) -> None:
        pass

    def cutting(self) -> bool:
        return False

    def close(self) -> None:
        self.jobs.put(None)


class StreamEar:
    """바깥 흘림 받아쓰기 서버(:8027 웹소켓). 통화 하나에 줄 하나를 열어 PCM16 16k 를 그대로 흘리면 어절마다
    {"ev":"word","text","start","end"}(줄 첫머리부터 소리 초)가 온다. 어절 사이가 GAP 초 넘게 벌어지면 새 말로 보고
    첫 어절 앞에 화자 표시를 붙인다(학습 줄은 말 덩이 첫머리에 붙였다). 통화가 끝나면 {"type":"end"} 를 보내야 마지막 어절이 나온다.
    lag = 어절이 왔을 때까지 흘려 보낸 소리 - end 는 서버 계산·전달만 잰다 — end 가 이미 마지막 글자가 나온 0.16초 조각 끝이라
    말이 실제로 끝난 뒤의 늦음은 못 잰다(그건 받아쓰기 쪽에서 강제 정렬로 잰다).
    서버가 다시 뜨면(1012 service restart) 줄을 다시 연다 — 첫 시험 통화가 서버를 2판으로 바꾼 1초 뒤에 시작해 통화 내내 아무것도
    못 들었고, 글 없이 소리만 들은 나쵸는 「성함이랑 연락처를」 같은 엉뚱한 말을 했다. 새 줄의 시각은 0 부터라 그때까지 보낸 소리를 더한다."""

    GAP, RETRY = 0.6, 1.0
    # 조각 모드(:8028)는 글자가 나오는 대로 낱말을 쪼개 보낸다(「기」「운」「차」「리」「는」). 조각마다 따로 토큰으로 바꿔 넣으니 전이중이
    # 말을 못 알아들었다(「기운 나는 방법을 물어본 거야」에 「회의 장소랑 시간 찾아볼게요」) — 학습 글은 어절 꼴이다.
    # 그래서 조각을 낱말로 모아 넘긴다: 다음 낱말이 시작되거나 마지막 조각 뒤 HOLD 초가 지나면 그 낱말을 닫는다.
    # 귀가 0.16초 걸음마다 조각을 내니 그보다 길어야 한 낱말의 조각이 갈리지 않는다(0.12초일 땐 「누」「구」「세」「요」로 갈렸다)
    HOLD = 0.2

    def __init__(self, url: str):
        self.url = url
        self.ws = self.connect()
        self.fed = self.sent = self.offset = 0
        self.last_end: float | None = None
        self.lock = threading.Lock()
        self.ready: list[tuple[bool, str, float]] = []
        self.parts: list[tuple[bool, str, float]] = []
        self.log: list[dict] = []
        self.out: queue.Queue = queue.Queue()
        self.receiver: threading.Thread | None = None
        self.closing = False
        threading.Thread(target=self.run, daemon=True).start()

    def connect(self):
        from websockets.sync.client import connect

        return connect(self.url, max_size=None, open_timeout=5)

    def feed(self, x: np.ndarray) -> None:
        self.fed += len(x)
        self.out.put((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())

    def run(self) -> None:
        """보내기 — 줄이 끊기면 다시 열고, 그동안 쌓인 소리는 새 줄로 보낸다(끊길 때 보내던 한 조각만 잃는다)."""
        while True:
            self.offset = self.sent
            self.receiver = threading.Thread(target=self.recv_loop, args=(self.ws, self.offset / RATE), daemon=True)
            self.receiver.start()
            try:
                while True:
                    b = self.out.get()
                    if b is None:
                        self.ws.send(json.dumps({"type": "end"}))
                        return
                    self.ws.send(b)
                    self.sent += len(b) // 2
            except Exception as e:  # noqa: BLE001  (귀가 끊겨도 통화는 이어 간다)
                print("흘림 귀 끊김", type(e).__name__, e, flush=True)
            self.log.append({"reconnect": round(self.sent / RATE, 2)})
            while True:
                time.sleep(self.RETRY)
                if self.closing:
                    return
                try:
                    self.ws = self.connect()
                    break
                except Exception as e:  # noqa: BLE001
                    print("흘림 귀 다시 붙기", type(e).__name__, e, flush=True)

    def recv_loop(self, ws, base: float) -> None:
        try:
            for msg in ws:
                e = json.loads(msg)
                if e.get("ev") == "done":
                    return
                self.event(e, base)
        except Exception as e:  # noqa: BLE001
            print("흘림 귀 받기", type(e).__name__, e, flush=True)

    def event(self, e: dict, base: float) -> None:
        if e.get("ev") == "enrich":
            # 둘째 겹 귀(큰 모델)가 말 끝 1초쯤 뒤에 보내는 확정 글·화자·소리. 전이중에는 넣지 않고(들어간 글은 못 고친다)
            # 기록에만 남긴다 — 흘림 글과 견주고, 주 화자가 아닌 말을 가려내는 데 쓸 재료다
            self.log.append({"enrich": e.get("turns"), "sounds": e.get("sounds"), "start": round(e.get("start", 0) + base, 2),
                             "end": round(e.get("end", 0) + base, 2), "lag": round(self.fed / RATE - e.get("end", 0) - base, 2)})
            return
        if e.get("ev") != "word" or not e.get("text", "").strip():
            return
        w, start, end = e["text"].strip(), e["start"] + base, e["end"] + base
        # 긴 어절이 둘로 갈려 오면 뒷조각에 join 이 붙는다(「기간」+「이라든지」) — 띄어쓰기 없이 앞 어절에 잇는다
        join = bool(e.get("join")) and self.last_end is not None
        first = not join and (self.last_end is None or start - self.last_end > self.GAP)
        self.last_end = end
        self.log.append({"text": w, "start": round(start, 2), "end": round(end, 2), "join": join, "lag": round(self.fed / RATE - end, 3)})
        with self.lock:
            self.ready.append((first, w if first or join else " " + w, time.time()))

    def poll(self) -> list[tuple[bool, str]]:
        with self.lock:
            self.parts += self.ready
            self.ready = []
        words: list[list[tuple[bool, str, float]]] = []
        for part in self.parts:
            if words and not part[0] and not part[1].startswith(" "):
                words[-1].append(part)
            else:
                words.append([part])
        # 낱말을 닫는 때는 글자가 든 마지막 조각부터 잰다 — 문장부호는 말 뒤 침묵을 보고 0.3~0.5초 늦게 따로 와, 그것까지 기다리면
        # 마지막 낱말이 그만큼 늦는다(뒤늦은 부호는 제 조각으로 따로 나간다)
        lettered = [t for _, text, t in words[-1] if re.sub(r"[\s\W_]+", "", text)] if words else []
        open_last = bool(lettered) and time.time() - lettered[-1] < self.HOLD
        closed = words[:-1] if open_last else words
        self.parts = words[-1] if open_last else []
        return [(w[0][0], "".join(text for _, text, _ in w)) for w in closed]

    def active(self) -> bool:
        """아직 닫지 않은 낱말이 있나 — 엔진은 이게 풀린 뒤에야 말이 다 왔다고 본다. 닫힌 낱말만 보고 0.35초를 재면
        모으는 중인 마지막 낱말이 오기 전에 대답을 열었다(「또 다른 방법도」에 열고 0.1초 뒤 「있어?」가 와 한 번 더 대답)."""
        with self.lock:
            return bool(self.parts or self.ready)

    def echo(self, t: float, cut: bool = False) -> None:
        pass

    def cutting(self) -> bool:
        """지금 자라는 말이 맞장구가 아닌 말인가 — 굳은 글이 오기 전에 끼어들기를 알아챌 때 쓴다(이 귀는 자라는 말을 미리 못 본다)."""
        return False

    def close(self) -> None:
        self.closing = True
        self.out.put(None)
        time.sleep(0.05)
        if self.receiver is not None:
            self.receiver.join(timeout=3)
        self.ws.close()


class RichEar(StreamEar):
    """흘림 받아쓰기 서버의 :8028 줄기에서 둘째 겹(큰 귀)의 enrich 사건만 읽는다 — 0.6B 흘림 낱말(word 사건)은 맥 마이크 소리에서 첫 낱말과
    긴 말 뒷부분을 통째로 놓친다(「왜 이렇게 끊겨」가 「이렇게 끊겨」, 「근데 이게 한 단어씩 …」이 「근데 이게 한다」).
    발화는 소리 크기로 잘려 온다: 자라는 동안 {"partial":true,"start","end","raw","stable"} 가 0.8초마다(말이 멎은 듯하면 바로),
    0.48초 조용하면 partial 없는 사건이 한 번. stable 은 안 바뀌는 앞부분이라 거기까지만 낸다(들어간 글은 못 고친다).
    다만 raw 가 두 번 내리 같으면 말은 멎었는데 다른 소리가 발화를 열어 둔 것이라 다 낸다(「야」 한 마디가 닫히는 데 2.7초 걸렸다).
    그렇게 낸 마지막 낱말이 뒤에 자라면(「끊어」 → 「끊어졌는데.」) 자란 몫을 띄어쓰기 없이 이어 붙인다 — 바뀐 낱말은 못 고친다.
    주 화자(‹주›) 말만 낸다 — 옆 사람 말, 그리고 이름 힌트가 글로 새어 나온 것(‹옆›나쵸, 지호.)이 다른 화자로 온다.
    나쵸가 말하는 동안 스피커 소리가 0.1초쯤 틱 하고 마이크로 새면 큰 귀가 그걸 「네.」「응.」으로 받아쓰고, 엔진은 그 글에 또 대답한다.
    엔진이 나쵸 소리가 들리는 칸을 echo() 로 알려 주면 거의 통째로 그 안에 든 발화는 버린다. 끼어들어 나쵸를 멈춘 말(cut)은 살린다."""

    # 새는 소리는 엔진 시계와 거의 같은 때 온다(사용자 통화: 나쵸 소리 17.23~18.78초 안의 18.0초, 35.13~36.94초 안의 36.2초) —
    # 꼬리를 길게 잡으면 나쵸 말이 끝나자마자 한 짧은 대답(「응」)을 버린다
    HEAD, TAIL, ECHO = 0.3, 0.3, 0.8
    # 새는 소리는 한두 낱말짜리 틱이다. 긴 말까지 버리면 나쵸 말 끝자락에 겹쳐 시작한 진짜 말이 통째로 사라진다
    # (「왜 이렇게 힘이 없어?」 1.7초 — 나쵸 말이 0.7초 뒤에 끝나 끼어들기로도 안 잡혔다)
    LEAK_WORDS, LEAK_SECS = 2, 1.0

    def __init__(self, url: str):
        self.utt: float | None = None
        self.given: list[str] = []
        self.last_raw, self.waiting = None, False
        # 자라는 발화에서 지금까지 들린 주 화자 낱말(새는 소리로 본 것은 뺀다) — 굳기 전이라 글로는 못 내도 끼어들기 판단에는 쓴다
        self.growing: list[str] = []
        self.spoke: list[float] = []
        self.cuts: list[float] = []
        # words=0: 0.6B 흘림 귀를 아예 안 돌린다 — 0.16초마다 GPU 한 걸음을 쓰던 몫이 빠져 엔진·큰 귀가 덜 밀린다
        super().__init__(url + ("&" if "?" in url else "?") + "words=0")

    @staticmethod
    def main(text: str) -> list[str]:
        parts = re.split(r"‹([^›]*)›", text)
        said = parts[0] + " ".join(t for who, t in zip(parts[1::2], parts[2::2]) if who == "주")
        return re.sub(r"\[[^\]]*\]", " ", said).split()

    def echo(self, t: float, cut: bool = False) -> None:
        (self.cuts if cut else self.spoke).append(t)

    def echoed(self, start: float, end: float) -> bool:
        spoke, ts = np.array(self.spoke), np.arange(start, end, 0.05)
        if not len(spoke) or not len(ts) or any(start - self.HEAD <= c <= end + self.TAIL for c in self.cuts):
            return False
        i = np.searchsorted(spoke, ts + self.HEAD, "right") - 1
        return float(np.mean((i >= 0) & (ts - spoke[np.maximum(i, 0)] <= self.TAIL))) >= self.ECHO

    def event(self, e: dict, base: float) -> None:
        if e.get("ev") != "enrich":
            return
        start, end, partial, raw = e["start"] + base, e["end"] + base, bool(e.get("partial")), e.get("raw", "")
        if start != self.utt:
            self.utt, self.given, self.last_raw = start, [], None
        whole = not partial or raw == self.last_raw
        self.last_raw = raw
        words = self.main(raw if whole else e.get("stable", ""))
        echo = len(self.main(raw)) <= self.LEAK_WORDS and end - start < self.LEAK_SECS and self.echoed(start, end)
        n = len(self.given)
        new = [] if echo else [(n + i == 0, w if n + i == 0 else " " + w) for i, w in enumerate(words[n:])]
        if not echo and n and len(words) >= n and words[n - 1] != self.given[-1] and words[n - 1].startswith(self.given[-1]):
            new.insert(0, (False, words[n - 1][len(self.given[-1]):]))
            self.given[-1] = words[n - 1]
        self.log.append({"raw": raw, "partial": partial, "start": round(start, 2), "end": round(end, 2), "echo": echo,
                         "new": "".join(piece for _, piece in new), "lag": round(self.fed / RATE - end, 2)})
        with self.lock:
            self.ready += [(first, piece, time.time()) for first, piece in new]
            self.given += words[n:] if not echo else []
            self.waiting = partial and not echo and self.main(raw) != self.given
            self.growing = self.main(raw) if partial and not echo else []

    def poll(self) -> list[tuple[bool, str]]:
        with self.lock:
            out, self.ready = [(first, piece) for first, piece, _ in self.ready], []
        return out

    def active(self) -> bool:
        """자라는 발화에 아직 안 굳은 낱말이 있나 — 엔진은 이게 풀린 뒤에야 말이 다 왔다고 본다."""
        with self.lock:
            return self.waiting or bool(self.ready)

    def cutting(self) -> bool:
        # 첫 조각(말한 지 0.8초)은 굳은 낱말이 없어 글이 비어 온다 — 굳기를 기다리면 끼어들고 1.3초 뒤에야 멈췄다
        with self.lock:
            return bool(self.growing) and not nod(" ".join(self.growing))


# 듣고 있다는 표시로 내는 말 — 「아니」「잠깐」「근데」처럼 말을 가로채는 낱말은 넣지 않는다
NODS = frozenset("네 넵 넹 예 응 웅 어 음 아 오 와 아하 그래 그래요 그렇구나 그렇군요 그렇죠 그치 그쵸 맞아 맞아요 좋아 좋아요 "
                 "알겠어 알겠어요 알았어 오케이 진짜 정말".split())


def nod(text: str) -> bool:
    """맞장구뿐인 말인가(낱말 셋까지 — 「네 네 네」)"""
    said = re.sub(r"[^\w\s]", "", text).split()
    return 0 < len(said) <= 3 and all(w in NODS for w in said)


def make_ear(url: str, rich: bool = False):
    if not url.startswith("ws"):
        return Ear6(url)
    try:
        return (RichEar if rich else StreamEar)(url)
    except Exception as e:  # noqa: BLE001
        # 흘림 귀 서버가 다시 뜨는 40초 사이에 건 통화가 통째로 실패했다 — 그런 통화는 말 단위 서버를 두드려 듣는다
        print("흘림 귀에 못 붙음 — 예비 귀로", type(e).__name__, e, flush=True)
        return Ear6(FALLBACK)
