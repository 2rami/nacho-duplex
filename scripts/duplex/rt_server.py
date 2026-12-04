"""폰 브라우저와 실시간 전이중 엔진 사이에 소리를 흘린다 — 웹소켓 하나로 마이크 소리(16kHz)를 올리고 나쵸 소리(24kHz)를 받는다.

    python rt_server.py --fake [--port 8798]          # 엔진 없이 길만 시험(받은 소리를 0.5초 늦춰 되돌린다)
    (duplex_rt.py --serve 가 이 앱에 진짜 엔진을 끼워 띄운다)

브라우저는 https 에서만 마이크를 연다 — 같은 망 IP 에는 자체 서명 인증서(--cert/--key)를 쓰고 폰에서 한 번 「방문」을 누른다.
에코 제거(echoCancellation)를 켜 나쵸 소리가 마이크로 되울려 끊기·받아쓰기를 건드리지 않게 한다.
주소에 무작위 표(token)를 넣어 같은 망의 다른 사람이 우연히 열지 않게 한다. 한 번에 한 통화만 받는다.
?file=1 을 붙이면 마이크 대신 고른 소리 파일을, ?src=주소 면 그 소리를 흘려 넣는다(사람 없이 시험할 때 — --test-wav 가 test.wav 로 준다).
?mute=1 이면 나쵸 소리를 스피커로 내지 않는다(시험 탭이 사람 맥에서 소리 내지 않게).
?buf=초 는 나쵸 소리를 틀기 전에 쌓아 둘 양(기본 0.2). 8칸(0.37초) 덩이로 보내던 때는 0.7초를 쌓아야 안 끊겼고 그만큼 대답이 늦었다 —
지금은 엔진이 0.37초까지 앞서 만들어 3칸 덩이로 보내니(duplex_rt LEAD) 조금만 쌓아도 된다.
통화의 계산은 한 실(thread)에서만 한다 — CUDA graph·inference_mode 가 실마다 따로라, 실이 바뀌면 같은 엔진을 못 쓴다.
"""
import argparse
import asyncio
import json
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor

from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response

IN_RATE, OUT_RATE = 16000, 24000

# 페이지는 요청마다 파일에서 읽는다 — 화면·재생을 고쳐도 엔진(무게 10분)을 다시 올리지 않게
PAGE_FILE = Path(__file__).with_name("rt_page.html")



class FakeSession:
    """엔진 없이 길만 — 받은 소리를 0.5초 늦춰 24kHz 로 되돌리고, 1초마다 사건 하나를 낸다."""

    def __init__(self, params: dict):
        self.delay = np.zeros(int(0.5 * IN_RATE), np.float32)
        self.seen = 0

    def push(self, pcm: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        self.delay = np.concatenate((self.delay, pcm))
        out, self.delay = self.delay[: len(pcm)], self.delay[len(pcm):]
        before, self.seen = self.seen, self.seen + len(pcm)
        events = [{"type": "heard", "text": f"{self.seen / IN_RATE:.0f}초 들음"}] if self.seen // IN_RATE > before // IN_RATE else []
        return np.interp(np.arange(0, len(out), IN_RATE / OUT_RATE), np.arange(len(out)), out).astype(np.float32), events

    def close(self) -> None:
        pass


def make_app(factory, token: str, test_wav: str = "", tts=None) -> FastAPI:
    """factory(주소 물음표 뒤 값들) → 통화 하나(push(16kHz float32) → (24kHz float32, 사건들), close()).
    tts(글, 통화 중인가) → wav 바이트(못 만들 때 None) — 엔진의 말 패스로 글을 읽힌다(POST …/tts, 본문이 글)."""
    app = FastAPI()
    busy = threading.Lock()
    worker = ThreadPoolExecutor(1)

    @app.get(f"/t/{token}/")
    def page():
        return HTMLResponse(PAGE_FILE.read_text())

    if test_wav:
        @app.get(f"/t/{token}/test.wav")
        def test():
            return FileResponse(test_wav, media_type="audio/wav")

    if tts:
        @app.post(f"/t/{token}/tts")
        async def speak(req: Request):
            text = (await req.body()).decode()
            # 통화가 없으면 통화 자리를 잡고 만든다(만드는 중에 통화가 열려 말 패스가 섞이지 않게)
            idle = busy.acquire(blocking=False)
            try:
                wav = await asyncio.get_running_loop().run_in_executor(worker, tts, text, not idle)
            finally:
                if idle:
                    busy.release()
            return Response(wav, media_type="audio/wav") if wav else Response("나쵸가 말하는 중이에요", 409)

    @app.websocket(f"/t/{token}/ws")
    async def talk(ws: WebSocket):
        await ws.accept()
        if not busy.acquire(blocking=False):
            await ws.send_text(json.dumps({"type": "status", "text": "다른 통화가 이어지고 있어요"}))
            await ws.close()
            return
        loop = asyncio.get_running_loop()
        try:
            try:
                session = await loop.run_in_executor(worker, factory, dict(ws.query_params))
            except Exception as e:  # noqa: BLE001  (귀 서버가 안 떠 있을 때 — 폰 화면에 까닭을 보인다)
                await ws.send_text(json.dumps({"type": "status", "text": f"통화를 못 열었어요: {type(e).__name__} {e}"}, ensure_ascii=False))
                await ws.close()
                return
            await ws.send_text(json.dumps({"type": "status", "text": "말씀하세요"}))
            while True:
                pcm = np.frombuffer(await ws.receive_bytes(), dtype="<i2").astype(np.float32) / 32768
                out, events = await loop.run_in_executor(worker, session.push, pcm)
                # 말 끝 알림(end)은 그 말의 마지막 소리 뒤에 보낸다 — 재생기가 그걸 받고 남은 소리를 쌓인 양과 상관없이 튼다
                late = [e for e in events if e.get("type") == "end"]
                for e in events:
                    if e.get("type") != "end":
                        await ws.send_text(json.dumps(e, ensure_ascii=False))
                if len(out):
                    await ws.send_bytes((np.clip(out, -1, 1) * 32767).astype("<i2").tobytes())
                for e in late:
                    await ws.send_text(json.dumps(e))
                if getattr(session, "over", False):
                    await ws.close()
                    break
        except WebSocketDisconnect:
            pass
        finally:
            if "session" in locals():
                await loop.run_in_executor(worker, session.close)
            busy.release()

    return app


def serve(app: FastAPI, port: int, cert: str = "", key: str = "", bind: str = "0.0.0.0") -> None:
    servers = [uvicorn.Server(uvicorn.Config(app, host=bind, port=port, log_level="warning", ssl_certfile=cert or None, ssl_keyfile=key or None))]
    if cert:
        # 맥에서 ssh -L 로 끌어와 쓰는 길 — 127.0.0.1 은 http 여도 브라우저가 마이크를 열고, 자체 서명 경고도 없다
        servers.append(uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port + 1, log_level="warning")))

    async def run() -> None:
        await asyncio.gather(*(s.serve() for s in servers))

    asyncio.run(run())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fake", action="store_true")
    p.add_argument("--port", type=int, default=8798)
    p.add_argument("--cert", default="")
    p.add_argument("--key", default="")
    p.add_argument("--test-wav", default="")
    a = p.parse_args()
    assert a.fake, "진짜 엔진은 duplex_rt.py --serve 로 띄운다"
    token = secrets.token_hex(6)
    print(f"RT-READY {'https' if a.cert else 'http'}://127.0.0.1:{a.port}/t/{token}/", flush=True)
    serve(make_app(FakeSession, token, a.test_wav), a.port, a.cert, a.key)
