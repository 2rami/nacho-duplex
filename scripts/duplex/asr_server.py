"""굽는 자리에서 줄마다 받아쓰기 검사 — render_call 이 구운 줄을 바로 받아써 글과 다르면 씨앗을 바꿔 다시 굽는다.

    HF_HUB_OFFLINE=1 asrvenv/bin/python asr_server.py [PORT]
    POST /asr {"wav": base64 int16 LE, "sr": 44100} → {"text"}

drama-3 는 씨앗에 따라 가끔 167자 줄을 1.8초에 끝내거나, 21자 줄을 25초 웅얼거림으로 늘인다(2026-11-24).
웅얼거림은 쉼이 아니라 길이·쉼 규칙으로는 안 걸려서, 받아쓰기로 본다.

기다리는 줄들을 한 묶음(BATCH)으로 받아쓴다 — 한 줄씩 잠그고 받아쓰던 때는 굽기 16통화가 줄을 서 3초짜리 줄 하나의 검사가
24~42초 걸렸고(2026-12-01), 통화 하나가 굽는 시간(40~100초)의 서너 배를 검사 기다리는 데 썼다. 굽기가 느린 까닭이 GPU 가 아니라 이것이었다.
"""
import base64
import json
import os
import queue
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import soxr
import torch
from qwen_asr import Qwen3ASRModel

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 9303
asr = Qwen3ASRModel.from_pretrained("Qwen/Qwen3-ASR-1.7B", dtype=torch.bfloat16, device_map="cuda", max_new_tokens=256)
BATCH = int(os.environ.get("ASR_BATCH", "16"))
jobs: queue.Queue = queue.Queue()


def work() -> None:
    while True:
        batch = [jobs.get()]
        while len(batch) < BATCH and not jobs.empty():
            batch.append(jobs.get())
        try:
            texts = [r.text for r in asr.transcribe(audio=[(x, 16000) for x, _ in batch], language="Korean")]
        except Exception as e:  # noqa: BLE001 — 묶음 하나가 서버를 죽이지 않게
            texts = [e] * len(batch)
        # 긴 소리(듣기 시험 40초)를 받을 때마다 캐시가 자라 66GB 까지 쥐고 학습을 OOM 으로 죽였다
        torch.cuda.empty_cache()
        for (_, out), text in zip(batch, texts):
            out.put(text)


threading.Thread(target=work, daemon=True).start()


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            x = np.frombuffer(base64.b64decode(body["wav"]), "<i2").astype(np.float32) / 32768
            x16 = soxr.resample(x, int(body.get("sr", 44100)), 16000)
            text = ""
            if len(x16):
                out: queue.Queue = queue.Queue()
                jobs.put((x16, out))
                text = out.get()
                if isinstance(text, Exception):
                    raise text
            data, code = json.dumps({"text": text}).encode(), 200
        except Exception as e:  # noqa: BLE001 — 줄 하나가 서버를 죽이지 않게
            data, code = json.dumps({"error": f"{type(e).__name__}: {e}"}).encode(), 500
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


print(f"받아쓰기 서버 :{PORT}", flush=True)
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
