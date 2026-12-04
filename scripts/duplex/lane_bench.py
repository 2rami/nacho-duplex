"""줄 여럿 일꾼이 실제로 겹쳐 도는지 — 같은 줄을 1개·N개 동시에 보내 「소리 초 ÷ 걸린 초」를 견준다.

    python lane_bench.py http://127.0.0.1:9301 nacho 8
"""
import json
import sys
import threading
import time
import urllib.request

url, voice, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
TEXT = "잠깐만요, 내일 오후 일정 한번 확인해 볼게요. 세 시에 회의가 하나 있네요."


def one(out, i):
    body = json.dumps({"text": TEXT, "voice": voice, "max_frames": 400}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"{url}/gen", body, {"Content-Type": "application/json"}), timeout=900))
    out[i] = r.get("seconds", 0) if "error" not in r else -1


for k in (1, n):
    out = [0.0] * k
    t = time.time()
    th = [threading.Thread(target=one, args=(out, i)) for i in range(k)]
    [x.start() for x in th]
    [x.join() for x in th]
    wall = time.time() - t
    print(f"동시 {k}줄: 걸린 {wall:.1f}초 · 소리 합 {sum(out):.1f}초 · 실시간 배수 {sum(out) / wall:.2f} · 실패 {out.count(-1)}", flush=True)
