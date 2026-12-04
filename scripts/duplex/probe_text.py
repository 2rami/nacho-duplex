"""drama-3 본체가 TTS 학습 뒤에도 글로 생각하는지 본다 — 전이중 모델이 속말 글을 스스로 쓸 수 있나를 가르는 탐침.

    python probe_text.py [http://127.0.0.1:9301]

바탕판·나쵸판 둘 다, 생각 칸을 비운 꼴(<think></think>)과 안 비운 꼴로 묻는다. 탐욕 디코드라 같은 입력엔 같은 답이다.
"""

import json
import sys
import urllib.request

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:9301") + "/chat"
QUESTIONS = [
    "오늘 점심 뭐 먹을지 하나만 추천해 줘.",
    "서울에서 부산까지 KTX로 보통 얼마나 걸려?",
    "열두 곱하기 일곱은 얼마야?",
    "나 요즘 회사 일이 너무 힘들어.",
]
SYSTEM = "너는 지호님의 AI 비서 나쵸야. 전화로 짧고 따뜻하게 해요체로 답해."

for voice in ("base", "nacho"):
    for prefix in ("", "<think>\n\n</think>\n\n"):
        for q in QUESTIONS:
            body = {"voice": voice, "prefix": prefix, "max_tokens": 80,
                    "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]}
            req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
            out = json.load(urllib.request.urlopen(req, timeout=300))
            think = "생각칸비움" if prefix else "그대로"
            print(f"[{voice}·{think}] {q}\n  → {out.get('text', out.get('error'))!r}", flush=True)
