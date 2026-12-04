"""시스템 프롬프트 없이 묶은 옛 학습 묶음(.pt)에 통화마다 프롬프트를 단다 — 소리 코드·글 줄은 그대로 둔다.

    python patch_system.py SAMPLES.pt OUT.pt DIALOGUES.jsonl [DIALOGUES2.jsonl …]

비서 통화(--secretary)는 통화마다 주인·통화 종류·미리 아는 것을 프롬프트로 받는데, 그 전 묶음은 모두 기본 한 줄이라
같이 배우면 「프롬프트가 없으면 지호님 비서, 있으면 프롬프트대로」가 섞인다. 옛 통화에도 같은 틀의 프롬프트를 준다:
  대본 통화(-dialog)  주인 김지호·호칭 지호님·비서 나쵸. 나쵸가 「대신 받았다·전해 드리겠다」고 하는 통화는 밖에서 온 전화, 아니면 주인 본인.
                      맡기기(<ask>)가 있으면 도구: 검색.
  진짜 박자 통화(-real) 실제 대화의 한 출연자를 나쵸 목소리로 다시 구운 것이라 비서의 대답이 아니다 — 「수다」로 따로 적어,
                      그 말버릇(되묻기·혼잣말)이 비서 통화로 새지 않게 한다. 말 주고받는 박자는 여기서 배운다.
"""
import json
import re
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
from gen_dialogues import system_text  # noqa: E402

CHAT = "full-duplex phone call. speaker 0 is a participant.\n역할: 친구끼리 편하게 나누는 수다. 비서 통화가 아니다."
CALLER = re.compile(r"대신 받|지호님 휴대폰|지호님 전화|전해 드릴|전달해 드릴|통화가 어려")

samples = torch.load(sys.argv[1])
turns = {}
for path in sys.argv[3:]:
    for line in open(path):
        d = json.loads(line)
        turns[d["id"]] = d["turns"]
count = {"수다": 0, "주인": 0, "받는 전화": 0, "대본 없음": 0}
for s in samples:
    if s["name"].endswith("-real"):
        s["system"] = CHAT
        count["수다"] += 1
        continue
    t = turns.get(int(re.search(r"call(\d+)", s["name"])[1]))
    if t is None:
        count["대본 없음"] += 1
        continue
    said = " ".join(str(x.get(k) or "") for x in t for k in ("assistant", "filler", "barge_reply"))
    caller = bool(CALLER.search(said))
    profile = {"assistant": "나쵸", "owner": "김지호", "title": "지호님",
               "line_text": "밖에서 걸려 온 전화를 대신 받음" if caller else "주인 본인과 통화",
               "tools": ["검색"] if any(x.get("ask") for x in t) else []}
    s["system"] = system_text(profile, ["지호님은 지금 통화가 어려움"] if caller else [])
    count["받는 전화" if caller else "주인"] += 1
torch.save(samples, sys.argv[2])
print(count, "→", sys.argv[2], flush=True)
