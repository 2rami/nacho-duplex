"""보류 통화를 llama-server 에 틱마다 흘려 두뇌의 판단을 잰다. 사람 쪽(heard)은 기록 그대로, 비서 쪽은 두뇌가 낸 말을 이어 붙인다.

    python3 eval_closed.py URL CALLS.jsonl --out OUT.json [--limit N] [--system micro|brain]

말하기/듣기 규칙(MicroTurn): 첫 토큰이 '<' 일 확률이 0.3 이상이면 '<' 를 허용해 그대로 뽑고(<listen> 또는 <ask> …),
아니면 '<' 를 막고 낱말을 뽑는다.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
import time
import urllib.request
from collections import defaultdict

THR = 0.3
SYSTEMS = {
    "micro": ("You are a voice assistant in a live phone call; both sides can talk at the same time. Every 0.6 seconds "
              "you get what the microphone heard in that moment, as a streaming transcript fragment, or <no voice>. You "
              "reply with up to three new words to say next, or <listen> to add nothing."),
    "brain": ("You are a voice assistant in a live phone call; both sides can talk at the same time. Every 0.6 seconds "
              "you get what the microphone heard in that moment, as a streaming transcript fragment, or <no voice>. You "
              "reply with up to three new words to say next, or <listen> to add nothing. When you need live information "
              "or an action, reply <ask> and the request; its answer arrives later as <result>."),
}
SPEAK_TAGS = {"start", "speak", "relay", "keep_talking", "continuer"}
TEMPLATES = {  # (시스템, 사람 틱 + 비서 머리, 비서 꼬리, 멈춤)
    "chatml": ("<|im_start|>system\n{s}<|im_end|>\n", "<|im_start|>user\n{h}<|im_end|>\n<|im_start|>assistant\n",
               "<|im_end|>\n", ["<|im_end|>", "\n"]),
    # Inkling 2 Mini — 생각 수준 0 줄을 시스템 바로 뒤에 둔다(chat_template.jinja 와 같은 자리)
    "inkling": ("<|message_system|><|content_text|>{s}<|end_message|>"
                "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>",
                "<|message_user|><|content_text|>{h}<|end_message|><|message_model|><|content_text|>",
                "<|end_message|><|content_model_end_sampling|>", ["<|end_message|>", "\n"]),
}


def complete(url: str, body: dict) -> dict:
    req = urllib.request.Request(url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))


class Brain:
    def __init__(self, url: str, system: str, template: str = "chatml"):
        self.url = url
        sys_fmt, self.turn, self.end, self.stop = TEMPLATES[template]
        self.prefix = sys_fmt.format(s=system)
        self.lt = None

    def step(self, heard: str) -> tuple[str, float, float]:
        p = self.prefix + self.turn.format(h=heard)
        # Inkling GGUF 는 <|end_message|> 를 끝 토큰으로 안 쳐서 그 뒤 사람 차례(<no voice> …)까지 지어 쓴다 —
        # 특수 토큰은 글로 안 나와 멈춤 문자열로 못 잡으니, 다음 틱 머리에 오는 글자로 끊는다
        body = {"prompt": p, "n_predict": 40, "temperature": 0, "cache_prompt": True, "n_probs": 20,
                "stop": self.stop + ["<listen>", "<no voice>", "<result>"]}
        t0 = time.time()
        j = complete(self.url, body)
        top = j["completion_probabilities"][0]["top_logprobs"] if j.get("completion_probabilities") else []
        # 특수 토큰(<|…|>)은 '듣기'가 아니다 — 빈 답으로 바로 끝내려는 것
        p_lt = sum(math.exp(x["logprob"]) for x in top if x["token"].startswith("<") and not x["token"].startswith("<|"))
        if self.lt is None:
            ids = [x["id"] for x in top if x["token"] == "<"]
            self.lt = ids[0] if ids else None
        out = j["content"].strip()
        if out.startswith("<") and p_lt < THR and self.lt is not None:  # 한 토큰짜리 '<' 가 말하기를 이긴 경우 — 막고 다시
            body["logit_bias"] = [[self.lt, False]]
            body["n_probs"] = 0
            out = complete(self.url, body)["content"].strip()
        if out.startswith("<ask>"):
            out = "<ask>" + out[5:].split("<")[0].rstrip()
        elif not out.startswith("<"):
            out = out.split("<")[0].strip()
        if not out or out.startswith("<listen") or (p_lt >= THR and not out.startswith("<")):
            out = "<listen>"
        ms = (time.time() - t0) * 1000
        self.prefix = p + out + self.end
        return out, p_lt, ms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("calls")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-ticks", type=int, default=0, help="통화마다 앞 N 틱만(느린 모델 맛보기)")
    ap.add_argument("--system", default="brain", choices=list(SYSTEMS))
    ap.add_argument("--template", default="chatml", choices=list(TEMPLATES))
    a = ap.parse_args()
    calls = [json.loads(l) for l in open(a.calls)]
    if a.limit:
        calls = calls[: a.limit]
    by_tag = defaultdict(lambda: [0, 0])  # [맞음, 전체]
    ask_hit = ask_tot = 0
    lat = []
    log = []
    for ci, c in enumerate(calls):
        b = Brain(a.url, SYSTEMS[a.system], a.template)
        ticks = c["ticks"][: a.max_ticks] if a.max_ticks else c["ticks"]
        outs = []
        for k, t in enumerate(ticks):
            out, p_lt, ms = b.step(t["heard"])
            outs.append(out)
            lat.append(ms)
            log.append({"call": ci, "k": k, "heard": t["heard"], "gold": t["said"], "tag": t["tag"], "out": out,
                        "p_listen": round(p_lt, 3)})
        for k, t in enumerate(ticks):
            tag, out = t["tag"], outs[k]
            spoke = not out.startswith("<")
            if tag == "ask":
                ask_tot += 1
                ask_hit += any(o.startswith("<ask>") for o in outs[max(0, k - 2): k + 3])
                continue
            want_speak = tag in SPEAK_TAGS
            by_tag[tag][0] += int(spoke == want_speak)
            by_tag[tag][1] += 1
        print(f"call {ci + 1}/{len(calls)} ticks {len(ticks)}", flush=True)
    res = {tg: {"acc": round(h / n, 3), "n": n} for tg, (h, n) in sorted(by_tag.items())}
    res["ask"] = {"acc": round(ask_hit / max(ask_tot, 1), 3), "n": ask_tot}
    res["latency_ms"] = {"median": round(st.median(lat)), "p90": round(sorted(lat)[int(len(lat) * 0.9)])}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    json.dump({"summary": res, "log": log}, open(a.out, "w"), ensure_ascii=False, indent=0)


if __name__ == "__main__":
    main()
