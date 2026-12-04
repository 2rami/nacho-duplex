"""think_eval 결과를 로컬 모델(sglang 으로 띄운 Qwen3.8-27B)로 매기고 모은다 — 대화가 노드 밖으로 나가지 않는다.

    python judge_eval.py EVAL.json [--url http://127.0.0.1:30917] [--workers 32]

뽑은 말마다 맥락(0~2)·헛소리·쓸데없는 맡기기·판정(좋음/보통/나쁨)을 받고, 원래 나쵸 말도 같이 매겨 채점기 자체를 본다
(원래 말이 「좋음」을 못 받으면 채점기가 짠 것이다). 결과: EVAL.judged.json + 요약(EVAL.summary.txt).
"""
import argparse
import json
import re
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROMPT = """전화 통화에서 「나쵸」가 할 다음 말을 채점한다. 아래는 지금까지의 대화다(사람 말은 받아쓰기라 조금 틀릴 수 있다).

{context}

[원래 이 자리에서 나쵸가 한 말 — 참고용, 정답은 이것 하나가 아니다]
{reference}

[채점할 나쵸의 말]
{candidate}

<ask>…</ask> 는 나쵸가 도구(검색·일정·계산 등)에 일을 맡기는 표시다. 사람에게는 들리지 않는다.

JSON 한 줄로만 답하라:
{{"context": 0|1|2, "nonsense": true|false, "bad_ask": true|false, "verdict": "good"|"ok"|"bad", "why": "한 문장"}}
- context: 2 = 바로 앞 사람 말(고쳐 말한 것·새로 준 정보 포함)에 맞게 받음, 1 = 이어지긴 하지만 핵심을 놓침, 0 = 엉뚱함
- nonsense: 앞뒤가 안 맞거나, 대화에 없는 사실·상황을 지어냄
- bad_ask: 맡길 필요가 없는데 <ask> 로 맡기거나, 대화와 상관없는 내용을 맡김
- verdict: 원래 말과 달라도 이 자리에서 자연스럽고 맞으면 good, 쓸 만하지만 아쉬우면 ok, 엉뚱하거나 지어내면 bad"""

p = argparse.ArgumentParser()
p.add_argument("eval")
p.add_argument("--url", default="http://127.0.0.1:30917")
p.add_argument("--workers", type=int, default=32)
args = p.parse_args()

model = json.load(urllib.request.urlopen(args.url + "/v1/models", timeout=30))["data"][0]["id"]


def judge(record: dict, candidate: str) -> dict:
    text = PROMPT.format(context="\n".join(record["context"][-12:]) or "(대화 시작)", reference=record["reference"],
                         candidate=candidate or "(아무 말도 안 함)")
    body = {"model": model, "messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 300,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(args.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    for _ in range(3):
        out = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["message"]["content"]
        m = re.search(r"\{.*\}", out, re.S)
        try:
            return json.loads(m.group(0))
        except (AttributeError, json.JSONDecodeError):
            continue
    return {"verdict": "error", "why": out[:200]}


records = json.loads(Path(args.eval).read_text())
jobs = [(r, i) for r in records for i in range(-1, len(r["samples"]))]
with ThreadPoolExecutor(args.workers) as pool:
    verdicts = list(pool.map(lambda job: judge(job[0], job[0]["reference"] if job[1] < 0 else job[0]["samples"][job[1]]), jobs))
for (r, i), v in zip(jobs, verdicts):
    if i < 0:
        r["reference_judged"] = v
    else:
        r.setdefault("judged", [None] * len(r["samples"]))[i] = v
Path(args.eval).with_suffix(".judged.json").write_text(json.dumps(records, ensure_ascii=False, indent=1))


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


lines = []
groups = defaultdict(list)
for r in records:
    for kind in ("전체", "합성" if not r["call"].endswith("-real") else "공개 대담"):
        groups[(r["variant"], kind)].append(r)
for (variant, kind), rs in sorted(groups.items()):
    js = [j for r in rs for j in r["judged"]]
    resp = [r for r in rs if r["kind"] == "response"]
    lines.append(
        f"{variant:5} {kind:3} 차례 {len(rs):3} · 좋음 {mean(j.get('verdict') == 'good' for j in js):.0%}"
        f" (8개 중 하나라도 {mean(any(j.get('verdict') == 'good' for j in r['judged']) for r in rs):.0%})"
        f" · 나쁨 {mean(j.get('verdict') == 'bad' for j in js):.0%} · 맥락 {mean(j.get('context', 0) for j in js):.2f}"
        f" · 헛소리 {mean(bool(j.get('nonsense')) for j in js):.0%} · 쓸데없는 맡기기 {mean(bool(j.get('bad_ask')) for j in js):.0%}"
        f" · 원래 말 좋음 {mean(r['reference_judged'].get('verdict') == 'good' for r in rs):.0%}"
        f" · 2초 안에 대답 {mean(r['p_answer'] for r in resp):.2f} · 사람 말 도중 열기 {mean(r['p_early'] for r in resp):.2f}")
lines.append("")
lines.append("— 들은 말 있음, 나쁨 예(차례마다 첫 번째)")
bad = [(r, s, j) for r in records if r["variant"] == "heard" for s, j in zip(r["samples"], r["judged"]) if j.get("verdict") == "bad"]
seen = set()
for r, s, j in bad:
    if (r["call"], r["sec"]) in seen or len(seen) >= 12:
        continue
    seen.add((r["call"], r["sec"]))
    lines += [f"[{r['call']} {r['sec']}s] 앞: {(r['context'] or ['(시작)'])[-1]}", f"  원래: {r['reference']}", f"  뽑음: {s}",
              f"  이유: {j.get('why', '')}"]
summary = "\n".join(lines)
Path(args.eval).with_suffix(".summary.txt").write_text(summary + "\n")
print(summary, flush=True)
print("JUDGE-DONE", flush=True)
