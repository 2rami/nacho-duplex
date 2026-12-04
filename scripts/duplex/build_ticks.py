"""전이중 학습 묶음(build_duplex 의 .pt)을 Qwen 이 읽는 「틱 줄」로 바꾼다 — 생각 쪽을 Qwen3.5-35B-A3B 전문가로 바꾸는 학습의 재료.

    python build_ticks.py OUT.pt PART.pt [PART.pt …]

생각 쪽이 배울 것은 「언제 말할지」와 짧은 해요체뿐이다(도구·기억은 Qwen 이 이미 한다). 그래서 소리는 버리고 시각만 남긴다:
통화를 Qwen 채팅 꼴 한 줄로 펴되, 사람 차례 안에 TICK 칸(0.19초)마다 그 칸에 받아쓴 어절이 있으면 어절을, 없으면 틱 토큰 하나를
놓는다 — 틱은 「조용히 0.19초가 흘렀다」다. 어절 사이마다 틱을 끼우던 첫 꼴은 문장이 토막 나, 학습 전 Qwen 이 「내일 부산 비 와?」에
치과 일정을 대답했다(틱 없는 채팅 꼴에서는 날씨 도구를 불렀다). 도구 결과도 그 시각 자리에 끼운다. 나쵸가 말을 여는 칸에서 사람 차례를 닫고(<|im_end|>) 대답 글을 쓴다 — 「지금 말할까」가 곧 「다음 토큰이 닫는 표시인가」다.
도구 부르기는 Qwen 본디 꼴(<tool_call>)로 옮긴다. 그래야 Qwen 이 원래 가진 도구 능력과 같은 길을 쓴다.
kind[i] 는 ids[i] 가 무엇인가다 — GIVEN(사람 말·도구 결과·머리표: 주어지는 것이라 손실 없음)·TEXT(대답 글)·OPEN(말 열기)·
WAIT(틱: 기다리기). 손실 무게는 학습(train_think.py)이 갈래마다 준다.
"""
import os
import re
import sys

import torch
from tokenizers import Tokenizer
from transformers import AutoTokenizer

# 허깅페이스 캐시 자리는 기계마다 다르다(B300 /data/cache…, DGX Spark 는 공유 저장소 아래 cache…)
HUB = os.environ.get("HF_HUB_DIR", "/data/cache/huggingface/hub").rstrip("/") + "/"
QWEN = HUB + "models--Qwen--Qwen3.5-35B-A3B/snapshots/2508b2437e382c605eb0fc52b83f5545960f6b4a"
DRAMA = HUB + "models--fishaudio--drama-3/snapshots/b2b5ee998034b2975720906c815e7fb0e9f007bd"
# 엔진은 글만 듣는 통화에서 생각 쪽을 4칸마다 돌린다
TICK = 4
# 글 채팅에서 안 쓰는 Qwen 토큰을 틱으로 쓴다 — 어휘를 늘리지 않으려고
TICK_TOKEN = "<|fim_pad|>"
GIVEN, TEXT, OPEN, WAIT = 0, 1, 2, 3
MAX_TOKENS = 3000
TOOLS = {
    "검색": ("search", "query", "바깥 정보를 찾는다(날씨, 장소, 시간, 가격 등)"),
    "일정": ("schedule", "query", "주인의 달력에서 일정을 찾는다"),
    "메모": ("memo", "text", "주인에게 전할 말이나 기억할 것을 적어 둔다"),
}

qwen = AutoTokenizer.from_pretrained(QWEN)
drama = Tokenizer.from_file(DRAMA + "/tokenizer.json")
tick_id = qwen.convert_tokens_to_ids(TICK_TOKEN)


def spec(korean: str) -> dict:
    name, arg, about = TOOLS[korean]
    return {"type": "function", "function": {"name": name, "description": about, "parameters": {
        "type": "object", "properties": {arg: {"type": "string"}}, "required": [arg]}}}


# 연기 지시(대괄호) — 나쵸 말 패스가 글자로 읽지 않고 말투로 받는 꼴. 낱말은 나쵸판에서 방향이 맞게 나온 것들이다(tag_probe.py).
# 「말투를 살려야 하면 붙인다」고만 하면 통화 LoRA 가 배운 담백한 말투에 눌려 스무 대답에 두 번뿐이었다 — 언제 무엇을 붙일지 짚어 준다
TAGS = ("사과할 때 [미안해하며 조심스럽게], 축하하거나 반가울 때 [밝고 신나게], 위로할 때 [차분하고 따뜻하게], "
        "조용히 말해 달라고 하면 [속삭이듯 작게], 안 된다고 잘라 말할 때 [단호하게]")


def system_text(old: str, tags: bool = False) -> tuple[str, list[str]]:
    """옛 프롬프트(영문 한 줄 + 역할·통화·아는 것·도구)에서 칸을 뽑아 Qwen 에게 줄 글로 — 도구는 채팅 틀이 따로 싣는다.
    tags 면 연기 지시를 쓰라는 줄을 얹는다(학습 줄에는 없던 줄이다 — 지시를 쓰는 건 Qwen 이 원래 하는 일에 맡긴다)."""
    name = re.search(r"speaker 0 is (\S+?),", old)
    owner = re.search(r"역할: (\S+) 님", old)
    line = re.search(r"지금 통화: (.*)", old)
    title = re.search(r"주인 호칭: (.*)", old)
    known = re.search(r"미리 아는 것:(.*?)(?:\n도구:|$)", old, flags=re.S)
    tools = re.search(r"도구: (.*)", old)
    rows = [f"너는 {owner.group(1) + ' 님' if owner else '주인'} 대신 전화를 받고 거는 AI 비서 {name.group(1) if name else '나쵸'}다. "
            "지금은 전화 통화 중이고, 네가 쓴 글은 그대로 목소리로 읽힌다.",
            "- 해요체로 한두 문장만 말한다. 목록·기호 없이 말로만.",
            "- 사람인 척하지 않고, 모르는 것은 지어내지 않는다. 필요한 것은 도구로 찾는다.",
            f"- 상대 말은 받아쓴 글로 들어온다. {TICK_TOKEN} 하나는 상대가 0.2초 동안 조용했다는 표시다. 상대가 말을 마쳤으면 대답하고, 아직 말하는 중이면 기다린다."]
    if tags:
        rows.append(f"- 대답 맨 앞에 연기 지시를 붙인다: {TAGS}. 그 밖의 평범한 대답에는 붙이지 않는다. "
                    "지시는 소리 내어 읽히지 않고 말투만 바꾼다.")
    if line:
        rows.append(f"지금 통화: {line.group(1).strip()}")
    if title:
        rows.append(f"주인 호칭: {title.group(1).strip()}")
    if known and known.group(1).strip() and known.group(1).strip() != "없음":
        rows.append("미리 아는 것:\n" + known.group(1).strip())
    names = [t.strip() for t in tools.group(1).split(",")] if tools and tools.group(1).strip() != "없음" else []
    return "\n".join(rows), [t for t in names if t in TOOLS]


def call_text(said: str, ask: str) -> str:
    """대기 멘트 + Qwen 본디 꼴 도구 부르기 — 채팅 틀이 그리는 글자 그대로."""
    korean, sep, arg = ask.partition(":")
    korean, arg = (korean.strip(), arg.strip()) if sep and korean.strip() in TOOLS else ("검색", ask.strip())
    name, key, _ = TOOLS[korean]
    msgs = [{"role": "user", "content": "x"},
            {"role": "assistant", "content": said, "tool_calls": [{"type": "function", "function": {"name": name, "arguments": {key: arg}}}]}]
    text = qwen.apply_chat_template(msgs, tools=[spec(korean)], tokenize=False)
    block = text[text.rindex("<|im_start|>assistant\n") + len("<|im_start|>assistant\n"): text.rindex("<|im_end|>")]
    # 채팅 틀은 지난 대답 앞에도 빈 생각 칸을 그린다 — 대답을 여는 머리가 이미 싣는 것이라 두 번 쓰게 된다
    return re.sub(r"^<think>\s*</think>\s*", "", block)


def result_text(result: str) -> str:
    msgs = [{"role": "user", "content": "x"},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "search", "arguments": {"query": "x"}}}]},
            {"role": "tool", "content": result}]
    text = qwen.apply_chat_template(msgs, tools=[spec("검색")], tokenize=False)
    return text[text.rindex("<tool_response>"): text.rindex("</tool_response>") + len("</tool_response>")]


def stream(s: dict) -> dict | None:
    system, tools = system_text(s["system"])
    events = []
    for f, ids in s["heard_events"]:
        events.append((int(f), 0, "heard", drama.decode(list(ids), skip_special_tokens=False).replace("<|speaker:1|>", " ")))
    for f, ids in s["inject_events"]:
        got = re.search(r"<result>(.*)</result>", drama.decode(list(ids), skip_special_tokens=False), flags=re.S)
        if got:
            events.append((int(f), 1, "result", got.group(1)))
    for f, ids in s["text_events"]:
        got = re.search(r"<\|speaker:0\|>\s*(.*?)<\|im_end\|>", drama.decode(list(ids), skip_special_tokens=False), flags=re.S)
        if got:
            events.append((int(f), 2, "say", got.group(1).strip()))
    if not any(e[2] == "say" for e in events):
        return None
    events.sort(key=lambda e: e[:2])
    frames = int(s["self"].shape[1])
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": "x"}]
    head = qwen.apply_chat_template(msgs, tools=[spec(t) for t in tools] or None, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    cut = head.rindex("<|im_start|>user\nx<|im_end|>\n")
    # 대답을 여는 머리(생각 칸 비움 포함)는 채팅 틀이 붙이는 그대로 — 엔진도 같은 글자를 넣는다
    opener = head[cut + len("<|im_start|>user\nx<|im_end|>\n"):]
    ids, kinds = [], []

    def put(text: str, kind: int) -> None:
        got = qwen(text, add_special_tokens=False)["input_ids"]
        ids.extend(got)
        kinds.extend([kind] * len(got))

    put(head[:cut] + "<|im_start|>user\n", GIVEN)
    k = 0
    for f in range(0, frames, TICK):
        spoke = False
        while k < len(events) and events[k][0] < f + TICK:
            _, _, kind, text = events[k]
            k += 1
            if kind == "heard":
                spoke = True
                put(text, GIVEN)
            elif kind == "result":
                put(result_text(text), GIVEN)
            else:
                asked = re.search(r"<ask>(.*?)</ask>", text, flags=re.S)
                said = re.sub(r"\s*<ask>.*?</ask>", "", text, flags=re.S).strip()
                put("<|im_end|>", OPEN)
                put("\n" + opener, GIVEN)
                put((call_text(said, asked.group(1)) if asked else said) + "<|im_end|>", TEXT)
                put("\n<|im_start|>user\n", GIVEN)
        if not spoke:
            ids.append(tick_id)
            kinds.append(WAIT)
    if len(ids) > MAX_TOKENS:
        return None
    return {"name": s["name"], "kind": s.get("kind", "train"), "ids": torch.tensor(ids, dtype=torch.int32), "what": torch.tensor(kinds, dtype=torch.uint8)}


if __name__ == "__main__":
    out, seen, long = [], set(), 0
    for part in sys.argv[2:]:
        for s in torch.load(part):
            if s["name"] in seen:
                continue
            seen.add(s["name"])
            row = stream(s)
            long += row is None
            if row:
                out.append(row)
        print(f"{part}: 누적 {len(out)}통화", flush=True)
    torch.save(out, sys.argv[1])
    n = sorted(len(r["ids"]) for r in out)
    print(f"{len(out)}통화 → {sys.argv[1]} · 토큰 중앙 {n[len(n) // 2]} · 가장 긴 {n[-1]} · 뺀 통화 {long}(나쵸 말이 없거나 {MAX_TOKENS}토큰 넘음)")
    r = out[0]
    print(qwen.decode(r["ids"][:900].tolist()).replace(TICK_TOKEN, "·"))
