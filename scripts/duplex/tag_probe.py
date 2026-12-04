"""연기 지시(대괄호)가 나쵸 목소리의 억양을 실제로 바꾸나 — 같은 문장을 지시만 바꿔 읽혀 길이·높낮이·크기를 견준다.

    FISH_SPEECH=… FASTPATH_DIR=… python tag_probe.py CKPT NACHO RUN MIXGATE --to private/tags-1

2단계에서 「대화 흐름에 맞는 억양」을 가르치려면 그런 소리 본보기가 있어야 한다. 가진 나쵸 소리는 글만 보고 만든 것이라, 지시를 넣어
구운 소리를 본보기로 쓸 수 있는지부터 본다. 같은 문장·같은 지시도 뽑을 때마다 달라지니(씨앗 차이), 지시가 만든 차이가 그보다
큰지를 본다 — 「지시 없음」과의 차이를 같은 지시끼리의 흩어짐으로 나눈 값이 2를 넘으면 먹힌 것으로 친다.
지시를 글자로 읽어 버리면 길이가 지시 글자 수만큼 늘어난다 — 길이가 크게 는 지시는 그쪽을 의심한다(귀로 확인: tags.wav).
잰 것(나쵸판 nacho-v2b, 문장 5 × 뽑기 3): 방향은 맞지만(밝게 높이 +17Hz, 속삭임 −18Hz·−2dB, 단호 +15Hz·+1.2dB) 어느 지시도
뽑기마다의 흩어짐의 2배를 못 넘었고(1.0~1.6배), 지시를 붙인 90번 가운데 적어도 4번은 소리가 끝없이 이어졌다(지시 없음은 0번).
--history 는 지시 대신 앞 대화를 준다: 상대(화자 1)가 화내며·기뻐하며·힘없이 한 말을 drama-3 본디의 이력 꼴(앞 차례의 글 + 소리)로
말 패스 앞에 놓고 같은 대답을 읽힌다 — 말하기 쪽이 대화 흐름을 스스로 읽는지 본다(읽는다면 생각 쪽 상태를 건넬 다리가 없어도 된다).
"""
import argparse
import json
import re
import sys
from pathlib import Path

mine = argparse.ArgumentParser()
mine.add_argument("--to", required=True)
mine.add_argument("--draws", type=int, default=3)
mine.add_argument("--history", action="store_true")
my, rest = mine.parse_known_args()
sys.argv = [sys.argv[0]] + rest
sys.path.insert(0, str(Path(__file__).parent))
import duplex_rt as R  # noqa: E402  (나쵸판을 올린다 — 남은 인자는 엔진 것)
import librosa  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

L = R.L
out = Path(my.to)
out.mkdir(parents=True, exist_ok=True)
R.make_fast()
torch.set_grad_enabled(False)
# 말 패스는 엔진이 짓는 차례 그대로 쓴다 — 기억(Caches)을 graph 를 잡기 전에 쥐면 graph 가 다른 기억을 읽어 GPU 가 죽었다
talker = R.Engine().talker

TAGS = {"없음": "", "밝게": "[밝고 신나게]", "미안": "[미안해하며 조심스럽게]", "속삭임": "[속삭이듯 작게]", "단호": "[화가 나서 단호하게]",
        "천천히": "[천천히 또박또박]", "웃음": "[웃으며]"}
BEFORE = {"없음": "", "평범": "응, 그래. 그것 좀 알려 줘.", "화남": "야, 왜 자꾸 틀려? 진짜 짜증 나게 하네!", "기쁨": "와, 진짜 고마워! 덕분에 살았어, 최고야!",
          "힘없음": "하, 오늘 너무 힘들었어. 그냥 다 그만두고 싶다.", "급함": "빨리빨리, 나 지금 급하단 말이야! 시간 없어!"}
LINES = ["네, 알겠어요. 바로 확인해 볼게요.", "죄송해요, 그 부분은 제가 잘못 들었어요.", "내일 부산은 맑고 비는 안 온대요.",
         "오늘 오후 다섯 시에 주간 회의가 있어요.", "그건 제가 대신 정할 수 없어요."]


def speak(text: str, history: list[tuple[str, torch.Tensor]] | None = None) -> tuple[np.ndarray, torch.Tensor]:
    """글을 읽힌 소리와 그 코드 [코드북, 칸]. history 는 앞 차례들(글, 코드)"""
    codes = [row[0, 1:] for row in talker.aloud(text, history or ())[1]]
    return R.audio_of(codes), torch.stack(codes).T.clamp(max=R.cfg.audio_decoder.vocab_size - 1)


def measure(x: np.ndarray) -> dict:
    f0, voiced, _ = librosa.pyin(x, fmin=80, fmax=500, sr=L.SR, frame_length=2048)
    f0 = f0[voiced & ~np.isnan(f0)]
    rms = librosa.feature.rms(y=x, frame_length=2048, hop_length=512)[0]
    loud = rms[rms > 0.1 * rms.max()]
    return {"길이": len(x) / L.SR, "높이": float(np.median(f0)) if len(f0) else 0.0,
            "높이 흔들림": float(np.std(12 * np.log2(f0 / np.median(f0)))) if len(f0) else 0.0, "크기": float(20 * np.log10(loud.mean() + 1e-9))}


torch.manual_seed(0)
gap, listen = np.zeros(int(0.5 * L.SR), np.float32), []
before: dict[str, list] = {}
if my.history:
    TAGS = BEFORE
    for name, said in BEFORE.items():
        if said:
            # 상대 말의 소리는 말 패스가 화자 1 로 읽은 것 — 감정은 글과 그 소리에 실린다
            x, codes = speak(R.SPEAKER["user"] + said)
            before[name] = [(R.SPEAKER["user"] + said, codes)]
            listen += [x, gap]
got: dict[str, list[list[dict]]] = {t: [] for t in TAGS}
for li, line in enumerate(LINES):
    for name, tag in TAGS.items():
        draws = []
        for d in range(my.draws):
            x, _ = speak(line, before.get(name)) if my.history else speak(f"{tag} {line}".strip())
            draws.append(measure(x))
            if li < 2 and d == 0:
                listen += [x, gap]
        got[name].append(draws)
        print(line[:14], name, {k: round(float(np.mean([m[k] for m in draws])), 2) for k in draws[0]}, flush=True)
sf.write(out / "tags.wav", np.concatenate(listen), L.SR)

# 끝없이 이어진 뽑기(15초 넘음 — 문장은 3초쯤이다)는 따로 세고 견줌에서 뺀다. 넣으면 길이 평균과 흩어짐을 혼자 끌고 간다
RUNAWAY = 15.0
sane = lambda draws: [m for m in draws if m["길이"] <= RUNAWAY] or draws  # noqa: E731
table = {}
for name in TAGS:
    row = {"끝없이 이어짐": sum(m["길이"] > RUNAWAY for draws in got[name] for m in draws)}
    for key in ("길이", "높이", "높이 흔들림", "크기"):
        # 문장마다: 이 조건의 평균 − 「없음」의 평균, 그리고 같은 조건 안에서 뽑기마다 흩어진 폭
        diff = [np.mean([m[key] for m in sane(got[name][i])]) - np.mean([m[key] for m in sane(got["없음"][i])]) for i in range(len(LINES))]
        noise = np.mean([np.std([m[key] for m in sane(draws)]) for draws in got[name] + got["없음"]])
        row[key] = {"차이": round(float(np.mean(diff)), 3), "흩어짐": round(float(noise), 3), "배": round(float(abs(np.mean(diff)) / (noise + 1e-9)), 2)}
    table[name] = row
    print(name, row, flush=True)
syllables = [len(re.findall(r"[가-힣]", s)) for s in LINES]
(out / "result.json").write_text(json.dumps({"표": table, "문장": LINES, "지시": TAGS, "음절": syllables, "뽑기": my.draws}, ensure_ascii=False, indent=1))
print("TAGS-DONE", out, flush=True)
