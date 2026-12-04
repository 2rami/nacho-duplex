"""읽힌 소리를 귀에 들려주고 말투를 잰다 — 사람이 듣는 대신 판끼리·연기 지시끼리 견줄 때 쓴다.

    EAR=~/ear-train HF_HUB_OFFLINE=1 python tone_ear.py listen STEM …     (귀가 있는 DGX Spark 의 ear-train venv 에서)
    python tone_ear.py tags =STEM "밝고 신나게=STEM" …                    (이름 = 그 소리를 읽힌 연기 지시, 지시 없이 읽힌 것은 빈 이름)
    python tone_ear.py fit HEAD.pt =STEM "밝고 신나게=STEM" …
    python tone_ear.py judge HEAD.pt STEM …

STEM 은 talk_prune.py --read 가 남긴 keep-….wav / .json 의 앞 이름, 또는 엔진이 남긴 통화(private/rt/live/시각 — 나쵸 대답마다 자른다). 귀는 EarOne(얼린 Qwen3-ASR-0.6B 에 작은 머리를 얹은 것, ear-model)이다.
listen: 문장마다 받아쓴 글·낱말 확률, 소리 인코더 특징, 사람 목소리로 배운 머리(기분·연기 감정·말 끝), 음향 지표를 STEM.ear.pt 에 남긴다.
tags: 같은 문장을 지시만 바꿔 읽힌 것끼리 견준다 — 지시가 말투를 실제로 바꾸는지를 세 가지로 본다.
  ① 음향 지표의 짝 차이(지시 − 첫 조건): 같은 문장끼리라 낱말 영향이 없다. 차이 평균 ÷ 차이 흩어짐(괄호 안)이 0.5 를 넘으면 뚜렷한 것으로 친다.
     끝 칸 「가려 듣기」는 처음 보는 문장에서 첫 조건과 그 조건을 귀 특징만으로 가른 정확도(찍으면 0.50) — 지시 하나가 얼마나 들리는지의 한 숫자.
  ② 사람이 연기한 감정으로 배운 머리(KETI 263)가 어떻게 듣나 — 우리 소리로 배운 적 없는 잣대다.
  ③ 처음 보는 문장에서 「어느 지시로 읽혔나」를 귀 특징만으로 맞히나(문장을 다섯 묶음으로 나눠 번갈아 시험). 찍으면 1/조건 수.
끝없이 이어졌거나 크게 틀리게 읽힌 문장(받아쓴 글의 글자 오류율 0.3 초과)은 견줄 때 뺀다 — 말투가 아니라 고장을 재게 된다.
fit/judge: ③의 머리를 남겨 두고 다른 소리(통화 대답)에 댄다 — 엔진이 붙인 지시와 들리는 말투가 맞는지 본다(맞으면 줄 앞에 ○).
"""
import json
import os
import re
import sys

import numpy as np
import soundfile as sf
import torch

from textnorm import TAG, cer

SR, HOP, WIN = 16000, 160, 400
PITCH, LOW, HIGH = 1024, SR // 600, SR // 100
FLOOR = 30.0  # 가장 큰 칸보다 이만큼(dB) 넘게 작은 칸은 쉼으로 본다 — 속삭임은 통째로 작아 절대 문턱을 못 쓴다
BROKEN = 0.3
NONE = "없음"
MEASURES = [("speech", "말한 시간", "%"), ("level", "세기", "dB"), ("pitch", "높이", "반음"), ("range", "높이 폭", "반음"),
            ("voiced", "울림 몫", ""), ("air", "숨소리", "dB"), ("pause", "가장 긴 쉼", "초")]


def frames_of(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """10ms 칸마다 세기(dB) · 높이(100Hz 기준 반음, 울림이 없으면 nan) · 4kHz 위에 실린 몫"""
    db = loudness(x)
    # 높이는 64ms 칸의 자기상관에서 가장 센 주기(100~600Hz)로 잰다. librosa 의 pyin·yin 은 DGX Spark(arm64 numba)에서 세그폴트로 죽는다.
    # 창의 자기상관으로 나눠야 긴 주기가 눌리지 않는다(Boersma). 반 주기 아래로 떨어지는 것을 막으려 가장 센 값의 0.9 를 넘는 첫 주기를 고른다
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (PITCH // 2 - WIN // 2, PITCH)), PITCH)[::HOP][: len(db)]
    window = np.hanning(PITCH)
    power = np.abs(np.fft.rfft((frames - frames.mean(1, keepdims=True)) * window, 2 * PITCH)) ** 2
    own = np.fft.irfft(np.abs(np.fft.rfft(window, 2 * PITCH)) ** 2)[:HIGH]
    alike = np.fft.irfft(power)[:, :HIGH]
    alike = (alike / (alike[:, :1] + 1e-12) / (own / own[0]))[:, LOW:]
    first = (alike >= 0.9 * alike.max(1, keepdims=True)).argmax(1)
    span = first[:, None] + np.arange(4)
    lag = first + np.take_along_axis(alike, np.minimum(span, alike.shape[1] - 1), 1).argmax(1)
    tone = np.where(alike.max(1) > 0.5, 12 * np.log2(SR / (lag + LOW) / 100), np.nan)
    return db, tone, power[:, PITCH // 2:].sum(1) / (power.sum(1) + 1e-12)


def measure(x: np.ndarray) -> dict:
    db, tone, air = frames_of(x)
    loud = db > db.max() - FLOOR
    tone = tone[loud & ~np.isnan(tone)]
    gaps = np.diff(np.flatnonzero(loud)) - 1
    return {"secs": len(x) / SR, "speech": float(loud.sum() * HOP / SR),
            "level": float(10 * np.log10(np.mean(10 ** (db[loud] / 10)))),
            "pitch": float(np.median(tone)) if len(tone) >= 5 else float("nan"),
            "range": float(np.percentile(tone, 90) - np.percentile(tone, 10)) if len(tone) >= 5 else float("nan"),
            "voiced": float(len(tone) / loud.sum()),
            # 속삭임은 성대 울림이 빠지고 숨소리가 남아 4kHz 위 몫이 오른다
            "air": float(10 * np.log10(np.mean(air[loud]))),
            "pause": float(gaps.max() * HOP / SR) if len(gaps) else 0.0}


def loudness(x: np.ndarray) -> np.ndarray:
    return 10 * np.log10((np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP] ** 2).mean(1) + 1e-12)


def clips_of(stem: str) -> list[tuple[str, str, np.ndarray]]:
    """(글, 연기 지시, 16kHz 소리) — 읽기 결과면 문장마다, 통화 기록이면 나쵸 채널에서 대답마다"""
    import librosa

    log, info = json.load(open(stem + ".json")), sf.info(stem + ".wav")

    def clip(start, end, channel=None):
        x, _ = sf.read(stem + ".wav", start=round(start * info.samplerate), stop=round(end * info.samplerate), dtype="float32")
        return librosa.resample(x if channel is None else x[:, channel], orig_sr=info.samplerate, target_sr=SR)

    if isinstance(log, list):
        return [(cut["text"], "", clip(cut["start"], cut["end"])) for cut in log]
    opens = [t for t, kind, _ in log["events"] if kind.startswith("열기")] + [info.duration]
    out = []
    for start, end in zip(opens, opens[1:]):
        said = [what for t, kind, what in log["events"] if kind == "말" and start <= t < end]
        if said:
            tag = re.match(r"\s*\[([^\]]+)\]", said[0])
            x = clip(start, end, 1)
            db = loudness(x)
            spoken = np.flatnonzero(db > db.max() - FLOOR)
            out.append((" ".join(TAG.sub("", line).strip() for line in said), tag.group(1) if tag else "",
                        x[max(0, spoken[0] * HOP - SR // 10): spoken[-1] * HOP + WIN + SR // 10]))
    return out


def listen(stems: list[str]):
    sys.path.insert(0, os.path.expanduser(os.environ.get("EAR", "~/ear-train")))
    import earone

    ear = earone.EarOne(heads=os.path.expanduser(os.environ.get("EARONE_HEADS", "~/ear-data/earone/heads.pt")))
    for stem in stems:
        rows, feats = [], []
        for text, tag, x in clips_of(stem):
            heard, feat, text_feat = ear.listen(x)
            judged = {k: v[0].cpu().tolist() for k, v in ear.judge(feat[None], text_feat[None]).items()}
            probs = [p for _, p in ear.words] or [0.0]
            rows.append({"text": text, "tag": tag, "heard": heard, "cer": cer(text, heard), "sure": float(np.mean(probs)),
                         "emo": judged["emo"], "mood": judged["mood"], "end": judged["eot"], **measure(x)})
            feats.append(feat.half().cpu())
        torch.save({"rows": rows, "feats": torch.stack(feats), "emos": earone.EMOS, "moods": [earone.MOOD_KO[m] for m in earone.MOODS]},
                   stem + ".ear.pt")
        good = [r for r in rows if r["cer"] <= BROKEN]
        print(f"{stem.rsplit('/', 1)[-1]}: 문장 {len(rows)} · 글자 오류율 {np.mean([r['cer'] for r in rows]):.3f} · "
              f"크게 틀린 문장 {len(rows) - len(good)} · 귀 자신감 {np.mean([r['sure'] for r in good]):.3f}", flush=True)


def load(pairs: list[str]):
    names, blobs = zip(*[(p.split("=", 1)[0], torch.load(p.split("=", 1)[1] + ".ear.pt")) for p in pairs])
    return [name or NONE for name in names], list(blobs)


def probe():
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), PCA(48, random_state=0), LogisticRegression(C=1.0, max_iter=3000))


def stacked(blobs):
    """멀쩡히 읽힌 문장의 귀 특징 · 조건 번호 · 문장 번호"""
    x, y, g = [], [], []
    for k, blob in enumerate(blobs):
        keep = [i for i, r in enumerate(blob["rows"]) if r["cer"] <= BROKEN]
        x.append(blob["feats"][keep].float().numpy())
        y += [k] * len(keep)
        g += keep
    return np.concatenate(x), np.array(y), np.array(g)


def tags(pairs: list[str]):
    from sklearn.model_selection import GroupKFold, cross_val_predict

    names, blobs = load(pairs)
    base = blobs[0]["rows"]
    print("① 음향 지표 — 첫 줄은 값, 나머지는 같은 문장끼리의 차이(차이 ÷ 차이의 흩어짐)")
    print(f"{'':10}{'문장':>5}" + "".join(f"{label:>16}" for _, label, _ in MEASURES) + f"{'귀 자신감':>12}{'가려 듣기':>10}")
    for name, blob in zip(names, blobs):
        both = [(a, b) for a, b in zip(base, blob["rows"]) if a["cer"] <= BROKEN and b["cer"] <= BROKEN]
        cells = []
        for key, _, unit in MEASURES + [("sure", "", "")]:
            a, b = np.array([p[0][key] for p in both]), np.array([p[1][key] for p in both])
            if blob["rows"] is base:
                cells.append(f"{np.nanmean(b):.2f}{unit if unit != '%' else '초'}")
                continue
            diff = 100 * np.log(b / a) if unit == "%" else b - a
            diff = diff[np.isfinite(diff)]
            cells.append(f"{diff.mean():+.2f}{unit}({diff.mean() / (diff.std() + 1e-9):+.1f})")
        told = ""
        if blob["rows"] is not base:
            x, y, g = stacked([blobs[0], blob])
            told = f"{np.mean(cross_val_predict(probe(), x, y, groups=g, cv=GroupKFold(5)) == y):.2f}"
        print(f"{name:10}{len(both):>5}" + "".join(f"{c:>16}" for c in cells[:-1]) + f"{cells[-1]:>12}{told:>10}")
    for title, key, labels in (("② 사람 연기로 배운 감정 머리", "emo", blobs[0]["emos"]), ("   통화 기분 머리(옴니가 선생)", "mood", blobs[0]["moods"])):
        print(f"{title} — 평균 확률")
        print(f"{'':10}" + "".join(f"{label:>8}" for label in labels))
        for name, blob in zip(names, blobs):
            p = np.mean([r[key] for r in blob["rows"] if r["cer"] <= BROKEN], 0)
            print(f"{name:10}" + "".join(f"{v:>8.2f}" for v in p))
    x, y, g = stacked(blobs)
    guess = cross_val_predict(probe(), x, y, groups=g, cv=GroupKFold(5))
    print(f"③ 처음 보는 문장에서 조건 맞히기 — 정확도 {np.mean(guess == y):.3f} (찍으면 {1 / len(names):.3f}) · 줄은 실제, 칸은 귀가 고른 것")
    print(f"{'':10}" + "".join(f"{name:>9}" for name in names))
    for k, name in enumerate(names):
        print(f"{name:10}" + "".join(f"{np.sum((y == k) & (guess == j)):>9}" for j in range(len(names))))


def fit(out: str, pairs: list[str]):
    names, blobs = load(pairs)
    x, y, _ = stacked(blobs)
    scale, pca, logit = probe().fit(x, y).steps
    scale, pca, logit = scale[1], pca[1], logit[1]
    # 표준화·PCA·회귀가 통째로 선형이라 w·x+b 한 번으로 접는다 — 쓰는 쪽에 sklearn 이 필요 없다
    w = (pca.components_.T @ logit.coef_.T) / scale.scale_[:, None]
    b = logit.intercept_ - (scale.mean_ / scale.scale_ + pca.mean_) @ pca.components_.T @ logit.coef_.T
    torch.save({"names": names, "w": torch.tensor(w, dtype=torch.float32), "b": torch.tensor(b, dtype=torch.float32)}, out)
    print(f"{out}: {' · '.join(names)} — 문장 {len(y)}")


def judge(head: str, stems: list[str]):
    head = torch.load(head)
    for stem in stems:
        blob = torch.load(stem + ".ear.pt")
        p = (blob["feats"].float() @ head["w"] + head["b"]).softmax(-1)
        heard = [head["names"][int(q.argmax())] for q in p]
        right = [(row["tag"] or NONE) == name for row, name in zip(blob["rows"], heard)]
        print(f"{stem.rsplit('/', 1)[-1]}: 대답 {len(right)} · 붙인 지시대로 들린 것 {sum(right)}")
        for row, q, name, ok in zip(blob["rows"], p, heard, right):
            emo = blob["emos"][int(np.argmax(row["emo"]))]
            print(f"  {'○' if ok else '×'} 지시 {row['tag'] or NONE} → 들린 말투 {name} {float(q.max()):.2f} · {emo} · {row['speech']:.1f}초 {row['level']:.0f}dB "
                  f"높이 {row['pitch']:.1f} · 글자 오류율 {row['cer']:.2f} · {row['text']}")


if __name__ == "__main__":
    mode, rest = sys.argv[1], sys.argv[2:]
    if mode == "listen":
        listen(rest)
    elif mode == "tags":
        tags(rest)
    elif mode == "fit":
        fit(rest[0], rest[1:])
    else:
        judge(rest[0], rest[1:])
