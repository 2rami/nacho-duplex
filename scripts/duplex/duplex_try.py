"""폰에서 나쵸 전이중을 직접 써 보기 — 말을 녹음해 올리면 나쵸가 그 말을 듣고 끼어들기·대답한 통화 소리를 돌려준다.

    FISH_SPEECH=… FISH_DRAMA3_FP8_EXPERTS=1 python duplex_try.py CKPT NACHO RUN MIXGATE [--port 8799]

생각 패스는 바깥 받아쓰기 글을 받는 판(duplex-21)이라, 올린 소리를 Whisper large-v3 로 받아써 어절 끝 + 0.3초 칸에 넣는다(학습과 같은 자리) —
어절 끝은 Whisper 토큰 시각(return_token_timestamps)으로 잡는다.
실시간은 아직 아니다(GB10 에서 40초 통화에 2분) — 올린 말 하나가 통화 하나다. 말 뒤에 --tail 초 침묵을 붙여 나쵸가 대답할 틈을 둔다.
폰 브라우저는 http 에서 마이크를 못 연다 — 녹음 앱으로 녹음한 파일을 고르면 브라우저가 풀어(decodeAudioData) wav 로 올린다.
주소에 무작위 표(token)를 넣어 같은 망의 다른 사람이 우연히 열지 않게 한다.
"""
import argparse
import io
import re
import secrets
import sys
import threading
import time
import uuid
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("ckpt"), p.add_argument("nacho"), p.add_argument("run"), p.add_argument("mixgate")
p.add_argument("--port", type=int, default=8799)
p.add_argument("--whisper", default="openai/whisper-large-v3", help="받아쓰기 모델(이름이나 받아 둔 폴더)")
p.add_argument("--tail", type=float, default=10.0)
p.add_argument("--max-seconds", type=float, default=30.0)
p.add_argument("--out", default=str(Path.home() / "duplex-test/try"))
a = p.parse_args()

sys.path.insert(0, str(Path(__file__).parent))
sys.argv = ["duplex_listen.py", a.ckpt, a.nacho, a.run, a.out, "-", "--start-sample", "--think-extra", a.mixgate]
import duplex_listen as L  # noqa: E402  (무게를 올린다)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import soxr  # noqa: E402
import torch  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse  # noqa: E402
from transformers import WhisperForConditionalGeneration, WhisperProcessor  # noqa: E402

from build_duplex import heard_events  # noqa: E402

# transformers 의 받아쓰기 pipeline 은 날 소리를 줘도 torchcodec(ffmpeg)을 찾는데 DGX Spark 엔 ffmpeg 가 없다 — 모델을 바로 부른다
proc = WhisperProcessor.from_pretrained(a.whisper)
whisper = WhisperForConditionalGeneration.from_pretrained(a.whisper, dtype=torch.float16).to("cuda").eval()


@torch.inference_mode()
def transcribe(x16: np.ndarray) -> tuple[str, list[dict]]:
    """16kHz 소리 → (글, 어절마다 {w, start, end}). 어절 끝은 그 어절 마지막 토큰이 나온 시각(Whisper 의 토큰 시각)."""
    feats = proc(x16, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float16)
    out = whisper.generate(feats, language="ko", task="transcribe", return_token_timestamps=True, return_dict_in_generate=True)
    get = out.__getitem__ if isinstance(out, dict) else lambda k: getattr(out, k)
    ids, ts = get("sequences")[0].tolist(), get("token_timestamps")[0].tolist()
    special = set(proc.tokenizer.all_special_ids)
    # 한글 한 글자가 바이트 토큰 여럿으로 쪼개지기도 해 토큰마다 풀면 깨진다 — 어절(Ġ 로 시작하는 토큰)마다 토큰을 모아 한꺼번에 푼다
    groups: list[tuple[list[int], float, float]] = []
    for i, t, piece in zip(ids, ts, proc.tokenizer.convert_ids_to_tokens(ids)):
        if i in special:
            continue
        if not groups or piece.startswith("Ġ"):
            groups.append(([i], t, t))
        else:
            groups[-1] = (groups[-1][0] + [i], groups[-1][1], t)
    words = [{"w": proc.tokenizer.decode(g).strip(), "start": s0, "end": s1, "spoken": True} for g, s0, s1 in groups]
    return proc.tokenizer.decode(ids, skip_special_tokens=True).strip(), [w for w in words if w["w"]]
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
TOKEN = secrets.token_hex(6)
lock = threading.Lock()
app = FastAPI()

PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>나쵸 전이중 시험</title><style>
body{font-family:-apple-system,system-ui,sans-serif;margin:0;padding:24px 20px;background:#f6f4ef;color:#1d1d1b;max-width:560px}
h1{font-size:22px;margin:0 0 6px}p{line-height:1.55;margin:8px 0}.muted{color:#6b6860;font-size:14px}
label.btn{display:block;text-align:center;background:#1d1d1b;color:#fff;border-radius:14px;padding:18px;font-size:18px;margin:20px 0}
input{display:none}.box{background:#fff;border-radius:14px;padding:14px 16px;margin:12px 0}.k{font-size:13px;color:#6b6860;margin-bottom:4px}
audio{width:100%;margin-top:8px}</style></head><body>
<h1>나쵸 전이중 시험</h1>
<p class="muted">나쵸에게 할 말을 30초 안쪽으로 녹음해서 올리면, 나쵸가 듣고 대답한 통화 소리가 1~2분 뒤에 나와요. 말하는 도중에 나쵸가 끼어들면 하던 말을 멈춰요.</p>
<label class="btn">녹음해서 올리기<input id="f" type="file" accept="audio/*" capture></label>
<div id="s" class="muted"></div><div id="r"></div>
<script>
const s=document.getElementById('s'),r=document.getElementById('r');
function wav(x,rate){const b=new ArrayBuffer(44+x.length*2),v=new DataView(b);const w=(o,t)=>{for(let i=0;i<t.length;i++)v.setUint8(o+i,t.charCodeAt(i))};
w(0,'RIFF');v.setUint32(4,36+x.length*2,true);w(8,'WAVE');w(12,'fmt ');v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,1,true);
v.setUint32(24,rate,true);v.setUint32(28,rate*2,true);v.setUint16(32,2,true);v.setUint16(34,16,true);w(36,'data');v.setUint32(40,x.length*2,true);
for(let i=0;i<x.length;i++){const c=Math.max(-1,Math.min(1,x[i]));v.setInt16(44+i*2,c<0?c*32768:c*32767,true)}return new Blob([b],{type:'audio/wav'})}
document.getElementById('f').onchange=async e=>{const file=e.target.files[0];if(!file)return;s.textContent='소리를 푸는 중…';
try{const ctx=new (window.AudioContext||window.webkitAudioContext)();const ab=await ctx.decodeAudioData(await file.arrayBuffer());
const rate=44100,off=new OfflineAudioContext(1,Math.ceil(ab.duration*rate),rate),src=off.createBufferSource();src.buffer=ab;src.connect(off.destination);src.start();
const pcm=(await off.startRendering()).getChannelData(0);s.textContent='나쵸가 듣고 대답하는 중… (1~2분)';const t0=Date.now();
const res=await fetch('talk',{method:'POST',headers:{'Content-Type':'audio/wav'},body:wav(pcm,rate)});const j=await res.json();
if(!res.ok)throw new Error(j.error||res.status);s.textContent=`${Math.round((Date.now()-t0)/1000)}초 걸렸어요`;
r.innerHTML=`<div class="box"><div class="k">나쵸가 들은 말</div>${j.heard||'(못 알아들음)'}</div>`+
`<div class="box"><div class="k">나쵸가 한 말</div>${(j.said.length?j.said:['(대답 없음)']).join('<br>')}</div>`+
`<div class="box"><div class="k">통화 소리 (내 말 + 나쵸)</div><audio controls src="${j.audio}"></audio></div>`+r.innerHTML;
}catch(err){s.textContent='안 됐어요: '+err.message}e.target.value=''};
</script></body></html>"""


def said_of(text: list[tuple[int, int]]) -> list[str]:
    """속말 글 토큰(칸, 토큰)을 덩이마다 묶어 여는 틀·닫는 틀과 도구 부름을 뺀 말로."""
    groups: dict[int, list[int]] = {}
    for k, t in text:
        groups.setdefault(k, []).append(t)
    out = []
    for k in sorted(groups):
        ids = groups[k][len(L.OPEN): len(groups[k]) - len(L.CLOSE)]
        said = re.sub(r"<ask>.*?(</ask>|$)", "", L.tok.decode(ids), flags=re.S).strip()
        if said:
            out.append(f"{k / L.FPS:.1f}초 · {said}")
    return out


@app.get(f"/t/{TOKEN}/")
def page():
    return HTMLResponse(PAGE)


@app.get(f"/t/{TOKEN}/a/{{name}}")
def audio(name: str):
    path = OUT / Path(name).name
    return FileResponse(path, media_type="audio/wav") if path.exists() else JSONResponse({"error": "없음"}, 404)


@app.post(f"/t/{TOKEN}/talk")
async def talk(req: Request):
    body = await req.body()
    if not lock.acquire(blocking=False):
        return JSONResponse({"error": "앞 말을 듣는 중이에요. 조금 뒤에 다시 올려 주세요"}, 429)
    try:
        x, sr = sf.read(io.BytesIO(body), dtype="float32", always_2d=True)
        x = x.mean(1)[: int(a.max_seconds * sr)]
        x16 = soxr.resample(x, sr, 16000)
        heard_text, words = transcribe(x16)
        heard = {}
        for f, ids in heard_events(L.tok, [{"spk": "user", "words": words}], L.FPS):
            heard.setdefault(f, []).extend(ids)
        user = np.concatenate((soxr.resample(x, sr, L.SR).astype(np.float32), np.zeros(int(a.tail * L.SR), np.float32)))
        torch.manual_seed(int(time.time()))
        t0 = time.time()
        nacho, text, _, cuts, _ = L.converse(user, heard, [], False)
        m = min(len(user), len(nacho))
        mix = soxr.resample(0.8 * user[:m] + nacho[:m], L.SR, 22050)
        name = f"{uuid.uuid4().hex[:10]}.wav"
        sf.write(OUT / name, np.clip(mix, -1, 1), 22050, subtype="PCM_16")
        print(f"들음 {heard_text!r} · 말 {said_of(text)} · 멈춤 {len(cuts)} · {time.time() - t0:.0f}초", flush=True)
        return {"heard": heard_text, "said": said_of(text), "audio": f"a/{name}", "gen_seconds": round(time.time() - t0)}
    except Exception as e:  # 폰 화면에 까닭을 보여 준다
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, 500)
    finally:
        lock.release()


print(f"TRY-READY http://127.0.0.1:{a.port}/t/{TOKEN}/", flush=True)
uvicorn.run(app, host="0.0.0.0", port=a.port, log_level="warning")
