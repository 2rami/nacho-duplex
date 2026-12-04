"""모델 안 귀가 TTS 가 아닌 실제 사람 목소리도 알아듣나 — 한국어 말소리 시험 벌(FLEURS ko test, zeroth-korean test)을 받아적게 한다.

    python ear_eval.py prep OUT_DIR                     # 시험 벌을 16kHz wav + manifest.jsonl 로 (그다음 ear_features.py OUT_DIR/wav OUT_DIR/feat)
    python ear_eval.py run CKPT NACHO RUN OUT_DIR --think-extra … [--n 200]

학습 재료의 사람 말은 전부 drama-3 로 구운 목소리라, 실제 통화 목소리를 알아들을지는 따로 재야 한다.
문장마다 [앞머리][귀 토큰 전부][<|speaker:1|>] 뒤에 글을 뽑는다(숨 덩이 판이 덩이를 다 듣고 적는 꼴) — 끝은 다음 칸(소리) 몫이 이길 때.
"""
import argparse
import io
import json
import os
import sys
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["prep", "run"])
p.add_argument("rest", nargs="+")
p.add_argument("--think-extra", nargs="*", default=[])
p.add_argument("--n", type=int, default=200, help="벌마다 문장 수")
args = p.parse_args()
HUB = Path("/data/cache/huggingface/hub")
SYSTEM = "<|im_start|>system\nfull-duplex phone call. speaker 0 is 나쵸, the assistant.<|im_end|>\n<|im_start|>assistant\n<|voice|>"


def prep(out: Path) -> None:
    (out / "wav").mkdir(parents=True, exist_ok=True)
    rows = []
    fl = next((HUB / "datasets--google--fleurs/snapshots").glob("*/data/ko_kr"))
    texts = {}
    for line in (fl / "test.tsv").read_text().splitlines():
        cols = line.split("\t")
        texts[cols[1]] = cols[2]
    with tarfile.open(fl / "audio/test.tar.gz") as tar:
        for m in tar:
            name = Path(m.name).name
            if m.isfile() and name in texts and sum(r["set"] == "fleurs" for r in rows) < args.n:
                x, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32")
                stem = f"fleurs-{Path(name).stem}"
                sf.write(out / "wav" / f"{stem}.wav", soxr.resample(x, sr, 16000), 16000, subtype="PCM_16")
                rows.append({"name": stem, "set": "fleurs", "text": texts[name]})
    import pyarrow.parquet as pq

    zp = next((HUB / "datasets--Bingsu--zeroth-korean/snapshots").glob("*/data/test-*.parquet"))
    table = pq.read_table(zp).to_pylist()
    for i, r in enumerate(table[: args.n]):
        x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        stem = f"zeroth-{i:04d}"
        sf.write(out / "wav" / f"{stem}.wav", soxr.resample(x, sr, 16000), 16000, subtype="PCM_16")
        rows.append({"name": stem, "set": "zeroth", "text": r["text"]})
    (out / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print("문장", len(rows), {s: sum(r["set"] == s for r in rows) for s in ("fleurs", "zeroth")}, flush=True)


def run(ckpt: str, nacho: str, run_dir: str, out: Path) -> None:
    import torch
    import torch.nn.functional as F

    os.environ.setdefault("FISH_DRAMA3_FP8_EXPERTS", "1")
    sys.path.insert(0, os.environ.get("FISH_SPEECH", "/workspace/drama3-lab/fish-speech"))
    from safetensors.torch import load_file
    from fish_speech.models.text2semantic.fish_omni.backbone import backbone_name
    from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel

    sys.path.insert(0, str(Path(__file__).parent))
    from hearing import Hearing
    from textnorm import cer

    model = FishOmniModel.from_pretrained(ckpt, devices=["cuda"], tower_device="cuda", dtype=torch.bfloat16)
    model.requires_grad_(False)
    backbone, tower, cfg, tok = model.backbone, model.audio_decoder, model.config, model.tokenizer
    params = dict(backbone.named_parameters())
    with torch.no_grad():
        for path in [nacho, *args.think_extra, Path(run_dir) / "merged.safetensors"]:
            for key, value in load_file(str(path)).items():
                if not key.startswith("audio_decoder"):
                    q = params[backbone_name(key)]
                    q.copy_(value.to(q.device, q.dtype))
    ad = {k: v.cuda().float() for k, v in load_file(str(Path(run_dir) / "adapters.safetensors")).items()}
    S, SP1 = cfg.semantic_start_token_id, tok.token_to_id("<|speaker:1|>")
    TURN_ID = tok.encode("<|im_end|>\n").ids[0]
    picker = Hearing(tok, S, SP1, TURN_ID, margin=0.0, phrase=True)
    prefix = tok.encode(SYSTEM).ids

    def embed_ids(ids):
        rows = torch.zeros((len(ids), 1 + cfg.audio_decoder.num_codebooks), dtype=torch.long, device="cuda")
        rows[:, 0] = torch.tensor(ids)
        return tower.embed_backbone(rows, backbone.embed(rows[:, 0])).float()

    def ear(x):
        x = F.gelu(F.linear(F.layer_norm(x, (x.shape[-1],)), ad["ear.p1.weight"], ad["ear.p1.bias"]))
        return F.linear(x, ad["ear.p2.weight"], ad["ear.p2.bias"])

    results = []
    for r in map(json.loads, (out / "manifest.jsonl").read_text().splitlines()):
        backbone.setup_caches(max_batch_size=1, max_seq_len=4096)
        feats = torch.from_numpy(np.load(out / "feat" / f"{r['name']}.feat.npy").astype(np.float32)).cuda()
        emb = torch.cat((embed_ids(prefix), ear(feats), embed_ids([SP1])))
        with torch.inference_mode():
            hidden = backbone(inputs_embeds=emb.to(torch.bfloat16)[None])[0]
            said, pos = [], len(emb)
            picker.reset()
            while len(said) < 3 * len(r["text"]) + 8:
                tid = picker.pick(backbone.compute_logits(hidden[-1:]).float()[0], 0, len(said) + 1)
                if tid is None or tid == SP1:
                    break
                said.append(tid)
                hidden = backbone(inputs_embeds=embed_ids([tid]).to(torch.bfloat16)[None], input_pos=torch.tensor([pos], device="cuda"))[0]
                pos += 1
        text = tok.decode(said).strip()
        results.append({**r, "heard": text, "cer": cer(r["text"], text)})
    (out / f"result-{Path(run_dir).name}.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    for s in ("fleurs", "zeroth"):
        rs = [x for x in results if x["set"] == s]
        print(f"{s}: 문장 {len(rs)} · CER {np.mean([x['cer'] for x in rs]):.3f} (중앙 {np.median([x['cer'] for x in rs]):.3f})", flush=True)
    for x in results[:3] + [x for x in results if x["set"] == "zeroth"][:3]:
        print(f"  원래: {x['text'][:80]}\n  적음: {x['heard'][:80]}", flush=True)
    print("EAR-EVAL-DONE", flush=True)


if args.mode == "prep":
    prep(Path(args.rest[0]))
else:
    run(*args.rest[:3], Path(args.rest[3]))
