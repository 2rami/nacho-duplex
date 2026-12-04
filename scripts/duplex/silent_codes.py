"""침묵 한 칸의 코덱 코드를 적어 둔다 — 학습에서 사람 소리를 뺀 창(train_duplex --user-mute)이 사람 소리 줄 자리에 넣는다.

    python silent_codes.py CKPT_DIR OUT.pt

실시간 듣기(duplex_listen.SILENT)와 같은 값이다: 무음 1초를 코덱으로 바꾼 줄의 열한째 칸.
"""
import sys
from pathlib import Path

import numpy as np
import torch

from build_duplex import encode, load_codec_model

codec = load_codec_model(Path(sys.argv[1]) / "codec.pth", "cuda", torch.bfloat16)
codes = encode(codec, np.zeros(codec.sample_rate, np.float32), codec.sample_rate)[:, 10].short()
torch.save(codes, sys.argv[2])
print(codes.tolist(), flush=True)
