"""모델 안 귀가 스스로 받아적을 때 한 칸에서 다음 글 토큰을 고른다 — think_eval·duplex_listen 이 같이 쓴다.

고르기만으로 두면(받아적기 몫 > 다음 칸 몫이면 가장 큰 글 토큰) 낱말은 맞게 듣고도 「아 네네네네네네」처럼 한 칸에 몇 낱말씩
되풀이하고, 타이 글자 덩이 같은 엉뚱한 토큰을 끼워(duplex-24 혼자 받아적기 CER 1.6~3.5) 멈추지 않았다.
한 칸에 한 어절·한글 토큰만으로 막으니 「잠깐 / 산삼 은 너무 너무 길고 / 일분 분만 안으로 안으로 줄여야 돼요」처럼 들은 말이
드러났지만, 「DOC」「-Cds」 같은 영문 조각, 바로 앞 어절 되풀이, 들은 것보다 앞서 지어 적기(「…알려주세요 거요?」)가 남았다.
그래서 영문을 빼고, 바로 앞 어절 첫 토큰을 REPEAT 칸 안에 다시 적지 않고, 받아적기 몫이 다음 칸 몫보다 margin 넘게 클 때만 적는다.
그러면 못 적은 낱말이 남아 모델이 「아직 적을 말이 있다」고 여겨 말 열기 몫(<|im_end|>)을 안 키웠다(고쳐 말한 뒤 대답 없음) —
말 열기는 받아적기 몫을 뺀 나머지(말 시작 대 다음 칸) 안에서 잰다(open_prob).
"""
import re

import torch

ALLOWED = re.compile(r"^[\s가-힣ㄱ-ㅎㅏ-ㅣ0-9.,?!~'\"%·\-�]*$")
MAX_TOKENS, REPEAT = 6, 12


class Hearing:
    def __init__(self, tok, text_vocab: int, speaker_id: int, turn_id: int, margin: float = 1.0, phrase: bool = False, device: str = "cuda"):
        """phrase 면 숨마다 덩이로 받아적는 판(train_duplex --hear-phrase) — 한 칸에 여러 어절을 적는다."""
        ok = torch.zeros(text_vocab, dtype=torch.bool)
        start = torch.zeros(text_vocab, dtype=torch.bool)
        for i in range(text_vocab):
            s = tok.decode([i])
            if s.strip() and ALLOWED.match(s):
                ok[i] = True
                start[i] = s.startswith(" ")
        ok[speaker_id] = start[speaker_id] = True
        self.ok, self.start, self.S, self.speaker = ok.to(device), start.to(device), text_vocab, speaker_id
        self.turn, self.margin, self.phrase = turn_id, margin, phrase
        self.max_tokens = 96 if phrase else MAX_TOKENS
        self.reset()

    def reset(self) -> None:
        self.last, self.last_at = -1, -REPEAT

    def pick(self, logits: torch.Tensor, frame: int, wrote: int) -> int | None:
        """logits [어휘] — 칸 frame 에서 이미 wrote 개를 적었을 때 다음에 적을 토큰, 그만 적으면 None."""
        if wrote >= self.max_tokens:
            return None
        text = logits[: self.S].masked_fill(~self.ok, float("-inf"))
        if text.logsumexp(0) <= logits[self.S:].logsumexp(0) + self.margin:
            return None
        tid = int(text.argmax())
        if bool(self.start[tid]):
            if (wrote and not self.phrase) or (tid == self.last and frame - self.last_at < REPEAT and not (self.phrase and wrote)):
                return None
            if tid != self.speaker:
                self.last, self.last_at = tid, frame
        return tid

    def open_prob(self, logits: torch.Tensor) -> torch.Tensor:
        """logits [..., 어휘] — 받아적기 몫을 뺀 말 시작 대 다음 칸 안에서 말 시작 확률."""
        start, nxt = logits[..., self.turn], logits[..., self.S:].logsumexp(-1)
        return torch.sigmoid(start - nxt)
