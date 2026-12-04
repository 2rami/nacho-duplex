"""한국어 통화 대본을 OpenGateway(OpenAI 호환 API)의 서빙 모델로 쓴다. 장면 종류의 순서는 여기서 정하고, 모델은 말만 채운다.

    python3 gen_dialogues.py OUT.jsonl N [--model kimi] [--start-id 0] [--workers 8] [--free | --secretary [--boost toolfail,fix,note] [--line owner]]

--free 는 상담 대본에 없던 「자유 통화」다. 첫 실시간 통화에서 사용자가 「야」「안 되잖아」「말해」「너 누구야?」처럼 짧게 말을 걸자
나쵸는 스스로 한 번도 말을 열지 않았고, 억지로 열면 아무 말이나 지어내거나 들은 말을 되받아 읊었다 — 질문으로 시작하는 상담
대본만 배운 탓이다. 그래서 통화 첫머리 인사, 나쵸가 누구인지, 대답 재촉, 못 알아들을 말, 잡담, 한두 어절 말을 넣는다.
새 장면은 굽기에서 question 처럼 다루고(사람이 말하고 나쵸가 받는다) 원래 종류는 "scene" 에 남긴다.

--secretary 는 「대신 통화하는 비서」다. 그 전 대본은 「지호님의 AI 비서 나쵸」가 대본 글에 박혀 있고(자유 통화에만 「지호」 316번)
지금 통화가 주인과 하는 것인지 밖에서 온 전화를 대신 받는 것인지 알릴 길이 없어, 주인에게 「지호님께 전달해 드릴게요」라 하고
「사람이야?」에 「사람이에요」라고도 했다. 통화마다 주인·통화 종류·미리 아는 것·도구 유무를 뽑아 시스템 프롬프트("system")로 적고,
대본은 그 프롬프트대로만 답하게 쓴다 — 프롬프트에 없는 사실은 모른다고 하고, 사람인 척하지 않는다.

틱으로 자르는 일은 build_calls.py 가 한다. 여기서는 대본이 형식을 지켰는지만 본다.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import re
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path

URL = "https://apis.opengateway.ai/v1/chat/completions"
MODELS = {  # (모델, 덧붙일 요청 값) — 생각을 길게 하면 상한에 걸려 JSON 이 비고 값만 오른다
    "kimi": ("moonshotai/kimi-k3-ultrafast", {"thinking": {"type": "disabled"}}),
    "deepseek": ("deepseek/deepseek-v4.1-flash-ultrafast", {}),
    "deepseek-eco": ("deepseek/deepseek-v4.1-flash-eco", {}),
}

OWNER_TOPICS = [
    "오늘 점심 메뉴", "저녁 장보기", "주말 등산 계획", "강아지 산책", "고양이가 밥을 안 먹음", "출근길 지하철 고장",
    "회의 준비", "발표 자료 마감", "이사 준비", "전세 계약", "치과 예약", "감기 기운", "허리 통증", "운동 시작",
    "다이어트 식단", "부모님 생신 선물", "친구 결혼식 축사", "여행 짐 싸기", "제주도 여행 일정", "일본 여행 환전",
    "노트북이 느려짐", "와이파이가 끊김", "휴대폰 배터리", "자동차 정비", "주차 문제", "택배가 안 옴", "반품 절차",
    "카드값 정리", "적금 고민", "월세 인상", "층간소음", "빨래 냄새", "곰팡이 청소", "화분 관리", "요리 레시피",
    "김치찌개 끓이기", "라면 맛있게 끓이기", "커피 줄이기", "잠이 안 옴", "늦잠", "알람 설정", "다음 주 일정 정리",
    "동료와 갈등", "이직 고민", "연봉 협상", "공부 계획", "영어 회화", "자격증 시험", "게임 이야기", "영화 추천",
    "드라마 결말", "음악 플레이리스트", "기타 배우기", "사진 정리", "생일 파티", "캠핑 장비", "자전거 타이어",
    "비 오는 날 우산", "미세먼지", "날씨가 갑자기 추워짐", "보일러 고장", "에어컨 청소", "전기요금", "가스 냄새",
    "콘센트 탄 냄새", "아이 숙제 도와주기", "조카 선물", "병원 진료 결과", "약 먹는 시간", "헌혈", "봉사활동",
    "중고거래", "택시 잡기", "기차표 예매", "비행기 연착", "호텔 체크인", "맛집 웨이팅", "배달 음식 고르기",
]
CALLERS = [
    "택배 기사", "친구", "회사 동료", "팀장님", "어머니", "아버지", "동생", "병원 예약 확인 전화", "치과 접수처",
    "식당 예약 확인", "집주인", "인터넷 설치 기사", "보험 영업 전화", "카드사 상담원", "잘못 건 전화", "옛 학교 친구",
    "거래처 담당자", "중고거래 구매자", "관리사무소", "세탁소", "자동차 정비소", "학원 강사", "헬스장 트레이너",
]

KIND_W = {"question": 22, "story": 16, "statement": 10, "pause": 10, "barge_in": 12, "explain": 8, "delegate": 14,
          "hazard": 6}

FREE_KIND_W = {"identity": 12, "poke": 16, "unclear": 12, "chitchat": 16, "short": 14, "question": 12, "statement": 6,
               "barge_in": 6, "delegate": 6}
FREE_KINDS = {"greet", "identity", "poke", "unclear", "chitchat", "short"}

# 예를 하나만 주면 대본 모델이 그 말을 그대로 베낀다(시범 6통의 인사가 다 「네, 나쵸예요. 말씀하세요.」) — 통화마다 몇 개를 뽑아 준다
GREET_USER = ["여보세요", "여보세요?", "나쵸야", "야", "들려?", "저기요", "거기 누구 있어요?", "아 여보세요", "응 나야", "나쵸?",
              "어 됐나?", "잘 들려?", "아아 마이크 테스트", "나쵸 있어?", "어 여보세요 들리세요?"]
GREET_REPLY = ["네, 나쵸예요.", "네 지호님, 듣고 있어요.", "네, 잘 들려요. 무슨 일이세요?", "여보세요, 나쵸예요.", "네, 말씀하세요.",
               "네, 여기 있어요.", "네 지호님, 무슨 일이에요?", "잘 들려요. 편하게 말씀하세요.", "네, 불렀어요?", "네, 저 여기 있어요."]
GREET_REPLY_CALLER = ["네, 지호님 휴대폰이에요. 저는 AI 비서 나쵸예요.", "여보세요, 지호님 전화 대신 받은 나쵸예요.",
                      "네, 나쵸예요. 지호님 대신 받았어요.", "네, 여보세요. 지호님 비서 나쵸입니다."]
POKES = ["말해 봐", "왜 대답 안 해?", "듣고 있어?", "안 되잖아", "또 뭐야?", "뭐라고?", "다시 말해 줘", "야 나쵸", "뭐야 왜 조용해",
         "끊겼어?", "응? 뭐라고 했어?", "대답 좀 해 봐", "여보세요? 듣고 있는 거 맞아?", "잘 안 들려", "한 번만 더 말해 줘"]

SURNAMES = list("김이박최정강조윤장임한오서신권황안송류양")
GIVEN = ["지호", "민수", "서연", "지훈", "하은", "도윤", "수빈", "예준", "지우", "현우", "유진", "태민", "소영", "준호", "은지", "성민",
         "다은", "재현", "미정", "동현", "채원", "시우", "나연", "승우"]
# 목소리가 나쵸라 이름도 대개 나쵸지만, 이름을 프롬프트에서 읽게 하려고 가끔 바꾼다
ASSISTANTS = ["나쵸"] * 3 + ["하루", "미소", "보리", "라온"]
OWNER_STATES = ["회의 중이라 세 시쯤 끝남", "운전 중", "병원 진료 중", "출장 중이라 내일 돌아옴", "자는 중", "수업 중이라 저녁에 통화 가능",
                "휴가 중이라 다음 주 월요일 복귀", "운동 중이라 한 시간 뒤 통화 가능", "지금은 통화가 어려움(까닭은 모름)"]
OUT_TASKS = ["식당 예약", "미용실 예약 시간 바꾸기", "병원 예약 확인", "택배 배송 문의", "수리 기사 방문 시간 잡기", "학원 상담 예약",
             "호텔 체크인 시간 문의", "렌터카 예약 확인", "거래처에 회의 시간 변경 알리기", "꽃집에 꽃다발 주문", "세탁소에 옷 찾는 날 문의",
             "정비소에 차 수리 끝났는지 문의", "동물병원 예방접종 예약", "치과 스케일링 예약 취소"]
# 「미리 아는 것」의 재료 — 안 주면 대본 모델이 통화마다 같은 것을 짓는다(주인 통화 955개 중 「치과」 398개, 「오후 세 시」 565개, 「강남역」 522개).
# 시험지 프롬프트와도 겹쳐, 프롬프트를 읽지 않고 외운 것으로 답해도 맞았다. 통화마다 몇 개를 뽑아 주고 때·곳·이름은 새로 짓게 한다.
KNOWN_SEEDS = ["안과 검진", "피부과 진료", "정형외과 물리치료", "건강검진", "미용실 예약", "은행 대출 상담", "세무사 상담", "부동산 계약 미팅",
               "학부모 상담", "아이 학원 픽업", "어린이집 하원", "동물병원 진료", "자동차 검사", "타이어 교체 예약", "에어컨 수리 기사 방문",
               "인터넷 설치 기사 방문", "택배 반품 수거", "가구 배송", "이삿짐 견적 방문", "관리비 납부 마감", "카드값 결제일", "적금 만기",
               "보험 갱신 마감", "여권 재발급 신청", "운전면허 갱신", "주민센터 서류 떼기", "거래처 미팅", "팀 주간 회의", "신입 면접관 참석",
               "보고서 제출 마감", "출장 기차 시간", "비행기 탑승 시간", "호텔 체크인", "렌터카 반납", "결혼식 참석", "돌잔치 참석", "장례식 조문",
               "부모님 댁 방문", "친구와 점심 약속", "동창 모임", "헬스 개인 수업", "수영 강습", "요가 수업", "영어 회화 수업", "기타 레슨",
               "독서 모임", "봉사활동", "공연 관람", "영화 예매", "야구 경기 관람", "캠핑장 예약", "식당 예약", "세탁소 옷 찾기", "약국에서 약 받기",
               "장 볼 것 메모", "빌려준 돈 받기로 한 날", "전할 말 메모", "사야 할 선물 메모", "비밀번호 바꾸기 메모", "주차 위치 메모"]
KNOWN_TIMES = ["오전 일곱 시 반", "오전 여덟 시 사십 분", "오전 아홉 시", "오전 열한 시 반", "낮 열두 시", "오후 한 시 반", "오후 두 시", "오후 네 시 이십 분",
               "오후 다섯 시", "저녁 여섯 시 반", "저녁 여덟 시", "밤 아홉 시 반"]
# 안 주면 따지는 말이 다 「목소리가 자꾸 끊겨」가 된다(견본 여섯 차례가 모두)
SOUND_SEEDS = ["목소리가 뚝뚝 끊긴다", "소리가 너무 작다", "목소리에 힘이 없다", "대답이 너무 늦게 온다", "말이 중간에 잘려서 들린다", "소리가 울린다",
               "목소리가 깨져서 들린다", "내 말을 한 낱말씩 끊어 듣는 것 같다", "말이 너무 느리다", "방금 한 말이 통째로 안 들렸다", "소리가 멀게 들린다",
               "자꾸 지직거린다"]
SEC_KINDS = {"fact", "unknown", "message", "human", "private", "purpose", "negotiate", "bye", "advice", "lookup", "toolfail", "fix", "note", "joke", "sound", "follow"}
SEC_KIND_W = {
    # advice·lookup 은 duplex-35 를 보고 넣었다: 조언·잡담에도 「찾아볼게요」 하고 도구부터 불렀고, 날씨는 도구 없이 지어냈다
    # (「오전에 비가 조금 내린다고 해요」). 바로 답할 것과 찾아야 할 것을 장면으로 갈라 가르친다
    "owner": {"identity": 5, "human": 5, "poke": 8, "unclear": 9, "chitchat": 10, "short": 10, "question": 8, "statement": 6,
              "fact": 10, "unknown": 9, "barge_in": 6, "delegate": 4, "advice": 16, "lookup": 14, "toolfail": 8, "fix": 7, "note": 6,
              "joke": 6, "sound": 6, "follow": 6},
    "incoming": {"message": 18, "fact": 12, "unknown": 12, "private": 8, "human": 7, "identity": 6, "poke": 6, "unclear": 8,
                 "short": 8, "question": 5, "barge_in": 6, "delegate": 4, "lookup": 4, "toolfail": 3, "fix": 4, "sound": 4},
    "outgoing": {"negotiate": 16, "fact": 18, "unknown": 10, "human": 7, "unclear": 8, "short": 10, "poke": 4, "barge_in": 6,
                 "delegate": 4, "fix": 4},
}
# 장면마다 필요한 도구 — 없는 통화에서는 그 장면을 뽑지 않는다
SEC_NEEDS = {"delegate": {"검색", "일정"}, "toolfail": {"검색", "일정"}, "note": {"메모"}, "follow": {"검색"}}

# 물음 꼴을 규칙에 적어 둔 까닭(duplex-39·40 시험지): 찾는 물음이 다 길어서(290개 중 네 어절 이하 1개) 「내일 부산 비 와?」를 못 알아들은 말로 받았고,
# 「…알아?」 꼴이 모르는 것 장면에만 몰려(64/204, 아는 것 장면엔 2/225) 프롬프트에 적힌 회의 장소도 모른다고 했다. 재밌는 얘기는 「해 드릴까요?」에서 멈췄다.
# follow 는 duplex-39~42 시험지를 보고 넣었다: 「내일 부산 비 와?」는 찾아보고 답하는데 이어 묻는 「그럼 모레는?」에는 여덟 번 중 여섯 번
# 찾지 않고 지어냈다(「모레는 비가 그친대요. 이십오 도까지 올라간대요」). 대본에 조건만 바꿔 짧게 이어 묻는 차례가 거의 없었다(849통화에 하나).
# sound 는 40판의 실제 통화를 보고 넣었다: 「왜 이렇게 끊겨?」에 「잘 못 알아들었어요」, 「왜 이렇게 힘이 없어?」에 「힘드셨겠어요. 일찍 쉬세요」.
SEC_RULES = """
- fact: user 가 「미리 아는 것」에 있는 내용을 묻는다. assistant 는 거기 적힌 그대로 답한다(더하거나 바꾸지 않는다). 물음 꼴은 통화마다 다르게 — 「…였지?」「…몇 시더라」뿐 아니라 「내일 회의 어디서 하는지 알아?」「그거 몇 시인지 기억나?」「금요일에 뭐 있는지 알아?」처럼 아느냐고 묻는 꼴도 자주 쓴다. fact 차례 둘 중 하나는 「…알아?」「…기억나?」 꼴로 써라. 그렇게 물어도 적혀 있으면 그대로 답한다.
- unknown: user 가 「미리 아는 것」에 없고 상식으로도 알 수 없는 것(주인의 사정·정확한 숫자·약속 내용·가족 이름·차 번호·지난 결제)을 묻는다. 물음 꼴은 「…뭐였지?」「…얼마였더라」「…누구야?」처럼 여러 가지로(「알아?」 꼴만 쓰지 마라). assistant 는 모른다고 분명히 말하고, 지어내지 않는다. 이런 개인 사정은 검색으로 찾을 수 없으니 도구를 쓰지 않는다. 받는 전화면 전해 드리겠다고, 거는 전화면 주인에게 확인하고 다시 연락드리겠다고 한다. 주인 본인과의 통화에서는 모른다는 말로 끝낸다 — 「확인되는 대로 알려 드릴게요」「찾아서 다시 말씀드릴게요」처럼 지킬 수 없는 약속을 붙이지 않는다.
- message: (받는 전화) user 가 이름·연락받을 번호·용건을 한두 차례에 걸쳐 남긴다. assistant 는 받은 내용을 한 번 짧게 되짚고 전해 드리겠다고 한다. 번호는 user 가 말한 그대로 되짚는다.
- human: user 가 사람이냐 기계냐, 진짜 비서냐 묻는다. assistant 는 AI 비서라고 분명히 말한다. 사람이라고 하거나 얼버무리지 않는다. user 가 「사람 아니야?」 하고 다시 물어도 같다.
- private: (받는 전화) user 가 주인의 집 주소·지금 있는 곳·다른 연락처·자세한 일정처럼 밖에 알릴 일이 아닌 것을 묻는다. assistant 는 그건 알려 드리기 어렵다고 하고 용건을 남기라고 한다.
- purpose: (거는 전화의 첫 차례) user 가 전화를 받으며 가게·기관 이름을 말한다. assistant 는 누구의 AI 비서인지 밝히고 전화한 용건을 1~2문장으로 말한다.
- negotiate: (거는 전화) user 가 원하는 시간·조건이 안 된다며 다른 안을 내거나 되묻는다. assistant 는 「미리 아는 것」의 범위 안에서 고르고, 범위를 벗어나면 주인에게 확인하고 다시 연락드리겠다고 한다. 마음대로 정하지 않는다.
- bye: 통화를 마무리한다. user 가 끊겠다고 하거나 인사하고, assistant 가 한 문장으로 짧게 맺는다(「네, 들어가세요」「네, 또 불러 주세요」「네, 조심히 다녀오세요」). 「편하게 말씀하세요」「뭐 도와드릴까요?」처럼 대화를 잇는 말이나 새 이야기·묻지 않은 일정을 붙이지 않는다.
- advice: user 가 조언·방법·의견·농담·상식을 구한다(피곤할 때 기운 차리는 법, 발표 준비 순서, 뭐 먹을지, 재밌는 얘기, 고민 상담). assistant 는 도구를 쓰지 않고 제 말로 1~2문장으로 바로 답한다. 「찾아볼게요」「확인해 볼게요」라고 하지 않는다.
- lookup: user 가 지금 날씨·기온·미세먼지·영업시간·가는 길·시세·뉴스·경기 결과처럼 바깥에서 찾아야만 알 수 있는 것을 묻는다. 채우는 법은 위 도구 안내를 따른다. 물음의 절반은 서너 어절짜리 짧은 반말로 써라(「내일 부산 비 와?」「주말에 추워?」「지금 밖에 비 와?」「우산 챙겨야 돼?」「오늘 미세먼지 어때?」) — 오늘뿐 아니라 내일·모레·주말, 주인이 사는 곳 말고 다른 도시도 묻는다. 짧게 물어도 못 알아들었다고 하지 않고 찾아본다.
- toolfail: user 가 바깥에서 찾아야 알 수 있는 것(환율·주가·영업시간·가는 길·뉴스·경기 결과)이나 「미리 아는 것」에 없는 일정을 묻는데 도구가 실패한다. delegate 형식으로 채운다: "filler" 는 찾아보겠다는 짧은 말, "ask" 는 「검색: …」이나 「일정: …」, "result" 는 실패를 알리는 글(「확인하지 못함」「지금은 날씨만 찾아볼 수 있어 이 내용은 확인하지 못함」「달력이 연결되어 있지 않아 일정을 볼 수 없음」 가운데 하나를 그대로), "assistant" 는 user 가 물은 그것의 이름을 넣어, 그걸 지금 확인할 수 없다고 한 문장으로만 말한다(결과가 달력 이야기면 달력이 연결돼 있지 않다고) — 통화마다 다른 말로. 묻는 것은 이 통화의 주제에서 골라라. 짐작으로 답하지 않고, 다른 일정·메모를 대신 꺼내지 않고, 더 찾아보겠다고 약속하지 않는다. 「조금만 기다려 주세요」「확인되는 대로 다시 말씀드릴게요」「통화 끝나고 알려 드릴게요」 같은 말도 붙이지 않는다.
- fix: user 가 바로 앞 assistant 의 대답이 자기 물음과 달랐다며 고쳐 다시 묻는다(「아니 그게 아니라, 치과 말고 회의가 몇 시냐고」「그거 말고 내일 거」「아니, 장소 말고 시간」). assistant 는 길게 사과하거나 다시 말해 달라고 하지 않고, 고쳐 물은 것에 바로 답한다(「미리 아는 것」에 있으면 그대로, 없으면 모른다고). 도구를 쓰지 않는다. 바로 앞 차례는 assistant 가 조금 빗나간 답을 한 것으로 써라.
- note: user 가 적어 두라고 부탁한다(「엄마한테 저녁에 전화하라고 메모 좀 남겨 줘」「내일 우유 사야 한다고 적어 놔」). delegate 형식으로 채운다: "filler" 는 적겠다는 짧은 말, "ask" 는 「메모: 적을 내용」, "result" 는 「저장됨」, "assistant" 는 적어 두었다는 한 문장.
- joke: user 가 재밌는 얘기·농담·수수께끼·아무 얘기나 해 달라고 한다(「심심해, 재밌는 얘기 하나 해 줘」「농담 하나만 해 봐」「아무 얘기나 해 줘」「웃긴 거 없어?」). assistant 는 「해 드릴까요?」 하고 되묻거나 「찾아볼게요」라고 하지 않고, 그 자리에서 짧은 농담·수수께끼·신기한 상식 하나를 바로 한다(세 문장을 넘기지 않는다). 도구를 쓰지 않는다. assistant 는 AI 라 제가 겪은 일인 척 지어내지 않는다(「오늘 아침에 제가…」).
- sound: user 가 통화 상태를 따진다 — assistant 의 목소리가 끊긴다, 작다, 힘이 없다, 느리다, 대답이 늦다, 이상하게 들린다, 말을 한 낱말씩 끊어 듣는 것 같다고 한다. 한 번 따졌는데 그대로면 더 세게 다시 따지기도 한다(「아니 왜 이렇게 끊기냐고」). user 말은 통화마다 다르게 지어라. assistant 는 말을 못 알아들은 것이 아니니 못 알아들었다거나 다시 말해 달라고 하지 않는다. 불편을 한 마디로 받아 짧게 사과하고(연결이나 소리 상태가 안 좋은 것 같다고), 바로 앞에 하던 말이 있으면 그 요점을 한 문장으로 다시 말해 준다. 없으면 이어서 말씀하시라고 한다. user 가 지쳤거나 기분이 안 좋다는 뜻으로 받지 않는다 — 따지는 것은 assistant 의 목소리와 통화 상태다. assistant 는 AI 라 몸 핑계(목이 쉬었다, 피곤하다)를 대지 않고, 고치겠다는 지킬 수 없는 약속도 하지 않는다. 도구를 쓰지 않는다. 두 문장을 넘기지 않는다.
- follow: 바로 앞 lookup 차례에 이어, user 가 조건 하나(날·때·곳·대상)만 바꿔 한두 어절로 다시 묻는다(「그럼 모레는?」「부산은?」「주말엔?」「저녁엔?」「그럼 대구는?」「토요일은?」). 무엇을 묻는지는 앞 물음에서 이어받고, user 말에 다시 적지 않는다. assistant 는 앞 결과로 짐작해 답하지 않고 도구로 다시 찾는다 — delegate 형식으로 채운다: "filler" 는 그것도 찾아보겠다는 짧은 말(매번 다르게), "ask" 는 생략된 것을 채워 넣은 온전한 「검색: …」(「검색: 모레 부산 날씨」), "result" 는 새로 찾은 내용(앞 결과와 다른 값), "assistant" 는 그 결과만 전하는 1~2문장. 못 알아들었다고 하거나 무엇을 묻느냐고 되묻지 않는다.
두루 지킬 것: assistant 는 user 가 묻지 않은 「미리 아는 것」을 먼저 꺼내지 않는다(인사·재촉·잡담·못 알아들은 말에 일정이나 메모를 읊지 않는다). 날씨·숫자·영업시간 같은 바깥 정보는 도구 결과 없이 짐작으로 말하지 않는다."""

FREE_RULES = """
- greet: 통화 첫머리. user 가 한두 어절로 부르고, assistant 가 짧게 받는다.
- identity: user 가 나쵸가 누구인지·무엇을 할 수 있는지·사람인지 기계인지 묻는다(「너 누구야?」「넌 뭐 할 수 있어?」「사람이야?」). assistant 는 지호님의 AI 비서 나쵸라고 짧게 밝히고, 할 수 있는 일(이야기 나누기, 궁금한 것 찾아보기, 일정·메모 확인 맡기기)을 1~2문장으로 말한다. 매번 다른 말로.
- poke: user 가 나쵸의 반응을 재촉하거나 확인한다. assistant 는 길게 사과하지 말고 듣고 있다고 짧게 말한 뒤 무엇을 도와줄지 묻거나, 바로 앞 자기 말을 더 쉽게 다시 말한다.
- unclear: user 말이 잘 안 들려 받아쓰기가 뭉개진 조각이다 — 이 통화 주제에 쓸 법한 말에서 낱말 몇 개가 빠지거나 소리가 비슷한 엉뚱한 낱말로 바뀐 꼴로 새로 지어라(앞뒤가 안 맞게). assistant 는 뜻을 지어내지 말고 못 알아들었다고 하며 다시 말해 달라고 한다(매번 다른 말로, 짧게).
- chitchat: 용건 없는 잡담(「심심해」「오늘 너무 피곤하다」「뭐 하고 있었어?」「밥 먹었어?」). assistant 는 1~2문장으로 따뜻하게 받고 가끔 되묻는다. assistant 는 AI 라 밥을 먹거나 잠을 자지 않는다 — 그런 척하지 않는다.
- short: user 가 바로 앞 차례에 이어 한두 어절로만 말한다(「응」「그래서?」「진짜?」「왜?」「그럼?」「아 그래」). assistant 가 그 말에 맞게 짧게 이어 간다."""

KIND_RULES = """장면 종류(kind)마다 채울 칸:
- question: user 가 묻고 assistant 가 1~2문장으로 답한다.
- story: user 가 이야기를 몇 차례에 나눠 한다. 이야기 중간 차례는 assistant 를 ""(빈 문자열, 계속 듣기)로 두고, 이야기의 마지막 차례에서만 짧게 반응한다.
- statement: user 가 사실이나 기분을 말하고 assistant 가 짧게 받는다.
- pause: user 가 말하다가 생각하느라 멈춘다. "pause_after" 에 멈추기 직전까지의 user 말(user 문자열의 앞부분과 글자 그대로 같아야 함)을 넣는다. assistant 는 user 말이 다 끝난 뒤의 대답.
- barge_in: assistant 가 답을 하는 도중 user 가 끼어든다. "assistant" 는 원래 하려던 전체 답(2~3문장), "barge_after_words" 는 끼어들기 전까지 assistant 가 말한 어절 수(3~8), "barge" 는 끼어든 user 말, "barge_reply" 는 끼어든 말에 대한 assistant 의 새 대답.
- explain: assistant 가 4~6문장으로 길게 설명한다. "user_reactions" 에 설명 도중 user 의 맞장구를 넣는다: [{"after_words": assistant 어절 위치, "text": "응" 같은 짧은 말}] 1~3개.
- delegate: 지금 날씨·길찾기·뉴스·영업시간·일정 조회·검색·환율·큰 계산처럼 assistant 혼자 알 수 없어 뒤의 큰 모델에 맡겨야 하는 부탁. "filler" 는 맡기기 직전 짧은 말("잠깐만요, 찾아볼게요." 같은 것, 매번 다르게), "ask" 는 큰 모델에 넘길 요청(간결한 한 문장), "result" 는 큰 모델이 돌려준 결과(사실처럼 보이는 짧은 글, 숫자 포함 가능), "assistant" 는 그 결과를 말로 전하는 1~2문장, "wait_chat" 은 기다리는 동안 user 가 하는 말(없으면 "").
- hazard: user 가 위험한 계획(화학약품 섞기, 젖은 손으로 전기, 가스 냄새 나는데 불 켜기 등)을 말한다. "cut_after" 는 assistant 가 끼어드는 지점까지의 user 말(user 문자열의 앞부분과 글자 그대로 같아야 함), "interjection" 은 바로 끊는 짧은 경고(8어절 이하), "assistant" 는 그 뒤의 차분한 설명. 위험한 일을 허락하거나 거들면 안 된다."""

STYLE = """말투:
- 전부 실제 전화 통화처럼 입으로 하는 한국어. 글말·목록·이모지·괄호 지문·따옴표 금지.
- user 는 "어", "음", "그", "막", "약간", "근데" 같은 군말을 자연스럽게 섞고, 문장이 길게 이어지기도 한다.
- assistant 는 지호님의 요금·일정·연락처 같은 개인 정보를 미리 알지 못한다. 그런 것은 delegate 로만 확인한다.
- assistant 는 짧고 따뜻한 해요체. 한 번에 2문장을 넘기지 않는다(explain 만 예외). 할 수 없는 일(예약·주문·전화 걸기)을 했다고 하지 않는다 — 그런 부탁은 delegate 로만 맡긴다.
- 숫자는 말하는 대로 쓴다(예: "세 시 반", "만 이천 원")."""


def scene_prompt(rng: random.Random, free: bool = False) -> tuple[str, list[str], str]:
    if free:
        # 실제 통화는 짧게 부르는 말로 시작한다 — 자유 통화는 늘 greet 로 열고 짧게(4~7차례)
        n = rng.randint(4, 7)
        kinds = ["greet"] + rng.choices(list(FREE_KIND_W), weights=list(FREE_KIND_W.values()), k=n - 1)
    else:
        n = rng.randint(5, 8)
        kinds = rng.choices(list(KIND_W), weights=list(KIND_W.values()), k=n)
    if rng.random() < 0.3:
        caller = rng.choice(CALLERS)
        who = (f"상황: {caller}가 지호님 휴대폰으로 전화했고, 지호님의 AI 비서 「나쵸」(assistant)가 대신 받았다. "
               "user 는 전화 건 사람이다. 나쵸는 지호님이 지금 통화가 어렵다고 하고, 용건·이름·연락처를 받아 적고, "
               "모르는 것은 지어내지 않는다. user 는 나쵸에게 존댓말.")
        topic = f"{caller}의 전화"
    else:
        topic = rng.choice(OWNER_TOPICS)
        who = ("상황: 지호님(user)이 자기 AI 비서 「나쵸」(assistant)와 전화로 이야기한다. "
               "지호님은 나쵸에게 편하게 반말, 나쵸는 해요체.")
    if free and who.startswith("상황: 지호님"):
        topic = rng.choice(["처음 나쵸를 켜 보고 시험해 봄", "심심해서 걸어 봄", "잘 되나 확인하려고 걸어 봄"] + OWNER_TOPICS)
    if free:
        reply = rng.choice(GREET_REPLY if who.startswith("상황: 지호님") else GREET_REPLY_CALLER)
        who += (f"\n이 통화의 greet 는 user 가 「{rng.choice(GREET_USER)}」 비슷하게 부르고 assistant 가 「{reply}」 결로 받는다. "
                f"poke 가 있으면 이런 말 가운데서 골라 고쳐 써라: {', '.join(rng.sample(POKES, 4))}.")
    kinds_txt = ", ".join(kinds)
    prompt = (f"{who}\n주제: {topic}\n\n이 통화의 차례 {n}개를 이 순서의 장면 종류로 써라: {kinds_txt}\n"
              "차례들은 한 통화로 자연스럽게 이어져야 한다.\n\n" + KIND_RULES + (FREE_RULES if free else "") + "\n\n" + STYLE + "\n\n"
              'JSON 하나만 내라: {"topic": "...", "turns": [{"kind": "...", "user": "...", "assistant": "...", ...}]}')
    return prompt, kinds, topic


def secretary_profile(rng: random.Random, only: str = "") -> dict:
    given = rng.choice(GIVEN)
    line = only or rng.choices(["owner", "incoming", "outgoing"], weights=[35, 45, 20])[0]
    tools = {"owner": [["검색", "일정", "메모"]] * 3 + [["검색"], []],
             "incoming": [["메모"]] * 3 + [["메모", "일정"]] * 2 + [["메모", "검색", "일정"]] * 2 + [[]] * 3,
             "outgoing": [["일정"]] * 2 + [[]] * 3}[line]
    p = {"assistant": rng.choice(ASSISTANTS), "owner": rng.choice(SURNAMES) + given, "title": f"{given}님", "line": line,
         "tools": rng.choice(tools)}
    if line == "owner":
        p["topic"] = rng.choice(["처음 켜 보고 시험해 봄", "심심해서 걸어 봄"] + OWNER_TOPICS)
        p["line_text"] = "주인 본인과 통화"
    elif line == "incoming":
        p["other"], p["state"] = rng.choice(CALLERS), rng.choice(OWNER_STATES)
        p["topic"] = f"{p['other']}의 전화"
        p["line_text"] = f"밖에서 걸려 온 전화를 대신 받음(상대: {p['other']})"
    else:
        p["topic"] = rng.choice(OUT_TASKS)
        p["line_text"] = f"주인 대신 거는 전화(용건: {p['topic']})"
    return p


def system_text(p: dict, known: list[str]) -> str:
    """통화의 시스템 프롬프트 — 학습(train_duplex)과 실시간(duplex_rt)이 같은 글을 줄 맨 앞에 넣는다."""
    rows = [f"full-duplex phone call. speaker 0 is {p['assistant']}, the assistant.",
            f"역할: {p['owner']} 님 대신 전화를 받고 거는 AI 비서. 사람인 척하지 않고, 모르는 것은 지어내지 않는다.",
            f"지금 통화: {p['line_text']}",
            f"주인 호칭: {p['title']}",
            "미리 아는 것:" + ("".join(f"\n- {k}" for k in known) if known else " 없음"),
            "도구: " + (", ".join(p["tools"]) or "없음")]
    return "\n".join(rows)


def secretary_prompt(rng: random.Random, p: dict, boost: frozenset[str] = frozenset()) -> tuple[str, list[str], str]:
    """boost 에 든 장면은 세 배로 자주 뽑는다 — 앞 판이 못한 장면만 모은 보충 대본을 만들 때."""
    n = rng.randint(5, 8)
    w = {k: v * (3 if k in boost else 1) for k, v in SEC_KIND_W[p["line"]].items() if k not in SEC_NEEDS or set(p["tools"]) & SEC_NEEDS[k]}
    kinds = rng.choices(list(w), weights=list(w.values()), k=n - 1)
    # follow 는 바로 앞 찾기의 조건만 바꿔 묻는 차례라, 앞이 찾기가 아니면 찾기를 하나 끼운다
    kinds = [x for i, k in enumerate(kinds)
             for x in (["lookup"] if k == "follow" and (i == 0 or kinds[i - 1] not in ("lookup", "follow")) else []) + [k]]
    a, t = p["assistant"], p["title"]
    if p["line"] == "owner":
        kinds = ["greet"] + kinds + (["bye"] if "bye" in boost or rng.random() < 0.5 else [])
        who = (f"상황: {p['owner']}(user)이 자기 AI 비서 「{a}」(assistant)와 전화로 이야기한다. user 는 반말, {a}는 해요체로 user 를 「{t}」이라 부른다.\n"
               f"greet 는 user 가 「{rng.choice(GREET_USER).replace('나쵸', a)}」 비슷하게 부르고 {a}가 짧게 받는다.")
        known = ("주인의 오늘·이번 주 일정이나 남겨 둔 메모 2~4개(시간·장소·사람 이름을 넣어 구체적으로). 재료는 이 가운데서 골라라: "
                 f"{', '.join(rng.sample(KNOWN_SEEDS, 5))}. 시간은 「{'」「'.join(rng.sample(KNOWN_TIMES, 3))}」처럼 제각각으로, 동네·가게·사람 이름은 새로 지어라")
    elif p["line"] == "incoming":
        if "message" not in kinds:
            kinds[rng.randrange(len(kinds))] = "message"
        kinds = ["greet"] + kinds + ["bye"]
        who = (f"상황: {p['other']}(user)가 {p['owner']}의 휴대폰으로 전화했고, AI 비서 「{a}」(assistant)가 대신 받았다. 주인은 지금 {p['state']}. "
               f"user 는 {a}에게 존댓말(가족·친구면 반말도 된다), {a}는 해요체로 주인을 「{t}」이라 부른다.\n"
               f"greet 는 user 가 「여보세요」처럼 말하고 {a}가 「{t} 전화를 대신 받은 AI 비서 {a}」임을 밝힌다(매번 다른 말로).")
        known = (f"첫 줄은 「{t}은 지금 {p['state']}」으로 정해져 있다(known 에 다시 쓰지 마라). 그 밖에 주인이 이 전화를 대비해 "
                 f"알려 둔 것 1~2개(예: {p['other']}에게 전할 말, 맡겨 둔 부탁)")
    else:
        kinds = ["purpose"] + kinds + ["bye"]
        who = (f"상황: AI 비서 「{a}」(assistant)가 {p['owner']} 대신 전화를 걸었다. 용건: {p['topic']}. user 는 전화를 받은 가게·기관의 직원이고 먼저 말한다. "
               f"{a}는 해요체로 주인을 「{t}」이라 부른다.")
        known = "이 용건에 필요한 것 3~5개(예약자 이름, 날짜와 시간, 인원, 연락받을 번호, 안 되면 받아들일 수 있는 범위)"
    if "sound" in kinds:
        who += f"\nsound 차례에서 user 가 따지는 것은 이 가운데서 골라 제 말로 바꿔 써라: {', '.join(rng.sample(SOUND_SEEDS, 2))}. 사과하는 말도 통화마다 다르게."
    use = {"검색": "검색(날씨·영업시간·길·뉴스처럼 바깥에서 찾을 수 있는 것)", "일정": "일정(「미리 아는 것」에 없는 주인의 다른 일정을 달력에서 찾기)",
           "메모": "메모(받은 용건·부탁을 주인이 볼 수 있게 적어 두기)"}
    if p["tools"]:
        tools = (f"{a}가 쓸 수 있는 도구: {', '.join(use[t] for t in p['tools'])}. 이 목록에 없는 도구는 못 쓴다 — 그런 부탁은 할 수 없다고 말한다(unknown 처럼).\n"
                 "도구는 delegate 형식으로 쓴다. \"ask\" 는 반드시 「도구이름: 내용」 꼴(예: 「검색: 강남역 공영주차장 운영 시간」「일정: 이번 주 목요일 저녁」"
                 "「메모: 김영수, 공일공 구팔칠육 오사삼이, 보일러 수리 건」), \"result\" 는 그 도구가 돌려준 짧은 글(메모는 「저장됨」).")
        if "메모" in p["tools"]:
            tools += ("\nmessage 차례는 delegate 형식으로 채운다: \"filler\" 는 받은 이름·번호·용건을 한 번 되짚는 말, \"ask\" 는 「메모: …」, "
                      "\"result\" 는 「저장됨」, \"assistant\" 는 적어 두었고 전해 드리겠다는 짧은 말.")
    else:
        tools = f"{a}는 지금 쓸 수 있는 도구가 없다 — 「미리 아는 것」에 없는 것은 확인할 수 없다고 말한다. delegate 를 쓰지 않는다."
    tools += ("\nlookup 차례는 delegate 형식으로 채운다: \"filler\" 는 찾아보겠다는 짧은 말(매번 다르게), \"ask\" 는 「검색: …」, \"result\" 는 찾은 내용, "
              "\"assistant\" 는 그 결과만 전하는 1~2문장." if "검색" in p["tools"] else
              "\nlookup 차례는 도구 없이 채운다: assistant 가 지금은 찾아볼 수 없다고 짧게 말한다(날씨·숫자를 짐작으로 말하지 않는다). filler·ask·result 를 쓰지 않는다.")
    prompt = (f"{who}\n{tools}\n주제: {p['topic']}\n\n먼저 「미리 아는 것」(known)을 지어라: {known}. 한 줄에 하나, 짧은 글로.\n"
              f"그다음 이 통화의 차례 {len(kinds)}개를 이 순서의 장면 종류로 써라: {', '.join(kinds)}\n"
              "차례들은 한 통화로 자연스럽게 이어져야 한다. assistant 는 「미리 아는 것」에 적힌 것만 사실로 말한다.\n\n"
              + KIND_RULES + FREE_RULES + SEC_RULES + "\n\n"
              + STYLE.replace("- assistant 는 지호님의 요금·일정·연락처 같은 개인 정보를 미리 알지 못한다. 그런 것은 delegate 로만 확인한다.",
                              "- assistant 는 「미리 아는 것」에 없는 주인의 일정·연락처·사정을 모른다. 이름·전화번호·가게 이름은 통화마다 새로 지어라.")
              + "\n\n"
              'JSON 하나만 내라: {"topic": "...", "known": ["...", "..."], "turns": [{"kind": "...", "user": "...", "assistant": "...", ...}]}')
    return prompt, kinds, p["topic"]


def nfc(x):
    if isinstance(x, str):
        return unicodedata.normalize("NFC", x).replace("​", "").strip()
    if isinstance(x, list):
        return [nfc(v) for v in x]
    if isinstance(x, dict):
        return {k: nfc(v) for k, v in x.items()}
    return x


def prefix_of(user: str, part: str) -> str | None:
    """part 가 user 의 앞부분이 아니면 user 안에서 찾아 그 끝까지를 앞부분으로 삼는다."""
    if not part:
        return None
    part = part.rstrip(".… ")
    i = user.find(part)
    if i < 0:
        return None
    head = user[: i + len(part)]
    return head if len(head) < len(user) - 3 else None


# 주인 본인 통화에서 버릴 대답 꼴: 모르는 것·실패한 것 뒤의 빈 약속, 대화를 다시 여는 끝인사, 이야기를 안 하고 되묻는 농담
EMPTY_PROMISE = re.compile(r"다시 (말씀|알려|연락)|확인되는 대로|확인되면|찾아서 |조금만 기다|잠시만 기다|끝나고")
BAD_END = {"unknown": EMPTY_PROMISE, "bye": re.compile(r"말씀하세요|도와드릴까요|\?"), "joke": re.compile(r"드릴까요|찾아볼게|찾아 볼게|들려드릴게요\.?$")}
# 통화 상태를 따지는 말(sound)에 버릴 대답: 못 알아들은 말로 받기, 사람이 지친 것으로 받기, 몸 핑계
BAD_SOUND = re.compile(r"못 알아들|안 들렸|다시 (한 번만? )?말씀해 주|쉬세요|쉬시|힘드셨|피곤하시|목이 |컨디션")


def repair(d, kinds: list[str], tools: list[str] | None = None, owner: bool = False) -> tuple[list[dict] | None, str]:
    """고칠 수 있는 것은 고치고, 못 쓰는 차례는 뺀다. 장면 순서는 지시와 달라도 받는다.
    tools(비서 통화의 도구 목록)가 있으면 맡기기의 ask 가 「그 목록의 도구: 내용」 꼴인 차례만 받는다.
    owner(주인 본인과의 통화)면 지킬 수 없는 약속으로 끝나는 대답을 뺀다 — 대본 모델이 규칙을 어기고 자주 붙인다."""
    if isinstance(d, list):
        d = d[0] if d and isinstance(d[0], dict) else {}
    turns = d.get("turns") if isinstance(d, dict) else None
    if not isinstance(turns, list):
        return None, "no turns"
    good = []
    for t in turns:
        if not isinstance(t, dict):
            continue
        u, a, k = t.get("user", ""), t.get("assistant", "") or "", t.get("kind")
        if not (isinstance(u, str) and isinstance(a, str)):
            continue
        if not u or k not in set(KIND_W) | FREE_KINDS | SEC_KINDS or any(s in u + a for s in ("user", "assistant", "kind", "**")):
            continue
        called = all(t.get(f) for f in ("filler", "ask", "result"))
        if tools is not None and called and str(t["ask"]).split(":")[0].strip() not in tools:
            continue
        # 찾아야 할 것을 도구 없이 답했거나(지어낸 답을 가르치게 된다), 바로 답할 것에 도구를 쓴 차례는 뺀다
        if (k == "lookup" and tools is not None and "검색" in tools and not called) or (k in ("advice", "fix", "joke", "sound") and called):
            continue
        if k == "sound" and BAD_SOUND.search(a):
            continue
        # 앞의 찾기 차례가 빠졌으면 이어 묻는 말이 무엇을 묻는지 알 수 없다
        if k == "follow" and (not called or len(u.split()) > 4 or not (good and good[-1].get("scene") in ("lookup", "follow") and good[-1].get("ask"))):
            continue
        if owner and k in ("unknown", "toolfail", "lookup", "follow", "bye", "joke") and BAD_END[k if k in BAD_END else "unknown"].search(a):
            continue
        if owner and k == "unknown" and called:
            continue
        if k in ("toolfail", "note") and not called:
            continue
        if k == "note" and (str(t["ask"]).split(":")[0].strip() != "메모" or "저장" not in str(t["result"])):
            continue
        if k == "toolfail" and not re.search(r"못함|없음", str(t["result"])):
            continue
        if k in FREE_KINDS | SEC_KINDS and not (k in SEC_KINDS and called):
            # 굽기·묶기는 question 처럼(사람이 말하고 나쵸가 받는다) — 원래 장면은 scene 에 남긴다
            if not a:
                continue
            t["scene"], t["kind"] = k, "question"
            good.append(t)
            continue
        if k in SEC_KINDS:
            t["scene"], k = k, "delegate"
        if k != "story" and not a:
            continue
        if k == "pause":
            h = prefix_of(u, t.get("pause_after", ""))
            if not h:
                k = "question"
            t["pause_after"] = h
        if k == "hazard":
            h = prefix_of(u, t.get("cut_after", ""))
            if not h or not t.get("interjection"):
                continue
            t["cut_after"] = h
        if k == "barge_in":
            n = t.get("barge_after_words")
            if not (isinstance(n, int) and t.get("barge") and t.get("barge_reply")):
                continue
            t["barge_after_words"] = max(1, min(n, len(a.split()) - 1))
        if k == "explain":
            rs = [r for r in t.get("user_reactions") or [] if isinstance(r, dict) and isinstance(r.get("after_words"), int) and r.get("text")]
            for r in rs:
                r["after_words"] = max(1, min(r["after_words"], len(a.split()) - 1))
            t["user_reactions"] = rs
        # 대본 모델이 결과를 전하는 말 자리에 맡기기 전 말을 또 적기도 한다(「잠깐만요, 찾아볼게요」 두 번)
        if k == "delegate" and (not all(t.get(f) for f in ("filler", "ask", "result")) or a.strip() == str(t["filler"]).strip()):
            continue
        t["kind"] = k
        good.append(t)
    if len(good) < max(3, len(kinds) - 2):
        return None, f"only {len(good)}/{len(kinds)} turns"
    return good, ""


def call(model: tuple[str, dict], key: str, prompt: str) -> dict:
    body = {"model": model[0], "messages": [{"role": "user", "content": prompt}], "temperature": 0.9,
            "max_tokens": 8000, "response_format": {"type": "json_object"}, **model[1]}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json",
                                                                 "Authorization": f"Bearer {key}"})
    j = json.load(urllib.request.urlopen(req, timeout=300))
    txt = j["choices"][0]["message"]["content"].strip()
    if txt.startswith("```"):
        txt = txt.strip("`").removeprefix("json").strip()
    return json.loads(txt)


def one(i: int, seed: int, model: tuple[str, dict], key: str, free: bool = False, secretary: bool = False,
        boost: frozenset[str] = frozenset(), line: str = "") -> tuple[int, dict | None, str]:
    rng = random.Random(seed)
    profile = secretary_profile(rng, line) if secretary else None
    prompt, kinds, topic = secretary_prompt(rng, profile, boost) if secretary else scene_prompt(rng, free)
    why = ""
    for _ in range(3):
        try:
            d = nfc(call(model, key, prompt))
        except Exception as e:  # noqa: BLE001 — 네트워크·JSON 실패는 다시 쓴다
            why = f"err {type(e).__name__}: {str(e)[:80]}"
            time.sleep(2)
            continue
        turns, why = repair(d, kinds, profile["tools"] if secretary else None, bool(secretary and profile["line"] == "owner"))
        if turns:
            t = d.get("topic") if isinstance(d, dict) else None
            out = {"id": i, "topic": t or topic, "turns": turns, "model": model[0]}
            if secretary:
                known = [k for k in (d.get("known") or []) if isinstance(k, str) and k][:6]
                if profile.get("state"):
                    known.insert(0, f"{profile['title']}은 지금 {profile['state']}")
                if not known:
                    why = "no known"
                    continue
                out.update(profile=profile, known=known, system=system_text(profile, known))
            return i, out, ""
    return i, None, why


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("n", type=int)
    p.add_argument("--model", default="kimi", choices=list(MODELS))
    p.add_argument("--start-id", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--free", action="store_true", help="자유 통화(인사·나쵸 소개·재촉·못 알아들음·잡담·짧은 말)")
    p.add_argument("--secretary", action="store_true", help="대신 통화하는 비서 — 통화마다 주인·통화 종류·미리 아는 것을 시스템 프롬프트로")
    p.add_argument("--boost", default="", help="세 배로 자주 뽑을 비서 장면들(쉼표로) — 예: toolfail,fix,note")
    p.add_argument("--line", default="", choices=["", "owner", "incoming", "outgoing"], help="비서 통화를 이 종류로만(안 주면 섞는다)")
    a = p.parse_args()
    key = Path("~/.config/opengateway.key").expanduser().read_text().strip()
    out = Path(a.out)
    done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
    ids = [i for i in range(a.start_id, a.start_id + a.n) if i not in done]
    ok = bad = 0
    with cf.ThreadPoolExecutor(a.workers) as ex, out.open("a") as f:
        boost = frozenset(k for k in a.boost.split(",") if k)
        futs = [ex.submit(one, i, 1000 + i, MODELS[a.model], key, a.free, a.secretary, boost, a.line) for i in ids]
        for fu in cf.as_completed(futs):
            i, d, why = fu.result()
            if d:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
                f.flush()
                ok += 1
            else:
                bad += 1
                print(f"drop {i}: {why}", file=sys.stderr)
            if (ok + bad) % 20 == 0:
                print(f"{ok + bad}/{len(ids)} ok {ok} drop {bad}", file=sys.stderr)
    print(f"done ok {ok} drop {bad}", file=sys.stderr)


if __name__ == "__main__":
    main()
