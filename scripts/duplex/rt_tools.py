"""전이중 모델이 부른 도구를 실행한다.

생각 패스는 「잠깐만요, 찾아볼게요」 같은 말 뒤에 <ask>도구이름: 내용</ask> 을 쓰고(소리로는 안 읽는다), 결과 글이
<result>…</result> 로 돌아오면 그걸 말로 전한다(학습: build_duplex.nacho_events 의 inject_events). 도구를 부를지·무엇을
찾을지는 모델이 정하고, 여기서는 그 이름의 도구를 그대로 실행만 한다 — 가운데 다른 언어 모델을 두지 않는다.

    run("검색: 서울 오늘 저녁 날씨", ctx) → "서울특별시 오늘 맑음, 최저 1도 최고 9도, 비 올 확률 0퍼센트, 지금 7도"

도구: 검색(지금은 날씨만, 오늘부터 이레 뒤까지 — open-meteo 에 지역 이름만 나간다), 일정(ctx["calendar"] 글), 메모(ctx["memo"] 파일에 한 줄).
옛 판(duplex-32 까지)은 도구 이름 없이 문장으로 부른다(「오늘 서울 날씨를 알려줘」) — 그런 부름은 검색으로 본다.
못 하는 일은 지어내지 않고 못 한다는 글을 돌려준다. 그래야 모델이 「지금은 확인이 안 돼요」라고 말한다.
"""
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

SKY = {0: "맑음", 1: "대체로 맑음", 2: "구름 조금", 3: "흐림", 45: "안개", 48: "안개", 51: "이슬비", 53: "이슬비", 55: "이슬비",
       61: "약한 비", 63: "비", 65: "강한 비", 66: "얼어붙는 비", 67: "얼어붙는 비", 71: "약한 눈", 73: "눈", 75: "많은 눈", 77: "싸락눈",
       80: "소나기", 81: "소나기", 82: "강한 소나기", 85: "눈 소나기", 86: "눈 소나기", 95: "천둥번개", 96: "천둥번개와 우박", 99: "천둥번개와 우박"}
NOT_PLACE = {"날씨", "오늘", "내일", "지금", "저녁", "아침", "오후", "오전", "밤", "기온", "강수", "확률", "예보", "알려줘", "알려", "줘", "좀",
             "몇", "도", "비", "눈", "와", "지역", "현재", "이번", "주말", "검색", "찾아봐", "찾아", "어때", "어떤지", "와요", "오나요",
             "모레", "글피", "토요일", "일요일"}
WHEN = {"내일": 1, "모레": 2, "글피": 3}


def get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=6) as r:
        return json.load(r)


def weather(ask: str) -> str:
    place = None
    for word in re.findall(r"[가-힣A-Za-z]+", ask):
        word = re.sub(r"(의|은|는|이|가|에|에서|와|과|도)$", "", word)
        if len(word) < 2 or word in NOT_PLACE:
            continue
        # 「서울」은 이름이 「서울특별시」라 그대로는 안 나오고, 「미세먼지」는 「미세먼지차단숲」 같은 엉뚱한 곳이 나온다 —
        # 시·도 꼴로도 찾아 보고, 도시·행정구역이면서 이름이 그 낱말로 시작하는 것만 받는다
        for name in (word, word + "시", word + "특별시", word + "광역시"):
            hit = get("https://geocoding-api.open-meteo.com/v1/search?count=1&language=ko&name=" + urllib.parse.quote(name)).get("results")
            if hit and hit[0]["name"].startswith(word) and hit[0].get("feature_code", "")[:3] in ("PPL", "ADM"):
                place = hit[0]
                break
        if place:
            break
    if place is None:
        # 지역 없이 「오늘 날씨」만 물으면 서울로 본다(주인이 사는 곳을 아는 길이 아직 없다)
        place = {"name": "서울", "latitude": 37.566, "longitude": 126.978}
    # 오늘·내일만 가르던 때는 「모레」「주말」을 물어도 오늘 예보가 돌아가, 다시 찾은 모델이 오늘 날씨를 그날 것처럼 전했다
    day, when = max(((n, w) for w, n in WHEN.items() if w in ask), default=(0, "오늘"))
    # 요일은 한국 시각으로 센다(B300 컨테이너 시계는 UTC)
    today = time.gmtime(time.time() + 9 * 3600).tm_wday
    for word, weekday in (("주말", 5), ("토요일", 5), ("일요일", 6)):
        if word in ask and not day:
            day = (weekday - today) % 7
            # 일요일에 묻는 「주말」은 오늘이다
            day, when = (0, "오늘") if word == "주말" and today == 6 else (day, "오늘" if not day else "토요일" if weekday == 5 else "일요일")
    w = get(f"https://api.open-meteo.com/v1/forecast?latitude={place['latitude']}&longitude={place['longitude']}"
            "&current=temperature_2m&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max"
            "&timezone=Asia%2FSeoul&forecast_days=8")
    d = w["daily"]
    out = (f"{place['name']} {when} {SKY.get(d['weather_code'][day], '날씨 정보 없음')}, "
           f"최저 {round(d['temperature_2m_min'][day])}도 최고 {round(d['temperature_2m_max'][day])}도, "
           f"비 올 확률 {d['precipitation_probability_max'][day]}퍼센트")
    return out if day else out + f", 지금 {round(w['current']['temperature_2m'])}도"


def run(ask: str, ctx: dict) -> str:
    """ask 는 <ask> 안의 글. ctx: {"memo": 메모를 적을 파일, "calendar": 주인의 달력 글(없으면 "")}."""
    name, sep, arg = ask.partition(":")
    name, arg = (name.strip(), arg.strip()) if sep and name.strip() in ("검색", "일정", "메모", "끊기", "번호") else ("검색", ask.strip())
    try:
        # 끊기·번호 누르기는 회선을 쥔 쪽(폰 앱)이 한다 — 여기서는 됐다고만 돌려준다
        if name in ("끊기", "번호"):
            return "끊음" if name == "끊기" else "눌렀음"
        if name == "메모":
            with Path(ctx["memo"]).open("a") as f:
                f.write(json.dumps({"t": time.strftime("%F %T"), "memo": arg}, ensure_ascii=False) + "\n")
            return "저장됨"
        if name == "일정":
            return ctx.get("calendar") or "달력이 연결되어 있지 않아 일정을 볼 수 없음"
        if "날씨" in arg or "기온" in arg or "비 " in arg:
            return weather(arg)
        return "지금은 날씨만 찾아볼 수 있어 이 내용은 확인하지 못함"
    except Exception as e:  # noqa: BLE001  (도구가 죽어도 통화는 이어져야 한다 — 못 했다는 글을 돌려준다)
        return f"확인하지 못함({type(e).__name__})"
