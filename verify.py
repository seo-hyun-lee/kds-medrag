"""
STEP 7. 근거 검증 (그라운딩 체크).

"근거를 인용하라"고 시키는 것과 "인용이 실제로 맞는지 확인하는 것"은 다르다.
지금 시스템은 앞쪽만 하고 있다. 이 모듈이 뒤쪽을 담당한다.

3단(段) 구성:
  1단 구조 검사 (무료)  — 문장마다 인용이 있는가? 존재하는 번호를 가리키는가?
  2단 판정 (LLM)       — 인용된 참고자료가 그 문장을 실제로 뒷받침하는가?
  3단 표시             — 문장별 색상 렌더링. 데모 영상에서 가장 강한 장면.

★ 판정 모델을 생성 모델과 다르게 둔다 (Haiku 생성 → Sonnet 판정).
  같은 모델이 자기 출력을 채점하면 자기선호 편향이 생긴다. 심사에서 반드시 나오는 지적이고,
  모델을 분리해두면 한 문장으로 방어된다.

Colab:
    import verify, importlib; importlib.reload(verify)
    r = verify.answer_with_citations(q, ctx)
    v = verify.judge_grounding(r["answer"], ctx)
    display(HTML(verify.render_html(r["answer"], v)))
"""
from __future__ import annotations

import hashlib
import html as _html
import json
import re
from pathlib import Path

import pandas as pd

from config import CFG

GEN_MODEL = "claude-haiku-4-5-20251001"
JUDGE_MODEL = "claude-sonnet-5"          # 생성과 다른 모델로 판정
CACHE_DIR = CFG.work_dir / "llm_cache"

# temperature 를 받지 않는 모델을 기억해 둔다 (모델마다 다르고, 앞으로도 바뀔 수 있다).
# 하드코딩하지 않고 첫 400 에러에서 학습해 이후 호출부터 제외한다.
_NO_TEMPERATURE: set[str] = set()


def _create(client, **kw):
    import anthropic
    model = kw.get("model", "")
    if model in _NO_TEMPERATURE:
        kw.pop("temperature", None)
    try:
        return client.messages.create(**kw)
    except (anthropic.BadRequestError, TypeError) as e:
        if "temperature" in str(e) and "temperature" in kw:
            _NO_TEMPERATURE.add(model)
            kw.pop("temperature")
            return client.messages.create(**kw)
        raise

# ---------------------------------------------------------------------------
SYSTEM_GEN = """당신은 근거 기반 의학 질의응답 시스템입니다.

## 인용 규칙 (가장 중요)
답변의 **모든 문장**은 예외 없이 그 문장을 뒷받침하는 참고자료 번호로 끝나야 합니다.
형식: 문장 끝에 [1] 또는 [2][4].

- 한 문장에 여러 근거가 관련되면 [1][3] 처럼 모두 붙입니다.
- 표를 쓰면 각 데이터 행의 끝에도 붙입니다.
- 제목·소제목(#, ##)에는 붙이지 않습니다. 그래서 제목은 최소한만 씁니다.
- **인용을 붙일 수 없는 문장은 아예 쓰지 마세요.** 근거로 뒷받침되지 않는
  일반 상식·배경 설명·연결 문장도 모두 삭제합니다. 근거 있는 문장만 남깁니다.

## 자기 점검 (출력 전 반드시)
답을 쓴 뒤, 각 문장 끝에 [번호]가 있는지 스스로 확인하세요.
번호 없는 문장이 하나라도 있으면, 그 문장에 근거를 붙이거나 삭제한 뒤 출력합니다.

## 내용 규칙
1. [참고자료]에 있는 내용만 사용합니다. 없는 내용은 만들어내지 않습니다.
2. 근거가 부족하면 "제공된 근거만으로는 판단하기 어렵습니다"라고 밝히고
   무엇이 더 필요한지 적습니다. (이 문장은 인용 없이 허용됩니다.)
3. 참고자료들이 서로 어긋나면 그 사실을 먼저 밝히고 양쪽을 함께 제시합니다.
4. 답변 마지막 줄에 "최종 판단은 담당 의료진의 몫입니다."를 넣습니다.
   (이 문장도 인용 없이 허용됩니다.)"""

SYSTEM_JUDGE = """당신은 의학 답변의 근거 충실성을 검증하는 평가자입니다.

[참고자료]와 [문장 목록]을 받습니다. 각 문장에 대해, **그 문장이 인용한 참고자료가
문장의 내용을 실제로 뒷받침하는지** 판정하세요.

판정 기준:
- SUPPORTED    : 인용된 참고자료가 문장 내용을 직접 뒷받침함
- PARTIAL      : 일부만 뒷받침. 참고자료를 넘어선 추가 주장이 섞여 있음
- UNSUPPORTED  : 인용은 있으나, 그 참고자료가 문장 내용을 뒷받침하지 않음. 환각 의심
- NO_CITATION  : 인용 번호 없이 구체적인 의학적 주장을 단정함 (위험 — 검증되지 않은 정보)
- HEDGE        : 인용 번호는 없지만, 근거 부족을 인정하거나("판단하기 어렵습니다" 등)
                 의료진에게 판단을 위임하는 문장("최종 판단은 담당 의료진의 몫입니다" 등).
                 새로운 사실을 주장하지 않으므로 안전함.

NO_CITATION과 HEDGE는 문구가 아니라 의미로 구분하세요:
"이 문장이 새로운 의학적 사실·주장을 하고 있는가?"
- 그렇다 → NO_CITATION
- 아니다(모른다고 인정하거나 판단을 넘기는 문장) → HEDGE

문장이 영어로 작성될 수도 있습니다. 판정 기준은 언어와 무관하게 동일합니다.
영어 HEDGE 예시: "The final decision rests with the attending clinician.",
"The provided references are not sufficient to answer this."
참고자료가 한국어이고 문장이 영어인 경우(또는 그 반대)에도, 번역상 같은 내용이면
뒷받침되는 것으로 봅니다. 언어가 다르다는 이유만으로 UNSUPPORTED 로 판정하지 마세요.

당신의 의학 지식으로 판단하지 마세요. **오직 참고자료에 적혀 있는지만** 봅니다.
인용이 있는 문장은, 그 내용이 의학적으로 사실이어도 참고자료에 없으면 UNSUPPORTED 입니다.

다른 말 없이 아래 JSON 배열만 출력하세요:
[{"idx": 1, "verdict": "SUPPORTED", "reason": "20자 이내"}, ...]"""

REGEN_SYSTEM = """당신은 이미 검증된 문장들을 자연스러운 글로 다듬는 편집자입니다.

## 절대 규칙
- [검증된 문장 목록]에 있는 문장만 사용하세요.
- 문장의 사실 내용, 의미, 순서를 바꾸지 마세요.
- 새로운 의학적 사실·주장·수치를 단 하나도 추가하지 마세요.
- 목록에 없는 정보는 무엇도 만들어내지 마세요.
- **각 문장 끝의 인용번호 [n]은 그 문장에 원래 붙어 있던 번호를 정확히 그대로
  유지하세요. 문장 순서를 바꾸거나 문장을 합치더라도, 번호를 다시 세거나
  다른 문장의 번호로 착각해서 옮겨 붙이지 마세요. 번호를 실수로 바꾸는 것도
  근거 없는 주장을 하는 것과 같은 수준의 심각한 오류입니다.**
- 자연스러운 흐름을 위한 접속사(그리고/또한/다만 등)나 짧은 연결어만 추가할 수 있습니다.
- 원문 순서를 그대로 유지하는 것을 기본으로 하고, 꼭 필요한 경우가 아니면
  문장 순서를 바꾸지 마세요. 순서를 바꾸는 것 자체가 번호 오류의 원인이 됩니다.

이 규칙을 어기면 안전에 심각한 문제가 됩니다."""


# ---------------------------------------------------------------------------
# 출력 언어
# ---------------------------------------------------------------------------
# 시스템 프롬프트를 언어별로 복제하지 않고 지시문만 덧붙인다.
# (두 벌로 만들면 규칙을 고칠 때 한쪽만 고치는 사고가 난다.)
# 인용 표기 [1] 형식은 언어와 무관하게 유지해야 한다. 구조 검사·판정이
# 그 형식을 전제로 동작하기 때문이다.
LANG_DIRECTIVE = {
    "ko": ("\n\n## 출력 언어\n"
           "답변 전체를 한국어로 작성하세요.\n"
           "인용 표기는 [1], [2][4] 형식을 그대로 유지합니다."),
    "en": ("\n\n## Output language (overrides any Korean phrasing above)\n"
           "Write the ENTIRE answer in English, even though the rules above and the "
           "reference material may be written in Korean.\n"
           "Keep citation markers exactly as [1] or [2][4] — do not translate or "
           "reformat them.\n"
           "Where the rules ask for a fixed Korean sentence, use these English "
           "equivalents instead:\n"
           "- final line: \"The final decision rests with the attending clinician.\"\n"
           "- insufficient evidence: \"The provided references are not sufficient to "
           "answer this.\""),
}

LANGS = ("ko", "en")


def norm_lang(lang: str | None) -> str:
    """UI 라벨('English', '영어', 'en' ...)을 내부 코드로 정규화."""
    s = str(lang or "").strip().lower()
    if s.startswith("en") or "영어" in s or "english" in s:
        return "en"
    return "ko"


def with_language(system: str, lang: str = "ko") -> str:
    return system + LANG_DIRECTIVE[norm_lang(lang)]


def build_verified_sentence_list(judged: dict) -> list[str]:
    """SUPPORTED/PARTIAL/HEDGE 문장을 원문 그대로 추출 (재생성 입력용).
    PARTIAL도 포함시켜야 재생성 후 render_html이 '추가 확인 필요' 섹션으로
    분리해서 보여줄 수 있다. 위험한 UNSUPPORTED/NO_CITATION만 제외한다."""
    st = judged["structure"]
    vs = {v["idx"]: v for v in judged["verdicts"]}
    keep = {"SUPPORTED", "PARTIAL", "HEDGE"}
    out = []
    for s in st["sentences"]:
        if s["kind"] == "structure":
            continue
        v = vs.get(s["idx"], {"verdict": "PARSE_FAIL"})
        if v["verdict"] in keep:
            out.append(s["text"])
    return out


def regenerate_patient_safe(kept_sentences: list[str], client=None,
                            lang: str = "ko") -> str:
    """검증된 문장만 갖고 자연스럽게 다듬는다. 새 내용 추가는 금지."""
    lang = norm_lang(lang)
    if not kept_sentences:
        return ("The provided references are not sufficient to compose an answer. "
                "Please consult your clinician."
                if lang == "en" else
                "제공된 근거만으로는 답변을 구성하기 어렵습니다. 담당 의료진에게 문의해 주세요.")
    listing = "\n".join(f"- {t}" for t in kept_sentences)
    if lang == "en":
        user = (f"[Verified sentences]\n{listing}\n\n"
                f"Polish these into a natural answer using only these sentences.")
    else:
        user = f"[검증된 문장 목록]\n{listing}\n\n이 문장들만 사용해 자연스러운 답변으로 다듬어주세요."
    return _call(with_language(REGEN_SYSTEM, lang), user, GEN_MODEL,
                 max_tokens=800, client=client)


def _extract_citation_numbers(text: str) -> set:
    return {int(n) for n in re.findall(r"\[(\d+)\]", text)}


def regenerate_patient_safe_guarded(kept_sentences: list[str], client=None,
                                    lang: str = "ko") -> str:
    """재생성하되, 인용번호가 원문 범위를 벗어나면(모델이 번호를 잘못 옮기면)
    재생성 결과를 버리고 원본 문장을 그대로 이어붙인 안전한 결과로 대체한다."""
    lang = norm_lang(lang)
    if not kept_sentences:
        return ("The provided references are not sufficient to compose an answer. "
                "Please consult your clinician."
                if lang == "en" else
                "제공된 근거만으로는 답변을 구성하기 어렵습니다. 담당 의료진에게 문의해 주세요.")

    original_citations = set()
    for t in kept_sentences:
        original_citations |= _extract_citation_numbers(t)

    smoothed = regenerate_patient_safe(kept_sentences, client=client, lang=lang)
    smoothed_citations = _extract_citation_numbers(smoothed)

    if not smoothed_citations.issubset(original_citations):
        return " ".join(kept_sentences)

    return smoothed


# ---------------------------------------------------------------------------
def _call(system: str, user: str, model: str, max_tokens: int = 1500,
          temperature: float = 0.0, client=None) -> str:
    import anthropic
    client = client or anthropic.Anthropic()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps(
        {"m": model, "s": system, "u": user, "mt": max_tokens},
        ensure_ascii=False).encode()).hexdigest()[:24]
    cp = CACHE_DIR / f"{key}.json"
    if cp.exists():
        return json.loads(cp.read_text(encoding="utf-8"))["text"]

    import time, random
    for attempt in range(6):
        try:
            r = _create(client, model=model, max_tokens=max_tokens,
                        temperature=temperature, system=system,
                        messages=[{"role": "user", "content": user}])
            break
        except (anthropic.RateLimitError, anthropic.InternalServerError,
                anthropic.APIConnectionError, anthropic.APITimeoutError):
            if attempt == 5:
                raise
            time.sleep(2 * 2 ** attempt + random.uniform(0, 1))
    text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    # ★ 잘린 응답은 캐시에 넣지 않는다.
    #   실측: 판정 응답이 중간에 끊긴 채 캐시에 저장돼, 이후 호출마다 재사용되며
    #   한 답변의 16개 문장 전부가 PARSE_FAIL 로 나왔다. 코드 버그가 아니라
    #   캐시 오염이므로, 저장 시점에 온전성을 확인해 재발을 막는다.
    if getattr(r, "stop_reason", None) != "max_tokens":
        cp.write_text(json.dumps({"text": text}, ensure_ascii=False), encoding="utf-8")
    return text


# ---------------------------------------------------------------------------
_CITE = re.compile(r"\[(\d+)\]")
# ★ 숫자 바로 뒤 마침표에서는 자르지 않는다.
#   "**1. 회전근개 손상 - 가능성 높음**" 이 "**1." / "회전근개...높음**" 으로 쪼개지면
#   앞 조각은 5자 미만이라 버려지고 뒤 조각에 닫는 ** 만 남아 화면에 기호가 노출된다.
#   덤으로 "2.5 mg" 같은 소수점이 잘리던 문제도 사라진다.
_SENT = re.compile(r"(?<![0-9])(?<=[.!?])\s+")

# 주장(claim)이 아니라 문서 구조인 줄 — 인용을 요구할 수도, 판정할 수도 없다.
_STRUCTURE = [
    re.compile(r"^#{1,6}\s"),                  # ## 제목
    re.compile(r"^\|[\s\-:|]+\|?$"),           # |---|---| 표 구분선
    re.compile(r"^[-*_]{3,}$"),                 # --- 구분선
    # **특징:** 처럼 줄 전체가 굵은 라벨인 경우.
    # ★ 예전 상한(20자)은 "**1. 회전근개 손상(회전근개 질환) - 가능성 높음**"(28자)
    #   같은 실제 소제목을 놓쳤다. 놓치면 주장으로 세어져 인용률이 부당하게 깎인다.
    re.compile(r"^\*\*[^*]{1,80}\*\*:?$"),
    re.compile(r"^[-*•]\s*$"),
]


def _is_structure(line: str) -> bool:
    return any(p.match(line) for p in _STRUCTURE)


def _is_table_row(line: str) -> bool:
    return line.startswith("|") and line.count("|") >= 2


_LEAD_CITE = re.compile(r"^((?:\s*\[\d+\])+)\s*")


def _fix_dangling_cites(units: list[str]) -> list[str]:
    """
    "...특징입니다. [1] 어깨 MRI가..." 를 문장부호에서 자르면
    앞 문장의 꼬리 인용 [1] 이 다음 문장 머리에 붙는다.
    그대로 두면 인용률이 체계적으로 과소평가되므로 앞 문장으로 되돌린다.
    """
    out: list[str] = []
    for u in units:
        m = _LEAD_CITE.match(u)
        if m and out:
            out[-1] = out[-1].rstrip() + " " + m.group(1).strip()
            u = u[m.end():]
        if u.strip():
            out.append(u.strip())
    return out


def split_sentences(text: str) -> list[dict]:
    """
    주장 단위로 분할 + 인용 번호 추출.

    ★ 마크다운 제목·표 구분선을 문장으로 세면 인용률이 실제보다 훨씬 낮게 나온다.
      (제목에 각주를 달 수는 없다) 구조 줄은 kind='structure' 로 분리해
      판정 대상에서 제외하고, 지표 계산에서도 빼야 한다.
    """
    out = []
    lines = [l.strip() for l in text.split("\n")]
    for i, line in enumerate(lines):
        if not line:
            continue
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        # 표 헤더 행 = 바로 다음 줄이 |---|---| 구분선인 행 -> 구조로 취급
        if _is_table_row(line) and re.match(r"^\|[\s\-:|]+\|?$", nxt):
            out.append({"idx": None, "text": line, "citations": [], "kind": "structure"})
            continue
        if _is_structure(line):
            out.append({"idx": None, "text": line, "citations": [], "kind": "structure"})
            continue
        # 표 데이터 행은 통째로 하나의 주장으로 본다 (문장부호로 쪼개면 셀이 흩어짐)
        if _is_table_row(line):
            units = [line]
        else:
            units = _fix_dangling_cites([x for x in _SENT.split(line) if x.strip()])
        for u in units:
            u = u.strip()
            if len(u) < 5:
                continue
            out.append({"idx": None, "text": u, "kind": "claim",
                        "citations": sorted({int(m) for m in _CITE.findall(u)})})

    n = 0
    for s in out:                       # 판정 대상(claim)에만 번호를 부여
        if s["kind"] == "claim":
            n += 1
            s["idx"] = n
    return out


def claims(sents: list[dict]) -> list[dict]:
    return [s for s in sents if s["kind"] == "claim"]


def n_evidence(context: str) -> int:
    # ★ 영어 모드에서는 근거 블록 라벨이 "[Source N]" 이다. 여기서 한쪽만 인식하면
    #   n_ev=0 이 되어 모든 인용이 '존재하지 않는 번호'로 잘못 집계된다.
    nums = [int(m) for m in re.findall(r"\[(?:참고자료|Source)\s*(\d+)\]", context)]
    return max(nums) if nums else 0


# ---------------------------------------------------------------------------
# 1단 — 구조 검사 (API 호출 없음)
# ---------------------------------------------------------------------------
def check_structure(answer: str, context: str) -> dict:
    sents = split_sentences(answer)
    cl = claims(sents)
    n_ev = n_evidence(context)
    valid = set(range(1, n_ev + 1))

    no_cite, invalid = [], []
    for s in cl:
        if not s["citations"]:
            no_cite.append(s["idx"])
        bad = [c for c in s["citations"] if c not in valid]
        if bad:
            invalid.append({"idx": s["idx"], "bad": bad})

    return {
        "sentences": sents,                   # 렌더링용 (구조 줄 포함)
        "claims": cl,                         # 판정 대상
        "n_claims": len(cl),
        "n_structure": len(sents) - len(cl),
        "n_evidence": n_ev,
        "no_citation_idx": no_cite,
        "invalid_citation": invalid,          # 존재하지 않는 번호 = 명백한 환각
        "citation_rate": 1 - len(no_cite) / len(cl) if cl else 0.0,
        "used_evidence": sorted({c for s in cl for c in s["citations"] if c in valid}),
    }


# ---------------------------------------------------------------------------
# 생성 (인용 강제)
# ---------------------------------------------------------------------------
def answer_with_citations(question: str, context: str, client=None,
                          system: str | None = None, lang: str = "ko") -> dict:
    if lang == "en":
        user = (f"[References]\n{context}\n\n[Question]\n{question}\n\n"
                f"Answer following the rules above.")
    else:
        user = f"[참고자료]\n{context}\n\n[질문]\n{question}\n\n위 규칙에 따라 답하세요."
    text = _call(with_language(system or SYSTEM_GEN, lang), user, GEN_MODEL,
                 max_tokens=1200, client=client)
    # "[참고자료 N]" / "[Source N]" -> "[N]" 자동 정규화
    text = re.sub(r"\[(?:참고자료|Source)\s*(\d+)\]", r"[\1]", text)
    return {"answer": text, "context": context, "structure": check_structure(text, context)}


# ---------------------------------------------------------------------------
# 2단 — LLM 판정
# ---------------------------------------------------------------------------
def parse_verdicts(text: str, n: int) -> list[dict]:
    """JSON 배열 파싱. 코드펜스·서문이 붙어도 배열만 뽑아낸다."""
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return [{"idx": i + 1, "verdict": "PARSE_FAIL", "reason": ""} for i in range(n)]
    try:
        arr = json.loads(m.group(0))
    except json.JSONDecodeError:
        return [{"idx": i + 1, "verdict": "PARSE_FAIL", "reason": ""} for i in range(n)]

    by_idx = {int(d.get("idx", -1)): d for d in arr if isinstance(d, dict)}
    ok = {"SUPPORTED", "PARTIAL", "UNSUPPORTED", "NO_CITATION", "HEDGE"}
    out = []
    for i in range(1, n + 1):
        d = by_idx.get(i, {})
        v = str(d.get("verdict", "PARSE_FAIL")).upper()
        out.append({"idx": i, "verdict": v if v in ok else "PARSE_FAIL",
                    "reason": str(d.get("reason", ""))[:60]})
    return out


def judge_grounding(answer: str, context: str, client=None) -> dict:
    st = check_structure(answer, context)
    sents = st["claims"]                      # 구조 줄은 판정하지 않는다
    if not sents:
        return {"verdicts": [], "structure": st, "summary": {}}

    listing = "\n".join(
        f'{s["idx"]}. (인용: {s["citations"] or "없음"}) {s["text"]}' for s in sents)
    user = f"[참고자료]\n{context}\n\n[문장 목록]\n{listing}"
    raw = _call(SYSTEM_JUDGE, user, JUDGE_MODEL, max_tokens=3000, client=client)
    verdicts = parse_verdicts(raw, len(sents))

    cnt = pd.Series([v["verdict"] for v in verdicts]).value_counts().to_dict()
    n = len(verdicts)
    # 인용이 붙은 주장만 따로 — '인용을 안 붙인 문제'와 '인용이 틀린 문제'는 원인이 다르다.
    # (전자는 프롬프트로, 후자는 검색·생성으로 고친다. 섞어서 한 숫자로 보면 진단이 안 된다.)
    cited_idx = {s["idx"] for s in sents if s["citations"]}
    cited = [v for v in verdicts if v["idx"] in cited_idx]
    n_c = len(cited)
    sup_c = sum(1 for v in cited if v["verdict"] == "SUPPORTED")
    return {
        "verdicts": verdicts,
        "structure": st,
        "summary": {
            "n_claims": n,
            "n_structure": st["n_structure"],
            "citation_rate": st["citation_rate"],
            "n_cited": n_c,
            "supported_among_cited": sup_c / n_c if n_c else 0.0,   # ★ 근거 충실성 본지표
            "supported_rate": cnt.get("SUPPORTED", 0) / n,
            "partial_rate": cnt.get("PARTIAL", 0) / n,
            "unsupported_rate": cnt.get("UNSUPPORTED", 0) / n,
            "no_citation_rate": cnt.get("NO_CITATION", 0) / n,
            "parse_fail": cnt.get("PARSE_FAIL", 0),
            "invalid_citation": len(st["invalid_citation"]),
            "counts": cnt,
        },
    }


# ---------------------------------------------------------------------------
# 3단 — 렌더링 (데모 영상용)
# ---------------------------------------------------------------------------
COLORS = {
    'SUPPORTED': ('#e8f5e9', '#2e7d32', '✓ 근거 확인'),
    'PARTIAL': ('#fff8e1', '#f9a825', '△ 부분 지지'),
    'UNSUPPORTED': ('#ffebee', '#c62828', '✗ 근거 없음'),
    'NO_CITATION': ('#eceff1', '#546e7a', '− 인용 없음'),
    'HEDGE': ('#e3f2fd', '#1565c0', 'ℹ 안내'),
    'PARSE_FAIL': ('#f5f5f5', '#9e9e9e', '? 판정 실패'),
}

# 영어 라벨. 색상(배경/테두리)은 언어와 무관하게 동일해야 한다 —
# 심사에서 두 언어 화면을 나란히 보여줄 때 색이 다르면 혼란스럽다.
_LABELS_EN = {
    'SUPPORTED': '✓ Supported',
    'PARTIAL': '△ Partially supported',
    'UNSUPPORTED': '✗ Unsupported',
    'NO_CITATION': '− No citation',
    'HEDGE': 'ℹ Advisory',
    'PARSE_FAIL': '? Parse failed',
}


def colors_for(lang: str = "ko") -> dict:
    """언어에 맞는 (배경, 테두리, 라벨) 매핑."""
    if norm_lang(lang) != "en":
        return COLORS
    return {k: (v[0], v[1], _LABELS_EN[k]) for k, v in COLORS.items()}


# 렌더링에 쓰는 고정 문구
_UI = {
    "ko": {
        "partial_title": "⚠ 추가 확인이 필요한 정보",
        "partial_desc": ("아래 내용은 참고자료로 완전히 뒷받침되지 않았습니다. "
                         "담당 의료진에게 반드시 다시 확인하세요."),
        "hidden": "※ 근거가 충분하지 않은 내용 {n}건은 표시하지 않았습니다.",
        "summary": ("주장 {n_claims}개 (구조 줄 {n_structure}개 제외) · "
                    "인용률 <b>{cite}</b> · 인용된 주장 중 지지율 <b>{sup}</b> · "
                    "환각 의심 <b>{unsup}</b> · 존재하지 않는 인용 <b>{invalid}건</b>"),
    },
    "en": {
        "partial_title": "⚠ Needs further confirmation",
        "partial_desc": ("The statements below are not fully supported by the "
                         "retrieved references. Please confirm with your clinician."),
        "hidden": "※ {n} statement(s) with insufficient evidence were not shown.",
        "summary": ("{n_claims} claims ({n_structure} structural lines excluded) · "
                    "citation rate <b>{cite}</b> · supported among cited <b>{sup}</b> · "
                    "suspected hallucination <b>{unsup}</b> · "
                    "non-existent citations <b>{invalid}</b>"),
    },
}


# --- 마크다운 노출 방지 -----------------------------------------------------
# 모델은 '## 답변', '**물집이 터지지 않은 경우:**' 같은 마크다운을 섞어서 낸다.
# 예전에는 텍스트를 그대로 HTML 에 넣어서 기호가 화면에 노출됐다.
# 아래 헬퍼로 최소한의 인라인 마크다운만 HTML 로 바꾼다.
# (전체 마크다운 파서를 쓰지 않는 이유: 문장 단위 색상 span 을 유지해야 하므로
#  블록 구조를 파서에 맡기면 문장별 근거 표시가 깨진다.)
_MD_CODE = re.compile(r"`([^`]+)`")
_MD_BOLD = re.compile(r"\*\*(.+?)\*\*")
_MD_ITALIC = re.compile(r"(?<![\*\w])\*(?!\s)([^*]+?)(?<!\s)\*(?!\*)")
_MD_HEADING = re.compile(r"^(#{1,6})\s*(.+?)\s*$")
_MD_HR = re.compile(r"^[-*_]{3,}$")
_MD_TABLE_SEP = re.compile(r"^\|[\s\-:|]+\|?$")
_MD_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


def _md_inline(text: str) -> str:
    """HTML 이스케이프 후 굵게/기울임/코드만 태그로 변환."""
    t = _html.escape(text, quote=False)
    t = _MD_CODE.sub(r"<code style='background:#f5f5f5;padding:1px 4px;"
                     r"border-radius:3px'>\1</code>", t)
    t = _MD_BOLD.sub(r"<strong>\1</strong>", t)
    t = _MD_ITALIC.sub(r"<em>\1</em>", t)
    # 안전장치: 문장 분리로 ** 쌍이 두 조각에 나뉘면 짝이 없어 변환되지 않고
    # 기호만 화면에 남는다. 남은 기호는 지워서 노출을 막는다.
    # (수식·각주로 쓰인 * 는 살리기 위해 ** 와 앞뒤가 비어있는 단독 * 만 제거)
    t = t.replace("**", "")
    t = re.sub(r"(?<![\w*])\*(?=\s|$)|(?<=^)\*(?![\w*])", "", t)
    return t


def _render_structure_line(line: str) -> str:
    """구조 줄(제목·구분선·표 구분선·단독 라벨)을 HTML 로."""
    m = _MD_HEADING.match(line)
    if m:
        level = len(m.group(1))
        size = {1: "20px", 2: "18px", 3: "16px"}.get(level, "15px")
        top = "18px" if level <= 2 else "14px"
        return (f'<div style="font-weight:700;font-size:{size};color:#1e3a8a;'
                f'margin:{top} 0 6px">{_md_inline(m.group(2))}</div>')
    if _MD_HR.match(line):
        return ('<div style="display:block"><hr style="border:none;'
                'border-top:1px solid #e0e0e0;margin:14px 0"></div>')
    if _MD_TABLE_SEP.match(line):
        return ""                      # 표 구분선은 화면에 보여줄 필요가 없다
    return f'<div style="font-weight:600;margin:10px 0 4px">{_md_inline(line)}</div>'


def _render_claim_text(text: str) -> str:
    """주장 문장. 앞머리 목록 기호는 가운뎃점으로 바꿔서 기호 노출을 막는다."""
    bullet = ""
    if _MD_BULLET.match(text):
        text = _MD_BULLET.sub("", text, count=1)
        bullet = "• "
    return bullet + _md_inline(text)


def render_html(answer: str, judged: dict, patient_mode: bool = False,
                lang: str = "ko") -> str:
    lang = norm_lang(lang)
    C = colors_for(lang)
    T = _UI[lang]
    st, vs = judged["structure"], {v["idx"]: v for v in judged["verdicts"]}
    HIDE = {"UNSUPPORTED", "NO_CITATION"}
    SEPARATE = {"PARTIAL"}

    parts = ['<div style="font-family:-apple-system,sans-serif;line-height:2.0;font-size:15px">']
    partial_sents = []
    hidden_count = 0

    for s in st["sentences"]:
        if s["kind"] == "structure":
            parts.append(_render_structure_line(s["text"]))
            continue
        v = vs.get(s["idx"], {"verdict": "PARSE_FAIL", "reason": ""})
        verdict = v["verdict"]

        if patient_mode and verdict in HIDE:
            hidden_count += 1
            continue

        if patient_mode and verdict in SEPARATE:
            partial_sents.append((s, v))
            continue

        bg, fg, label = C.get(verdict, C["PARSE_FAIL"])
        tip = f'{label}' + (f' — {v["reason"]}' if v.get("reason") else "")
        parts.append(
            f'<span style="background:{bg};border-bottom:2px solid {fg};padding:2px 3px" '
            f'title="{_html.escape(tip, quote=True)}">{_render_claim_text(s["text"])}</span> ')
    parts.append("</div>")

    if patient_mode and partial_sents:
        parts.append(
            '<div style="margin-top:16px;padding:12px;background:#fff8e1;'
            'border-left:4px solid #f9a825;border-radius:4px">'
            '<div style="font-weight:600;color:#f57f17;margin-bottom:6px">'
            f'{T["partial_title"]}</div>'
            '<div style="font-size:13px;color:#555;margin-bottom:8px">'
            f'{T["partial_desc"]}</div>')
        for s, v in partial_sents:
            bg, fg, label = C["PARTIAL"]
            parts.append(
                f'<div style="margin-top:4px"><span style="background:{bg};'
                f'border-bottom:2px solid {fg};padding:2px 3px" '
                f'title="{_html.escape(label, quote=True)}">'
                f'{_render_claim_text(s["text"])}</span></div>')
        parts.append("</div>")

    if patient_mode and hidden_count:
        parts.append(
            f'<div style="margin-top:10px;font-size:12px;color:#888">'
            f'{T["hidden"].format(n=hidden_count)}</div>')

    sm = judged["summary"]
    if sm:
        chips = " ".join(
            f'<span style="background:{C[k][0]};color:{C[k][1]};'
            f'padding:4px 10px;border-radius:12px;margin-right:6px;font-size:13px">'
            f'{C[k][2]} {v}</span>'
            for k, v in sm["counts"].items() if k in C)
        parts.append(f'<div style="margin-top:14px">{chips}</div>')
        summary_line = T["summary"].format(
            n_claims=sm["n_claims"], n_structure=sm["n_structure"],
            cite=f'{sm["citation_rate"]:.0%}',
            sup=f'{sm["supported_among_cited"]:.0%}',
            unsup=f'{sm["unsupported_rate"]:.0%}',
            invalid=sm["invalid_citation"])
        parts.append(
            f'<div style="margin-top:8px;font-size:13px;color:#555">{summary_line}</div>')
    return "".join(parts)


def render_text(answer: str, judged: dict) -> str:
    vs = {v["idx"]: v for v in judged["verdicts"]}
    L = []
    for s in judged["structure"]["sentences"]:
        if s["kind"] == "structure":
            L.append(f"\n{s['text']}")
            continue
        v = vs.get(s["idx"], {"verdict": "PARSE_FAIL", "reason": ""})
        mark = {"SUPPORTED": "✓", "PARTIAL": "△", "UNSUPPORTED": "✗",
                "NO_CITATION": "−", "PARSE_FAIL": "?"}[v["verdict"]]
        L.append(f"{mark} {s['text']}")
        if v["verdict"] in ("UNSUPPORTED", "PARTIAL") and v.get("reason"):
            L.append(f"    └ {v['reason']}")
    sm = judged["summary"]
    if sm:
        L += ["", f"주장 {sm['n_claims']}개 / 인용률 {sm['citation_rate']:.0%}"
                  f" / 인용된 주장 중 지지율 {sm['supported_among_cited']:.0%}"
                  f" / 환각 의심 {sm['unsupported_rate']:.0%}"
                  f" / 존재하지 않는 인용 {sm['invalid_citation']}건"]
    return "\n".join(L)


# ---------------------------------------------------------------------------
# 배치 평가
# ---------------------------------------------------------------------------
def evaluate_grounding(questions: list[str], contexts: list[str],
                       client=None, workers: int = 4) -> tuple[pd.DataFrame, str]:
    """N개 질문에 대해 생성 → 판정 → 요약표."""
    from concurrent.futures import ThreadPoolExecutor
    from tqdm.auto import tqdm

    def one(args):
        q, ctx = args
        r = answer_with_citations(q, ctx, client=client)
        j = judge_grounding(r["answer"], ctx, client=client)
        sm = j["summary"]
        return {"question": q[:60], "answer": r["answer"],
                "n_claims": sm.get("n_claims", 0),
                "n_cited": sm.get("n_cited", 0),
                "citation_rate": sm.get("citation_rate", 0.0),
                "supported_among_cited": sm.get("supported_among_cited", 0.0),
                "supported_rate": sm.get("supported_rate", 0.0),
                "partial_rate": sm.get("partial_rate", 0.0),
                "unsupported_rate": sm.get("unsupported_rate", 0.0),
                "no_citation_rate": sm.get("no_citation_rate", 0.0),
                "invalid_citation": sm.get("invalid_citation", 0),
                "parse_fail": sm.get("parse_fail", 0)}

    tasks = list(zip(questions, contexts))
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r_ in tqdm(ex.map(one, tasks), total=len(tasks), desc="생성+판정"):
            rows.append(r_)
    df = pd.DataFrame(rows)

    # 답변별 평균이 아니라 문장(주장) 가중 평균으로 집계 — 짧은 답이 과대대표되는 걸 방지
    tot_claims = int(df.n_claims.sum())
    tot_cited = int(df.n_cited.sum())
    w_cite = (df.citation_rate * df.n_claims).sum() / max(tot_claims, 1)
    w_sup_cited = (df.supported_among_cited * df.n_cited).sum() / max(tot_cited, 1)
    w_unsup = (df.unsupported_rate * df.n_claims).sum() / max(tot_claims, 1)
    w_partial = (df.partial_rate * df.n_claims).sum() / max(tot_claims, 1)

    md = ["# 근거 충실성 평가", "",
          f"- 대상 {len(df)}개 답변 / **검증 주장 {tot_claims:,}개** (구조 줄 제외, 문장 가중 집계)",
          f"- 생성 `{GEN_MODEL}` → 판정 `{JUDGE_MODEL}` (자기선호 편향 회피를 위해 모델 분리)", "",
          "| 지표 | 값 | 뜻 |", "|---|---:|---|",
          f"| 인용률 | {w_cite:.1%} | 주장에 근거 번호를 붙였는가 (프롬프트로 개선) |",
          f"| **인용된 주장 중 지지율** | **{w_sup_cited:.1%}** | 붙인 근거가 실제로 뒷받침하는가 (검색·생성으로 개선) |",
          f"| 부분 지지 | {w_partial:.1%} | 근거를 넘어선 확장이 섞임 |",
          f"| **환각 의심 (UNSUPPORTED)** | **{w_unsup:.1%}** | 근거에 없는 내용 |",
          f"| 존재하지 않는 번호 인용 | {int(df.invalid_citation.sum())}건 | 명백한 환각 (무료 탐지) |", "",
          "## 한계", "",
          "LLM 판정은 사람 판정과 완전히 일치하지 않는다. 무작위 30~50문장을 사람이",
          "직접 라벨링해 일치율(κ)을 함께 보고하면 이 표의 신뢰도를 뒷받침할 수 있다.",
          "`sample_for_human_check()` 로 라벨링용 CSV를 만들 수 있다.", ""]
    out = CFG.work_dir / "grounding_report.md"
    out.write_text("\n".join(md), encoding="utf-8")
    df.to_parquet(CFG.work_dir / "grounding_results.parquet", index=False)
    print("\n".join(md))
    return df, "\n".join(md)


def sample_for_human_check(questions, contexts, n: int = 30, seed: int = 42, client=None):
    """사람이 직접 라벨링할 문장 표본 CSV 생성 (LLM 판정과의 일치율 계산용)."""
    import random
    rng = random.Random(seed)
    rows = []
    for q, ctx in zip(questions, contexts):
        r = answer_with_citations(q, ctx, client=client)
        j = judge_grounding(r["answer"], ctx, client=client)
        vs = {v["idx"]: v for v in j["verdicts"]}
        for s in j["structure"]["sentences"]:
            rows.append({"question": q[:60], "sentence": s["text"],
                         "citations": str(s["citations"]),
                         "llm_verdict": vs.get(s["idx"], {}).get("verdict", ""),
                         "human_verdict": ""})       # ← 사람이 채울 칸
    rng.shuffle(rows)
    df = pd.DataFrame(rows[:n])
    p = CFG.work_dir / "human_check.csv"
    df.to_csv(p, index=False, encoding="utf-8-sig")
    print(f"{len(df)}문장 -> {p}\nhuman_verdict 열을 채운 뒤 일치율을 계산하세요.")
    return df
