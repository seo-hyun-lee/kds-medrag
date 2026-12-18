"""
STEP 8. 서술형·단답형 정답 채점 (No-RAG vs QA-RAG vs Fused-RAG).

왜 객관식과 따로 두는가:
  객관식은 No-RAG 가 이미 84.2% 를 맞혀(n=400) 천장 효과로 RAG 개선 여지가
  15.8%p 뿐이었다. 보기가 주어져 소거법으로 풀리기 때문이다.
  서술형·단답형은 보기가 없어 근거 없이 정확히 답하기 어려우므로,
  검색 효과가 드러날 여지가 더 크다.

채점 기준:
  - 서술형: 질문이 요구하는 핵심 요소를 모두 담았는가 (0/1/2)
  - 단답형: 정답과 같은 것을 지목했는가. 표기 변이는 인정 (0/1/2)
  - ★ 소거법 출력 대응: 우리 시스템은 후보를 확신도 순으로 제시하므로,
    "1순위로 제시한 것"을 답으로 본다. 그러지 않으면 후보를 많이 나열할수록
    유리해지거나(관대), 소거법 형식 자체가 감점되는(가혹) 왜곡이 생긴다.
"""
from __future__ import annotations

import hashlib
import json
import re
import time

from config import CFG

GRADE_MODEL = "claude-sonnet-5"
CACHE_DIR = CFG.work_dir / "freeform_grade_cache"

GRADE_SYSTEM = """당신은 의학 서술형·단답형 답안을 채점하는 평가자입니다.

[질문], [정답], [답변]을 받아 답변을 0/1/2로 채점하세요.

## 채점 기준

**단답형** (정답이 짧은 명사구인 경우)
- 2 : 정답과 같은 것을 지목함. 표기 변이는 인정(전립선/전립샘, 한글/영문, 약어)
- 1 : 상위·하위 개념이거나 부분적으로만 일치
- 0 : 다른 것을 지목했거나 언급 없음

**서술형** (정답이 여러 문장인 경우)
먼저 [정답]에서 질문이 요구하는 핵심 요소를 파악한 뒤 채점하세요.
- 2 : 요구 요소를 모두 담았고 내용도 정확함
- 1 : 일부 요소만 담았거나, 담았지만 부정확·불완전함
- 0 : 핵심 요소를 놓쳤거나 내용이 틀림

## 공통 규칙 (중요)

**답변이 여러 후보를 확신도·순위와 함께 제시한 경우,
1순위(가장 가능성 높다고 제시한 것)를 답으로 봅니다.**
- 정답이 1순위 → 위 기준대로 채점
- 정답이 2순위 이하로만 언급 → 최대 1점
- 이 규칙이 없으면 후보를 많이 나열할수록 유리해집니다.

답변에 "제공된 근거만으로는 판단하기 어렵습니다" 류의 유보가 있고
실질적 답을 제시하지 않았다면 0점입니다.

다른 말 없이 아래 JSON만 출력하세요:
{"score": 2, "reason": "25자 이내"}"""


def _key(question: str, gold: str, answer: str) -> str:
    return hashlib.sha256(
        f"{GRADE_MODEL}\x00{question}\x00{gold}\x00{answer}".encode()).hexdigest()[:24]


def grade_one(question: str, gold: str, answer: str,
              client=None, use_cache: bool = True, max_retry: int = 3) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    k = _key(question, gold, answer)
    cp = CACHE_DIR / f"{k}.json"
    if use_cache and cp.exists():
        try:
            return json.loads(cp.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass

    if client is None:
        import anthropic
        client = anthropic.Anthropic()

    user = f"[질문]\n{question}\n\n[정답]\n{gold}\n\n[답변]\n{answer}"
    for attempt in range(max_retry):
        try:
            r = client.messages.create(
                model=GRADE_MODEL, max_tokens=200,
                system=GRADE_SYSTEM,
                messages=[{"role": "user", "content": user}])
            raw = "".join(b.text for b in r.content if hasattr(b, "text"))
            m = re.search(r"\{.*\}", raw, re.S)
            if not m:
                continue
            d = json.loads(m.group(0))
            s = int(d.get("score", -1))
            if s in (0, 1, 2):
                out = {"score": s, "reason": str(d.get("reason", ""))[:40]}
                if use_cache:
                    cp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
                return out
        except Exception as e:
            if attempt == max_retry - 1:
                return {"score": None, "reason": f"ERROR: {str(e)[:30]}"}
            time.sleep(2 ** attempt)
    return {"score": None, "reason": "PARSE_FAIL"}
