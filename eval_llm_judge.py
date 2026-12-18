"""
LLM 기반 검색 관련성 판정기.

왜 필요한가:
  eval_retrieval.py 의 어휘 중첩(answer-coverage) 방식이 이 코퍼스에서 작동하지 않는다.
  실측 — 서술형 50건 전부 Recall 0.000, 정답 토큰 5개 이하가 47.9%,
  코퍼스 68%가 영문이라 한국어 정답과 어휘가 겹칠 수 없고,
  표기 변이(전립선/전립샘)도 잡지 못한다.
  네 실패 모두 "의미는 맞는데 글자가 다르다"는 한 원인에서 나오므로,
  글자를 세는 대신 의미를 읽는 판정자로 바꾼다.

순환성 주의:
  생성(Haiku)·근거판정(Sonnet)에 이어 검색평가까지 같은 모델 계열을 쓰므로,
  사람 2인이 라벨링한 표본과 대조해 판정기 신뢰도를 먼저 검증한 뒤 사용한다.
"""
from __future__ import annotations

import json
import re
import time

JUDGE_SYSTEM = """당신은 의학 검색 시스템의 관련성 평가자입니다.

[질문]과 [정답], 그리고 검색된 [참고자료]를 받습니다.
참고자료가 이 질문에 답하는 데 얼마나 도움이 되는지 판정하세요.

판정 기준:
- 2 : 이 참고자료만으로 정답을 도출할 수 있음. 정답의 핵심 내용을 담고 있음.
      객관식이라면 정답 선택지를 직접 뒷받침하면 2점 (다른 선택지까지 다룰 필요는 없음)
- 1 : 정답의 일부를 뒷받침하거나 배경 지식을 제공함. 결정적이지는 않음
- 0 : 무관함. 같은 질병·장기·약물을 다루더라도 질문이 묻는 측면이 다르면 0.
      오답 선택지만 설명하는 자료도 0

주의:
- 참고자료가 영어여도 내용이 맞으면 동일하게 판정하세요. 언어는 기준이 아닙니다.
- 표기가 달라도(전립선/전립샘) 같은 개념이면 동일하게 취급하세요.
- 의학적으로 옳은지가 아니라, 이 질문에 답하는 데 쓸모가 있는지만 봅니다.

다른 말 없이 아래 JSON만 출력하세요:
{"label": 2, "reason": "20자 이내"}"""


_CACHE: dict[str, dict] = {}

# ★ 디스크 캐시.
#   메모리 캐시만 두면 importlib.reload 나 세션 종료로 전부 날아간다
#   (실측: 1,178개 판정 결과가 reload 한 번에 사라져 30분을 다시 썼다).
#   verify.py 의 llm_cache 와 같은 방식으로 키별 개별 파일에 저장한다 —
#   파일이 분리돼 있어 병렬 실행에서도 충돌하지 않는다.
def _disk_dir():
    from config import CFG
    d = CFG.work_dir / "judge_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cache_key(question: str, chunk_text: str) -> str:
    """★ 질문과 청크 '전문' 으로 키를 만든다.
    앞부분만 잘라 쓰면 서로 다른 청크가 같은 키를 갖는 사고가 난다.
    같은 (질문, 청크) 쌍의 관련성은 검색 구성과 무관하게 동일한 값이므로,
    구성 간 비교에서 캐시를 쓰는 것이 오히려 엄밀하다 —
    LLM 호출마다 생기는 변동이 제거되어 '구성 차이'만 남는다."""
    import hashlib
    return hashlib.sha256(f"{question}\x00{chunk_text}".encode()).hexdigest()


def judge_one(question: str, answer: str, chunk_text: str,
              model: str = "claude-sonnet-5", client=None,
              max_retry: int = 3, use_cache: bool = True) -> dict:
    key = _cache_key(question, chunk_text)
    if use_cache:
        if key in _CACHE:
            return _CACHE[key]
        cp = _disk_dir() / f"{key[:24]}.json"
        if cp.exists():
            try:
                out = json.loads(cp.read_text(encoding="utf-8"))
                _CACHE[key] = out
                return out
            except (json.JSONDecodeError, OSError):
                pass

    if client is None:
        import anthropic
        client = anthropic.Anthropic()

    user = (f"[질문]\n{question}\n\n"
            f"[정답]\n{answer}\n\n"
            f"[참고자료]\n{chunk_text}")

    for attempt in range(max_retry):
        try:
            r = client.messages.create(
                model=model, max_tokens=200,
                system=JUDGE_SYSTEM,
                messages=[{"role": "user", "content": user}],
            )
            raw = "".join(b.text for b in r.content if hasattr(b, "text"))
            m = re.search(r"\{.*\}", raw, re.S)
            if not m:
                continue
            d = json.loads(m.group(0))
            lab = int(d.get("label", -1))
            if lab in (0, 1, 2):
                out = {"label": lab, "reason": str(d.get("reason", ""))[:40]}
                if use_cache:
                    _CACHE[key] = out
                    try:
                        (_disk_dir() / f"{key[:24]}.json").write_text(
                            json.dumps(out, ensure_ascii=False), encoding="utf-8")
                    except OSError:
                        pass
                return out
        except Exception as e:
            if attempt == max_retry - 1:
                return {"label": None, "reason": f"ERROR: {str(e)[:30]}"}
            time.sleep(2 ** attempt)
    return {"label": None, "reason": "PARSE_FAIL"}
