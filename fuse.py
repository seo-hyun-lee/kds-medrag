"""
QA 인덱스(라벨링데이터)와 원천데이터 인덱스를 하나의 근거 목록으로 융합.

왜 별도 모듈인가:
  두 인덱스는 임베딩 대상이 다르다 (QA는 '질문 텍스트', 원천은 '문서 청크').
  하나의 벡터 공간으로 합치려면 전체 재임베딩(1시간+)이 필요하고, 그 경우
  질문 형태가 비슷한 QA가 유사도를 독식할 위험도 있다. 그래서 각각 검색한 뒤
  RRF로 순위를 융합한다. RRF는 점수 스케일이 다른 검색기를 합칠 때 쓰는 표준
  방식이고, 이미 retrieve.py 내부에서 3-way로 쓰고 있다.

출력 형식(공통):
  {"text", "source_label", "meta", "score", "rank"}
"""
from __future__ import annotations

import html as _html

from config import CFG


def _rrf_fuse(rankings: list[list[str]], k: int = CFG.rrf_k,
              weights: list[float] | None = None) -> dict[str, float]:
    """key 목록들을 RRF로 융합. rankings[i] 는 순위대로 정렬된 key 리스트.

    weights: 목록별 가중치. None 이면 모두 1.0 (동등 취급).
      ★ 왜 필요한가: 동등 취급하면 top-k 자리를 두 소스가 정확히 반씩 나눠 갖는다
        (실측: QDQDQDQD 로 교대 배치). 사람 2인 라벨에서 관련성 평균이
        원천데이터 0.950 vs QA 0.412 로 2배 이상 차이 났으므로, 유용성에 비례해
        비중을 조정한다.
    """
    fused: dict[str, float] = {}
    if weights is None:
        weights = [1.0] * len(rankings)
    for ranking, w in zip(rankings, weights):
        for rank, key in enumerate(ranking):
            fused[key] = fused.get(key, 0.0) + w / (k + rank + 1)
    return fused


def fuse_evidence(question: str,
                  qa_hits: list,              # qa_index_split.retrieve() 결과 [(row, sim), ...]
                  doc_hits: list[dict],       # HybridRetriever.search() 결과 [chunk dict, ...]
                  top_k: int = 8,
                  qa_weight: float = 0.3,
                  doc_weight: float = 0.7) -> list[dict]:
    """QA 사례와 원천 문서를 RRF로 융합해 하나의 근거 목록으로 만든다."""
    pool: dict[str, dict] = {}

    qa_keys = []
    for r, s in qa_hits:
        key = f"qa::{r.get('qa_id', '')}"
        qa_keys.append(key)
        pool[key] = {
            "text": f"Q: {r['question']}\nA: {r['answer']}",
            "source_label": r.get("domain_name", "") or "사례",
            "meta": {"kind": "qa", "sim": float(s),
                     "domain_name": r.get("domain_name", ""),
                     "preview": str(r["question"])[:120]},
        }

    doc_keys = []
    for c in doc_hits:
        key = f"doc::{c['chunk_id']}"
        doc_keys.append(key)
        # ★ AI Hub 원본 source_spec 이 ['5664)', 'docx'] 같은 리스트로 들어온 문서가 있다.
        #   그대로 배지에 쓰면 화면에 날것이 노출되므로 source_type 으로 대체한다.
        spec = c.get("source_spec") or ""
        if not isinstance(spec, str) or spec.startswith("["):
            spec = c.get("source_type", "출처 미상")
        pool[key] = {
            "text": c["text"],
            # ★ trust 값은 meta 에 그대로 보존한다 (trust_weight 기반 랭킹 가중치용).
            #   다만 화면에는 숫자를 노출하지 않는다 — 0.65~1.00 사이 6단계가 몰려 있어
            #   제3자가 최대값이나 상대적 높낮이를 판단할 수 없고, 그 값을 정한 기준도
            #   문서화돼 있지 않아 불필요한 논쟁을 부른다. 출처명만으로도 근거의 성격은
            #   충분히 전달된다.
            "source_label": spec,
            "meta": {"kind": "doc", "sim": float(c.get("score", 0.0)),
                     "source_type": c.get("source_type", ""),
                     "trust": float(c.get("trust", 0.6)),   # 화면 비노출, 평가·가중치용
                     "lang": c.get("lang", ""),
                     "preview": c["text"][:120]},
        }

    fused = _rrf_fuse([qa_keys, doc_keys], weights=[qa_weight, doc_weight])
    ranked = sorted(fused.items(), key=lambda x: -x[1])[:top_k]

    out = []
    for rank, (key, score) in enumerate(ranked, 1):
        item = dict(pool[key])
        item["rank"] = rank
        item["score"] = float(score)
        out.append(item)
    return out


def build_context(items: list[dict], max_chars: int = 8000) -> str:
    """LLM 프롬프트용 근거 블록. 인용번호는 rank 를 그대로 쓴다."""
    parts, total = [], 0
    for it in items:
        block = f"[참고자료 {it['rank']}] ({it['source_label']})\n{it['text']}"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n\n".join(parts)


def evidence_html(items: list[dict]) -> str:
    """근거 카드. QA 사례와 원천 문서를 배지 색으로 구분한다.

    카드 헤더(summary)를 클릭하면 전문이 펼쳐진다.
      - 전문(item['text'])은 이미 검색 단계에서 메모리에 올라온 값이므로
        펼쳐도 추가 검색·네트워크 요청이 없다. 지연 없음.
      - <details> 의 브라우저 기본 동작만 사용한다. CSS 선택자나 JS 에 의존하면
        Gradio 가 HTML 을 감싸는 과정에서 깨질 수 있어서, 스타일은 전부 인라인이다.
    """
    cards = []
    for it in items:
        kind = it["meta"]["kind"]
        color = "#1565c0" if kind == "qa" else "#2e7d32"
        preview = _html.escape(it["meta"]["preview"])
        label = _html.escape(it["source_label"])
        # 전문은 줄바꿈을 살려서 보여준다 (QA 는 'Q: ...\nA: ...' 구조)
        full_text = _html.escape(it["text"]).replace("\n", "<br>")

        cards.append(f"""
        <details style="border:1px solid #e0e0e0;border-radius:8px;
                 padding:10px 12px;margin-bottom:8px;background:#fff">
          <summary style="cursor:pointer;outline:none">
            <span style="display:inline-flex;justify-content:space-between;align-items:center;
                         width:calc(100% - 24px);vertical-align:top">
              <b>참고자료 {it['rank']}</b>
              <span style="background:{color};color:#fff;padding:2px 8px;
                           border-radius:10px;font-size:12px">{label}</span>
            </span>
            <span style="display:block;color:#555;font-size:13px;margin-top:6px">
              {preview}...
            </span>
          </summary>
          <div style="color:#333;font-size:13px;margin-top:10px;padding-top:10px;
                      border-top:1px dashed #ddd;line-height:1.6;
                      max-height:320px;overflow-y:auto">
            {full_text}
          </div>
        </details>""")
    return "".join(cards)
