"""
특정 청크가 왜 여러 무관한 질문의 top-k에 반복 등장하는지 진단.

    python diagnose_chunk.py
    python diagnose_chunk.py --chunk-id "다른청크아이디"

라벨링 파일럿(manual_eval.csv)에서 guideline_soc__cid_24251_1::c0
("KUB/IVP/초음파/CT/MRI 개요" 청크)가 WHO 급수, 우울증, 분만, 뇌하수체,
척추마취, TREND, 부신피질암까지 서로 무관한 7개 질문에 반복 등장한 걸
발견했다. 이게 진짜 버그인지, 아니면 "범용적으로 어중간하게 걸치는
청크가 RRF에서 유리해지는" 구조적 현상인지 구분해야 한다.

구분하는 이유:
    - BM25/Dense 각각에서 압도적 1위라면 → 토큰화나 임베딩 자체의 버그
      (예: 특정 텍스트 패턴이 스코어링을 왜곡시킴)
    - BM25/Dense 둘 다에서 어중간한 순위(예: 20~40위)로만 걸친다면 →
      RRF 융합 특성상 "여러 채널에 골고루 걸치는 범용 청크"가 실제로는
      "한 채널에서 확실한 1위인데 다른 채널엔 아예 없는" 진짜 정답 청크보다
      유리해지는 구조적 문제. 이 경우 해법은 토큰화 수정이 아니라
      RRF 파라미터(rrf_k)나 trust_weight, 또는 이런 범용 개요성 청크에
      페널티를 주는 방식을 고민해야 한다.

3단계로 확인한다:
    1) 코퍼스 안에 이 청크와 내용이 거의 같은 중복 청크가 몇 개 더 있는지
       (같은 내용이 guideline_soc/lecture 등 여러 source_type으로 중복
       저장되어 있으면, 그만큼 "당첨 확률"이 여러 배로 뛴다)
    2) 문제가 됐던 7개 질문 각각에 대해 BM25/Dense 개별 순위와 점수
       (1위 점수와 비교해서 이 청크의 점수가 얼마나 약한지/강한지)
    3) 이 청크에서 가장 자주 등장하는 토큰 (범용 의학 용어가 많으면
       그 자체가 다양한 질문과 얕게 겹칠 후보가 됨)
"""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np

from retrieve import HybridRetriever, ko_tokenize

DEFAULT_QUERIES = [
    ("63374", "WHO의 지침이 지역사회 기반 소규모 급수 시스템에 미치는 긍정적인 영향으로 가장 적절한 것은?"),
    ("615923", "부신피질암이 의심되는 환자에서 병변의 크기와 주변 장기 침범 여부를 평가하기 위해 가장 적합한 영상 검사는 무엇인가요?"),
    ("63687", "우울증 치료에서 항글루코코르티코이드 약물이 사용될 수 있는 이유로 가장 적절한 것은 무엇인가?"),
    ("64791", "다음 중 'active management of labour(분만의 능동적 관리)'의 구성 요소에 포함되지 않는 것은 무엇인가?"),
    ("615462", "성인에서 뇌하수체 기능 저하가 의심되는 경우, 초기 평가를 위해 가장 적절한 영상검사는 무엇인가?"),
    ("2589", "고위험군 환자에게 척추 마취를 시행하기 전, 저혈압 예방을 위해 가장 중요한 사전 조치는 무엇입니까?"),
    ("613830", "비무작위 설계의 평가 연구에서 투명한 보고를 촉진하기 위해 개발된 지침은 무엇인가?"),
]


def check_duplicates(r: HybridRetriever, chunk_id: str, target_text: str) -> None:
    print("=" * 80)
    print("1) 코퍼스 내 동일/거의동일 텍스트를 가진 청크")
    head = target_text[:200]
    dups = [c for c in r.chunks if c["chunk_id"] != chunk_id and c["text"][:200] == head]
    for c in dups:
        print(f"  중복: {c['chunk_id']}  ({c['source_type']})")
    print(f"  -> 이 내용과 (거의) 동일한 청크가 {len(dups)}개 더 있음"
          f"  (당첨 확률이 그만큼 배가됨)\n")


def per_query_scores(r: HybridRetriever, chunk_id: str, queries) -> None:
    print("=" * 80)
    print("2) 질문별 BM25 / Dense 개별 순위·점수 (1위 점수와 비교)")
    for qid, q in queries:
        print(f"\n[{qid}] {q[:70]}")

        if r.bm25 is not None:
            scores = r.bm25.get_scores(ko_tokenize(q))
            if chunk_id in r.bm25_ids:
                idx = r.bm25_ids.index(chunk_id)
                score = scores[idx]
                rank = int((scores > score).sum()) + 1
                print(f"  BM25 : 순위 {rank:>6} / {len(scores):,}   "
                      f"점수 {score:.3f}   (1위 점수 {scores.max():.3f})")
            else:
                print("  BM25 : 인덱스에 없음")

        if r.index is not None:
            qv = r.encoder.encode([q], normalize_embeddings=True,
                                   convert_to_numpy=True).astype("float32")
            sim, idx_arr = r.index.search(qv, r.index.ntotal)
            dense_ids_arr = np.array(r.dense_ids)
            pos = np.where(dense_ids_arr[idx_arr[0]] == chunk_id)[0]
            if len(pos):
                rank = int(pos[0]) + 1
                score = float(sim[0][pos[0]])
                print(f"  Dense: 순위 {rank:>6} / {len(dense_ids_arr):,}   "
                      f"코사인 {score:.3f}   (1위 코사인 {float(sim[0][0]):.3f})")
            else:
                print("  Dense: 결과 없음")

        # 실제 검색 결과 top5에 이 청크가 드는지 모드별로 확인
        for mode in ("bm25", "dense", "hybrid"):
            hits = r.search(q, top_k=5, mode=mode)
            in_top5 = any(h["chunk_id"] == chunk_id for h in hits)
            mark = "★ 포함됨" if in_top5 else ""
            print(f"    [{mode:<7}] top5 청크: {[h['chunk_id'] for h in hits]} {mark}")


def token_profile(target_text: str) -> None:
    print("\n" + "=" * 80)
    print("3) 대상 청크의 BM25 토큰 상위 빈도 (범용 단어 확인용)")
    toks = ko_tokenize(target_text)
    for tok, cnt in Counter(toks).most_common(15):
        print(f"  {tok:<15} {cnt}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-id", default="guideline_soc__cid_24251_1::c0")
    args = ap.parse_args()

    r = HybridRetriever(use_reranker=False)
    if args.chunk_id not in r.id2idx:
        raise SystemExit(f"[오류] {args.chunk_id} 를 현재 인덱스에서 찾을 수 없습니다. "
                          f"--chunk-id 로 실제 존재하는 chunk_id를 넘기세요.")
    target = r.chunks[r.id2idx[args.chunk_id]]
    print(f"대상 청크: {args.chunk_id}  (source_type={target['source_type']})")
    print(f"내용: {target['text'][:150]}...\n")

    check_duplicates(r, args.chunk_id, target["text"])
    per_query_scores(r, args.chunk_id, DEFAULT_QUERIES)
    token_profile(target["text"])

    print("\n" + "=" * 80)
    print("해석 가이드:")
    print("  - 위 7개 질문 전부에서 BM25/Dense 순위가 둘 다 낮은데(예: 50~150위권)")
    print("    그래도 hybrid top5엔 들어간다면 -> RRF가 '어중간하게 걸치는 범용")
    print("    청크'를 과대평가하는 구조적 문제. rrf_k를 낮추거나(순위 차이를")
    print("    더 크게 반영), trust_weight로 개요성 청크에 페널티를 주는 방향 검토.")
    print("  - 특정 질문에서 BM25든 Dense든 압도적 1~2위라면 -> 그 채널의")
    print("    토큰화/임베딩 자체에 이 청크를 편애하는 버그가 있다는 뜻.")
    print("  - 3)에서 나온 상위 토큰이 아주 흔한 범용 의학 용어뿐이라면")
    print("    (예: '검사','사용됩니다','환자' 등) BM25 IDF가 이 토큰들을")
    print("    충분히 낮게 안 누르고 있다는 뜻일 수 있음.")


if __name__ == "__main__":
    main()
