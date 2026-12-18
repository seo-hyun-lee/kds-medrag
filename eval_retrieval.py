"""
STEP 5. 검색 성능 평가 + Ablation 표 생성.

    python eval_retrieval.py --n 300
    python eval_retrieval.py --n 500 --modes bm25 dense hybrid hybrid_rerank --k 1 3 5 10

출력: 콘솔 + data/work/retrieval_ablation.md  (발표자료에 그대로 붙일 수 있는 마크다운 표)

── 평가 지표의 한계를 먼저 밝힌다 (심사에서 반드시 물어보는 지점) ────────────
이 데이터셋에는 "질문 ↔ 정답 청크" 라벨이 없다. 그래서 정답 텍스트와의
어휘 중첩(answer-coverage)을 정답성의 '대리 지표(proxy)'로 쓴다.

  hit(chunk) = |content(answer) ∩ content(chunk)| / |content(answer)| ≥ τ

한계:
 (1) 의미는 같지만 표현이 다른 근거를 놓친다 → Recall 과소추정
 (2) 객관식은 answer가 보기 문장의 복사본이라 중첩이 과대평가된다
     → 기본값에서 객관식을 제외한다 (--q-types 로 변경 가능)
 (3) 절대값이 아니라 '설정 간 상대 비교'용으로만 해석해야 한다

발표에서는 이 proxy 표 + 소규모 수동 검수(예: 100건 2인 교차 라벨링)를
같이 제시하는 게 가장 방어가 쉽다.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from build_index import ko_tokenize
from config import CFG
from retrieve import HybridRetriever


# ---------------------------------------------------------------------------
def content_tokens(text: str) -> set[str]:
    return set(ko_tokenize(text))


def coverage(answer_tok: set[str], chunk_text: str) -> float:
    if not answer_tok:
        return 0.0
    return len(answer_tok & content_tokens(chunk_text)) / len(answer_tok)


def dcg(rels: list[int]) -> float:
    return sum(r / math.log2(i + 2) for i, r in enumerate(rels))


def ndcg_at_k(rels: list[int], k: int) -> float:
    ideal = sorted(rels, reverse=True)[:k]
    denom = dcg(ideal)
    return dcg(rels[:k]) / denom if denom > 0 else 0.0


# ---------------------------------------------------------------------------
def sample_queries(qa: pd.DataFrame, n: int, q_types: list[str],
                   split: str | None = None, seed: int = 42) -> pd.DataFrame:
    df = qa[qa["q_type_name"].isin(q_types)].copy()
    if split and split != "all":
        df = df[df["split"] == split]
    if df.empty:
        raise SystemExit(f"해당 유형의 QA가 없습니다: {q_types}")
    # 진료과 층화 추출 — 데이터가 적은 과(방사선종양학과 108쌍 등)가 통째로 빠지는 걸 방지
    frac = min(1.0, n / len(df))
    picked = []
    for _, g in df.groupby("domain_name"):
        take = min(len(g), max(1, round(len(g) * frac)))
        picked.append(g.sample(take, random_state=seed))
    out = pd.concat(picked)
    return out.sample(min(n, len(out)), random_state=seed).reset_index(drop=True)


def evaluate(retriever: HybridRetriever, queries: pd.DataFrame,
             mode: str, ks: list[int], tau: float) -> dict:
    max_k = max(ks)
    recall = {k: 0 for k in ks}
    ndcg = {k: 0.0 for k in ks}
    rr = 0.0

    for _, row in tqdm(queries.iterrows(), total=len(queries), desc=f"eval [{mode}]", leave=False):
        atok = content_tokens(row["answer"])
        hits = retriever.search(row["question"], top_k=max_k, mode=mode)
        rels = [1 if coverage(atok, h["text"]) >= tau else 0 for h in hits]
        rels += [0] * (max_k - len(rels))

        first = next((i for i, r in enumerate(rels) if r), None)
        if first is not None:
            rr += 1.0 / (first + 1)
        for k in ks:
            recall[k] += 1 if any(rels[:k]) else 0
            ndcg[k] += ndcg_at_k(rels, k)

    n = len(queries)
    res = {"mode": mode, "MRR": rr / n}
    for k in ks:
        res[f"Recall@{k}"] = recall[k] / n
        res[f"nDCG@{k}"] = ndcg[k] / n
    return res


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="평가 질의 수")
    ap.add_argument("--k", nargs="*", type=int, default=[1, 3, 5, 10])
    ap.add_argument("--modes", nargs="*", default=["bm25", "dense", "hybrid", "hybrid_rerank"])
    ap.add_argument("--q-types", nargs="*", default=["단답형", "서술형"])
    ap.add_argument("--split", default="Validation",
                    help="Validation(기본) / Training / all. 검색 튜닝은 Training으로, "
                         "최종 보고 수치는 Validation으로 한 번만 뽑을 것.")
    ap.add_argument("--tau", type=float, default=0.5, help="정답 어휘 커버리지 임계값")
    ap.add_argument("--trust-weight", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not CFG.qa_path.exists():
        raise SystemExit("qa.parquet 없음. 먼저 `python load_data.py` 를 실행하세요.")
    qa = pd.read_parquet(CFG.qa_path)
    queries = sample_queries(qa, args.n, args.q_types, args.split, args.seed)
    print(f"평가 질의 {len(queries)}건 "
          f"(split={args.split}, 유형: {args.q_types}, 진료과 {queries['domain_name'].nunique()}개)")

    retriever = HybridRetriever(trust_weight=args.trust_weight)

    rows = []
    for mode in args.modes:
        rows.append(evaluate(retriever, queries, mode, args.k, args.tau))
        print(f"  {mode:<16} " + "  ".join(f"{k}={v:.3f}" for k, v in rows[-1].items() if k != "mode"))

    df = pd.DataFrame(rows).set_index("mode")
    cols = [f"Recall@{k}" for k in args.k] + ["MRR"] + [f"nDCG@{k}" for k in args.k]
    df = df[cols]

    md = [
        "# 검색 Ablation",
        "",
        f"- 평가 질의: {len(queries)}건 (split={args.split}, 유형 {args.q_types}, 진료과 층화 추출, seed={args.seed})",
        f"- 대리 정답 기준: 정답 어휘 커버리지 ≥ {args.tau}",
        f"- 임베딩 {CFG.embed_model} / 리랭커 {CFG.rerank_model} / RRF k={CFG.rrf_k}",
        "",
        df.round(3).to_markdown(),
        "",
        "※ 라벨된 정답 청크가 없어 어휘 중첩 기반 대리 지표를 사용했다. 절대 성능이 아니라 설정 간 상대 비교로 해석한다.",
    ]
    out = CFG.work_dir / "retrieval_ablation.md"
    out.write_text("\n".join(md), encoding="utf-8")
    (CFG.work_dir / "retrieval_ablation.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + df.round(3).to_markdown())
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
