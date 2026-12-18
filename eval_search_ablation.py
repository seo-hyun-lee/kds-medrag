"""
STEP 6. LLM 판정 기반 검색 구성 비교 (ablation).

평가 대상: Validation 중 Training 유사도 0.80 미만(낯선 구간)만 사용.
  0.80 이상 구간은 QA 인덱스가 사실상 정답을 조회하게 되어 성능이 무의미해진다.

판정: eval_llm_judge (Sonnet). 사람 2인 라벨 60건과 가중 κ 0.569 로 검증됨.
  불일치는 전부 LLM 이 더 엄격한 방향이므로, 결과는 보수적 하한으로 해석한다.
"""
from __future__ import annotations

import pandas as pd
from tqdm import tqdm

from config import CFG
import eval_llm_judge


def get_hits(cfg: str, question: str, retriever, qa_ctx, top_k: int = 8) -> list[dict]:
    """구성별로 근거 목록을 만든다."""
    import fuse
    from qa_index_split import retrieve as qa_retrieve
    embed_model, index, train = qa_ctx

    if cfg == "qa_only":
        hits = qa_retrieve(question, embed_model, index, train, k=top_k)
        return [{"text": f"Q: {r['question']}\nA: {r['answer']}",
                 "source_label": f"QA·{r.get('domain_name','')}"} for r, _ in hits]

    mode = {"doc_dense": "dense", "doc_hybrid": "hybrid",
            "doc_rerank": "hybrid_rerank", "fused": "hybrid_rerank",
            "fused_w": "hybrid"}[cfg]

    if cfg in ("fused", "fused_w"):
        # fused_w : 리랭커 없이(hybrid) + QA 비중을 0.3 으로 낮춘 융합.
        #   사람 라벨 관련성 평균(원천 0.950 / QA 0.412)에 비례해 가중치를 정했다.
        qa_w, doc_w = (0.3, 0.7) if cfg == "fused_w" else (1.0, 1.0)
        qa_hits = qa_retrieve(question, embed_model, index, train, k=5)
        doc_hits = retriever.search(question, top_k=5, mode=mode)
        items = fuse.fuse_evidence(question, qa_hits, doc_hits, top_k=top_k,
                                   qa_weight=qa_w, doc_weight=doc_w)
        return [{"text": it["text"], "source_label": it["source_label"]} for it in items]

    doc_hits = retriever.search(question, top_k=top_k, mode=mode)
    return [{"text": c["text"], "source_label": c.get("source_spec", "")} for c in doc_hits]


def run(args, retriever, qa_ctx):
    val_sim = pd.read_parquet(CFG.work_dir / "val_with_sim.parquet")
    novel = val_sim[val_sim["max_sim"] < args.max_sim]
    sample = novel.sample(min(args.n, len(novel)), random_state=args.seed)
    print(f"낯선 구간 {len(novel):,}건 중 {len(sample)}건 평가 "
          f"(구성 {len(args.configs)}개 x top-{args.top_k})")

    rows = []
    for cfg in args.configs:
        for _, q in tqdm(sample.iterrows(), total=len(sample), desc=cfg):
            hits = get_hits(cfg, q["question"], retriever, qa_ctx, args.top_k)
            for rank, h in enumerate(hits, 1):
                v = eval_llm_judge.judge_one(q["question"], q["answer"], h["text"])
                rows.append({"config": cfg, "qa_id": q["qa_id"], "rank": rank,
                             "source_label": h["source_label"],
                             "label": v["label"], "reason": v["reason"]})

    df = pd.DataFrame(rows)
    df.to_csv(CFG.work_dir / "search_ablation_raw.csv", index=False, encoding="utf-8-sig")

    ok = df.dropna(subset=["label"]).copy()
    ok["label"] = ok["label"].astype(int)
    n_q = sample["qa_id"].nunique()

    out = []
    for cfg in args.configs:
        g = ok[ok["config"] == cfg]
        if g.empty:
            continue
        per_q = g.groupby("qa_id")["label"].max()
        first = g[g["label"] >= 2].groupby("qa_id")["rank"].min()
        mrr = sum(1 / rk for rk in first) / n_q
        out.append({
            "config": cfg,
            "평균점수": round(g["label"].mean(), 3),
            "Hit@8(2점)": round((per_q >= 2).sum() / n_q, 3),
            "Hit@8(1점+)": round((per_q >= 1).sum() / n_q, 3),
            "MRR(2점)": round(mrr, 3),
        })

    res = pd.DataFrame(out).set_index("config")
    print("\n" + res.to_markdown())
    res.to_csv(CFG.work_dir / "search_ablation.csv", encoding="utf-8-sig")
    print(f"\n저장: {CFG.work_dir / 'search_ablation.csv'}")
    return res
