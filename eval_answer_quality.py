"""
STEP 7. 검색 구성별 답변 품질 평가.

검색 평가(eval_search_ablation)와 별개다.
  - 검색 평가: "정답을 뒷받침하는 근거를 찾아왔는가" (Hit@8, MRR)
  - 답변 평가: "LLM 이 그 근거를 실제로 인용해 답을 썼는가" (인용률/지지율/환각률)

검색이 좋아져도 LLM 이 근거를 안 쓰면 답변 지표는 떨어질 수 있으므로 둘 다 본다.
지표는 verify.judge_grounding 을 그대로 사용한다 (생성 Haiku / 판정 Sonnet 분리).
"""
from __future__ import annotations

import pandas as pd
from tqdm import tqdm

from config import CFG
import verify


def build_context_for(cfg: str, question: str, retriever, qa_ctx, top_k: int = 8) -> str:
    import fuse
    from qa_index_split import retrieve as qa_retrieve
    embed_model, index, train = qa_ctx

    if cfg == "qa_only":
        hits = qa_retrieve(question, embed_model, index, train, k=top_k)
        return "\n\n".join(
            f"[참고자료 {i+1}] (유사 사례, {r.get('domain_name','')})\nQ: {r['question']}\nA: {r['answer']}"
            for i, (r, _) in enumerate(hits))

    mode = {"doc_hybrid": "hybrid", "doc_rerank": "hybrid_rerank",
            "fused": "hybrid_rerank", "fused_w": "hybrid"}[cfg]

    if cfg in ("fused", "fused_w"):
        qa_w, doc_w = (0.3, 0.7) if cfg == "fused_w" else (1.0, 1.0)
        qa_hits = qa_retrieve(question, embed_model, index, train, k=5)
        # ★ doc_k=8. 서술형 평가에서 doc_k=5 면 질의 확장으로 6~8위에 올라온
        #   정답 근거가 잘려 2점 비율이 0.62 → 0.54 로 떨어졌다.
        doc_hits = retriever.search(question, top_k=8, mode=mode)
        items = fuse.fuse_evidence(question, qa_hits, doc_hits, top_k=top_k,
                                   qa_weight=qa_w, doc_weight=doc_w)
        return fuse.build_context(items)

    doc_hits = retriever.search(question, top_k=top_k, mode=mode)
    return "\n\n".join(
        f"[참고자료 {i+1}] ({c.get('source_spec','')})\n{c['text']}"
        for i, c in enumerate(doc_hits))


def run(configs, retriever, qa_ctx, n: int = 20, top_k: int = 8,
        max_sim: float = 0.80, seed: int = 42, mode_label: str = "의료진 모드"):
    import app

    val_sim = pd.read_parquet(CFG.work_dir / "val_with_sim.parquet")
    novel = val_sim[val_sim["max_sim"] < max_sim]
    sample = novel.sample(min(n, len(novel)), random_state=seed)
    system = app.COMBINED_SYSTEM if "환자" not in mode_label else app._PATIENT_SYSTEM
    print(f"낯선 구간 {len(novel):,}건 중 {len(sample)}건 / 구성 {len(configs)}개 / {mode_label}")

    rows = []
    for cfg in configs:
        for _, q in tqdm(sample.iterrows(), total=len(sample), desc=cfg):
            ctx = build_context_for(cfg, q["question"], retriever, qa_ctx, top_k)
            r = verify.answer_with_citations(q["question"], ctx, system=system)
            j = verify.judge_grounding(r["answer"], ctx)
            sm = j["summary"]
            if not sm:
                continue
            rows.append({
                "config": cfg, "qa_id": q["qa_id"],
                "n_claims": sm["n_claims"],
                "인용률": sm["citation_rate"],
                "지지율": sm["supported_among_cited"],
                "환각률": sm["unsupported_rate"],
                "없는인용": sm["invalid_citation"],
            })

    df = pd.DataFrame(rows)
    df.to_csv(CFG.work_dir / "answer_quality_raw.csv", index=False, encoding="utf-8-sig")

    res = df.groupby("config")[["인용률", "지지율", "환각률", "없는인용", "n_claims"]].mean().round(3)
    res = res.loc[[c for c in configs if c in res.index]]
    print("\n" + res.to_markdown())
    res.to_csv(CFG.work_dir / "answer_quality.csv", encoding="utf-8-sig")
    print(f"\n저장: {CFG.work_dir / 'answer_quality.csv'}")
    return res
