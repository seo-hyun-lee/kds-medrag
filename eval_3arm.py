"""
객관식 3-arm 정량평가 — No-RAG vs QA-RAG vs Fused-RAG (대응표본).

eval_baseline.py 의 2-arm 설계를 3-arm 으로 확장한 것이다.

설계 포인트
1. **완전 대응(fully paired) 설계**: 같은 문항을 세 조건에 모두 돌린다.
   같은 문항이므로 문항 난이도가 통제되고, McNemar 로 조건 간 차이를 직접 검정한다.
2. **1차 목표 = 통계적 유의성**: 전체 구간에서 No-RAG 대비 개선이 유의한가.
   Cochran's Q 로 "세 조건이 모두 같다" 를 먼저 기각한 뒤, 쌍별 McNemar 를
   Holm 보정과 함께 본다. 다중비교 보정 없이 쌍별 p 만 나열하면 심사에서 깨진다.
3. **핵심 성공 조건 = `<0.80` 일반화 구간**: 이 구간을 **사전 지정된 주 평가지표
   (primary endpoint)** 로 두고, 나머지 구간은 탐색적(secondary)으로만 본다.
   고유사도 구간의 이득은 "훈련 QA 를 그대로 찾아온 것"일 수 있으므로,
   `<0.80` 에서 유지되지 않으면 검색 효과라고 주장할 수 없다.
4. **캐시 재사용**: No-RAG / QA-RAG 팔은 eval_baseline 과 **완전히 동일한**
   시스템 프롬프트·컨텍스트 포맷을 쓴다. 따라서 llm_cache 가 그대로 적중해
   추가 과금 없이 Fused 팔만 새로 호출한다.
5. **검정력 보고**: 불일치 쌍(discordant pair)이 몇 개인지, 유의해지려면 최소
   몇 건이 필요했는지를 같이 낸다. "p=0.21 이라 효과가 없다" 와
   "p=0.21 이지만 표본이 부족했다" 는 완전히 다른 결론이다.

Colab 사용:
    import eval_3arm, importlib; importlib.reload(eval_3arm)
    res, md = eval_3arm.run(index, train, embed_model, retriever=r, n=400)
"""
from __future__ import annotations

import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from config import CFG

# eval_baseline 의 호출·파싱 로직을 그대로 재사용한다.
# ★ 재구현하지 않는 이유: 시스템 프롬프트와 캐시 키가 1비트라도 달라지면
#   기존 llm_cache 가 전부 미스가 나서 No-RAG/QA-RAG 를 다시 과금하게 된다.
from eval_baseline import (
    PREFILL,
    SYSTEM_NORAG,
    SYSTEM_RAG,
    _FORMAT,
    _call,
    parse_choice,
    parse_gold,
    wilson_ci,
)

# Fused 팔 전용 시스템 프롬프트.
# ★ SYSTEM_RAG 와 **한 구절만** 다르다("유사 사례" → "유사 사례와 의학 문헌 발췌").
#   프롬프트를 크게 바꾸면 "검색이 좋아진 것"과 "프롬프트가 좋아진 것"이 섞여
#   무엇이 개선을 만들었는지 말할 수 없게 된다. 조작변인은 검색 하나로 고정한다.
SYSTEM_FUSED = ("당신은 한국 의사 국가고시 수준의 의학 객관식 문제를 푸는 시스템입니다.\n"
                "[참고자료]는 유사한 과거 의학 질의응답 사례와 의학 문헌 발췌입니다. "
                "참고하되 맹신하지 말고, "
                "반드시 [문제]의 보기 중 하나를 고르세요." + _FORMAT)

ARM_SPEC = {
    "norag": ("① No-RAG", SYSTEM_NORAG),
    "qa_rag": ("② QA-RAG", SYSTEM_RAG),
    "fused": ("③ Fused-RAG", SYSTEM_FUSED),
}


# ===========================================================================
# 통계
# ===========================================================================
def mcnemar_exact(b: int, c: int) -> float:
    """
    McNemar 정확검정(이항검정) p-value.
      b = x 오답 & y 정답 (y 가 살린 수),  c = x 정답 & y 오답 (y 가 죽인 수)
    카이제곱 근사 대신 정확검정을 쓰는 이유: 구간별로 나누면 불일치 쌍이
    20개 미만으로 떨어지는데, 그 영역에서 근사는 p 를 낙관적으로 만든다.
    """
    n = b + c
    if n == 0:
        return 1.0
    from scipy.stats import binomtest
    return float(binomtest(b, n, 0.5).pvalue)


def min_b_for_sig(n_disc: int, alpha: float = 0.05) -> int | None:
    """
    불일치 쌍이 n_disc 개일 때, 유의(p<alpha)해지려면 한쪽이 최소 몇 건이어야 하는지.
    ★ "표본이 부족했던 것인지, 정말 효과가 없는 것인지"를 구분해 주는 숫자다.

    None 을 반환하면 **이 표본 크기에서는 한쪽이 전승해도 유의할 수 없다**는 뜻이다
    (n_disc ≤ 5 이면 b=n_disc 여도 양측 p ≥ 0.0625). 이때 "차이 없음"이라고
    결론내는 것은 명백한 오독이므로, 보고서에서 따로 구분해 표시한다.
    """
    if n_disc == 0:
        return None
    from scipy.stats import binomtest
    for b in range(n_disc // 2 + 1, n_disc + 1):
        if binomtest(b, n_disc, 0.5).pvalue < alpha:
            return b
    return None


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni 보정. Bonferroni 보다 검정력 손실이 적고 계산이 명확하다."""
    items = sorted(pvals.items(), key=lambda x: x[1])
    m = len(items)
    out, prev = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, (m - i) * p))
        out[k] = adj
        prev = adj
    return out


def cochran_q(mat: np.ndarray) -> tuple[float, float, int]:
    """
    Cochran's Q — 3개 이상 대응 조건의 이분형 결과가 모두 같은지 검정.
    mat: (N문항 × k조건) 0/1 배열.
    Returns: (Q, p, df)

    ★ 왜 먼저 하는가: 쌍별 검정을 3번 하면 1종 오류가 부풀려진다.
      "전체가 같다" 를 먼저 기각해야 쌍별 비교가 정당해진다(사후검정 구조).
    """
    from scipy.stats import chi2
    mat = np.asarray(mat, dtype=int)
    N, k = mat.shape
    G = mat.sum(axis=0)          # 조건별 정답 수
    L = mat.sum(axis=1)          # 문항별 정답 조건 수
    T = mat.sum()
    denom = k * T - (L ** 2).sum()
    if denom == 0:
        return 0.0, 1.0, k - 1
    Q = (k - 1) * (k * (G ** 2).sum() - T ** 2) / denom
    return float(Q), float(chi2.sf(Q, k - 1)), k - 1


def boot_diff_ci(x: np.ndarray, y: np.ndarray, B: int = 5000,
                 seed: int = 42) -> tuple[float, float]:
    """
    대응표본 정확도 차이(y-x)의 95% 부트스트랩 신뢰구간.
    ★ 두 팔의 Wilson CI 를 눈으로 겹쳐 보는 것은 틀린 판정법이다(대응 구조를
      무시하므로 지나치게 보수적). 문항 단위로 재표집해 차이 자체의 CI 를 낸다.
    """
    rng = np.random.default_rng(seed)
    n = len(x)
    if n == 0:
        return (0.0, 0.0)
    idx = rng.integers(0, n, size=(B, n))
    d = y[idx].mean(axis=1) - x[idx].mean(axis=1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def pair_stats(res: pd.DataFrame, x: str, y: str, seed: int = 42) -> dict:
    """x → y 쌍 비교 한 세트."""
    ox, oy = res[f"{x}_ok"].to_numpy(bool), res[f"{y}_ok"].to_numpy(bool)
    b = int((~ox & oy).sum())
    c = int((ox & ~oy).sum())
    p = mcnemar_exact(b, c)
    lo, hi = boot_diff_ci(ox.astype(float), oy.astype(float), seed=seed)
    return {"pair": f"{x}→{y}", "x": x, "y": y, "n": len(res),
            "acc_x": float(ox.mean()), "acc_y": float(oy.mean()),
            "diff": float(oy.mean() - ox.mean()), "ci_lo": lo, "ci_hi": hi,
            "b": b, "c": c, "n_disc": b + c, "p": p,
            "min_b": min_b_for_sig(b + c)}


# ===========================================================================
# 컨텍스트 생성
# ===========================================================================
def _qa_context(row_s, row_i, train) -> str:
    """
    ★ eval_baseline.run() 의 포맷을 **한 글자도 다르지 않게** 복제한 것.
      바꾸면 llm_cache 키가 달라져 QA-RAG 를 전부 재과금한다.
    """
    return "\n\n".join(
        f"[참고자료 {j+1}] (유사도 {sc:.2f}, {train.iloc[ix]['domain_name']})\n"
        f"Q: {train.iloc[ix]['question']}\nA: {train.iloc[ix]['answer']}"
        for j, (sc, ix) in enumerate(zip(row_s, row_i)))


def _fused_cache_dir(qa_w: float, doc_w: float, top_k: int, doc_k: int) -> Path:
    """
    파라미터별로 캐시 폴더를 분리한다.
    ★ 가중치를 바꿨는데 옛 컨텍스트가 재사용되면, 바뀐 줄 알고 돌린 실험이
      사실은 옛 설정 그대로인 사고가 난다(_emb_cache_dir 버그와 같은 유형).
    """
    tag = f"qa{qa_w}_doc{doc_w}_k{top_k}_d{doc_k}"
    d = CFG.work_dir / "fused_ctx_cache" / tag
    d.mkdir(parents=True, exist_ok=True)
    return d


def build_fused_contexts(df, qa_hits_all, retriever, qa_weight=0.3, doc_weight=0.7,
                         top_k=8, doc_k=5, use_cache=True) -> list[str]:
    """
    Fused 컨텍스트를 문항 순서대로 생성. 검색은 GPU/BM25 를 쓰므로 순차 처리한다.
    디스크 캐시가 있어 중간에 끊겨도 재실행하면 이어서 진행된다.
    """
    import fuse
    from tqdm.auto import tqdm

    cdir = _fused_cache_dir(qa_weight, doc_weight, top_k, doc_k)
    out, n_hit = [], 0
    for i in tqdm(range(len(df)), desc="Fused 검색"):
        qid = str(df.at[i, "qa_id"])
        key = hashlib.sha256(qid.encode()).hexdigest()[:24]
        cp = cdir / f"{key}.txt"
        if use_cache and cp.exists():
            out.append(cp.read_text(encoding="utf-8"))
            n_hit += 1
            continue
        q = df.at[i, "question"]
        doc_hits = retriever.search(q, top_k=doc_k, mode="hybrid")
        items = fuse.fuse_evidence(q, qa_hits_all[i], doc_hits, top_k=top_k,
                                   qa_weight=qa_weight, doc_weight=doc_weight)
        ctx = fuse.build_context(items)
        cp.write_text(ctx, encoding="utf-8")
        out.append(ctx)
    print(f"  캐시 적중 {n_hit}/{len(df)}")
    return out


# ===========================================================================
# 사전 점검
# ===========================================================================
def preflight(retriever) -> None:
    """돌리기 전에 깨질 만한 것을 먼저 깬다 — 3시간 돌린 뒤 발견하는 것보다 낫다."""
    import inspect
    import fuse

    p = CFG.work_dir / "val_with_sim.parquet"
    if not p.exists():
        raise SystemExit("val_with_sim.parquet 없음 — leakage_analysis() 를 먼저 실행하세요.")

    sig = inspect.signature(fuse.fuse_evidence).parameters
    if "qa_weight" not in sig:
        raise SystemExit(
            "fuse.fuse_evidence 에 qa_weight 인자가 없습니다.\n"
            "→ 가중치 패치 셀(fuse.py 수정)을 먼저 실행하고 importlib.reload(fuse) 하세요.")

    if retriever is None:
        raise SystemExit("retriever=None — HybridRetriever 를 먼저 로드하세요.")
    if not getattr(retriever, "chunks", None):
        raise SystemExit("retriever.chunks 가 비어 있습니다 — 인덱스를 확인하세요.")
    print(f"[preflight] OK — 청크 {len(retriever.chunks):,} / "
          f"fuse 가중치 지원 O / val_with_sim O")


# ===========================================================================
# 메인
# ===========================================================================
def run(index, train, embed_model, retriever, n: int | None = 400,
        k_qa: int = 5, doc_k: int = 5, top_k: int = 8,
        qa_weight: float = 0.3, doc_weight: float = 0.7,
        exclude_near_dup: bool = True, seed: int = 42,
        client=None, workers: int = 6, use_cache: bool = True):
    """
    Returns: (결과 DataFrame, 요약 마크다운)

    n: 평가 문항 수. None 이면 전량.
       ★ Fused 팔은 문항당 검색이 1~3초 걸린다. 전량(1,000+)이면 검색만 30분+.
         먼저 n=30 으로 파이프라인을 확인하고, n=400 으로 본실험을 권장한다.
         `<0.80` 구간이 전체의 약 75% 이므로 n=400 이면 주 지표 표본이 ~300 이다.
    """
    import anthropic
    from tqdm.auto import tqdm

    preflight(retriever)
    client = client or anthropic.Anthropic()

    # ── 문항 선택 (eval_baseline 과 동일 규칙 → 캐시 적중) ──────────────
    val = pd.read_parquet(CFG.work_dir / "val_with_sim.parquet")
    df = val[val["q_type_name"] == "객관식"].copy()
    df["gold"] = df["answer"].map(parse_gold)
    n_bad = int(df["gold"].isna().sum())
    df = df[df["gold"].notna()].copy()
    if n_bad:
        print(f"[주의] 정답 파싱 실패 {n_bad}건 제외")

    n_dup = 0
    if exclude_near_dup:
        n_dup = int((df["max_sim"] >= 0.95).sum())
        df = df[df["max_sim"] < 0.95].copy()

    if n:
        df = df.sample(min(n, len(df)), random_state=seed)
    df = df.reset_index(drop=True)
    n_primary = int((df["max_sim"] < 0.80).sum())
    print(f"평가 {len(df):,}문항 (근접중복 {n_dup}건 제외) / "
          f"주 지표 `<0.80` 구간 {n_primary:,}문항 / 병렬 {workers}")

    # ── 1단계: QA 검색 일괄 처리 ────────────────────────────────────
    print("QA 검색 일괄 처리 중...")
    qv = embed_model.encode(df["question"].tolist(), batch_size=64,
                            normalize_embeddings=True, convert_to_numpy=True,
                            show_progress_bar=True).astype("float32")
    sims, idxs = index.search(qv, k_qa)
    qa_contexts = [_qa_context(s, i, train) for s, i in zip(sims, idxs)]
    # fuse 에 넘길 형식: [(row, sim), ...] — QA-RAG 팔과 **동일한** 히트를 쓴다.
    # 두 팔이 다른 QA 를 보면 "융합 효과"인지 "QA 검색 차이"인지 구분할 수 없다.
    qa_hits_all = [[(train.iloc[ix], float(sc)) for sc, ix in zip(s, i)]
                   for s, i in zip(sims, idxs)]

    # ── 2단계: Fused 컨텍스트 (순차 검색 + 디스크 캐시) ──────────────
    fused_contexts = build_fused_contexts(
        df, qa_hits_all, retriever, qa_weight=qa_weight, doc_weight=doc_weight,
        top_k=top_k, doc_k=doc_k, use_cache=use_cache)

    # ── 3단계: API 호출 병렬 ────────────────────────────────────────
    def ask(system: str, user: str):
        c = parse_choice(_call(client, system, user, max_tokens=512))
        if c is not None:
            return c, False
        c = parse_choice(_call(client, system, user, max_tokens=8, prefill=PREFILL))
        return c, True

    def one(t):
        i, q, qctx, fctx, gold = t
        a0, r0 = ask(SYSTEM_NORAG, f"[문제]\n{q}")
        a1, r1 = ask(SYSTEM_RAG, f"[참고자료]\n{qctx}\n\n[문제]\n{q}")
        a2, r2 = ask(SYSTEM_FUSED, f"[참고자료]\n{fctx}\n\n[문제]\n{q}")
        return {
            "qa_id": df.at[i, "qa_id"], "domain_name": df.at[i, "domain_name"],
            "max_sim": float(df.at[i, "max_sim"]), "gold": gold,
            "norag": a0, "qa_rag": a1, "fused": a2,
            "norag_ok": a0 == gold, "qa_rag_ok": a1 == gold, "fused_ok": a2 == gold,
            "norag_parsed": a0 is not None, "qa_rag_parsed": a1 is not None,
            "fused_parsed": a2 is not None,
            "norag_retry": r0, "qa_rag_retry": r1, "fused_retry": r2,
            "ctx_chars_qa": len(qctx), "ctx_chars_fused": len(fctx),
        }

    tasks = [(i, df.at[i, "question"], qa_contexts[i], fused_contexts[i],
              int(df.at[i, "gold"])) for i in range(len(df))]

    rows = []
    if workers <= 1:
        for t in tqdm(tasks, desc="3-arm"):
            rows.append(one(t))
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for r_ in tqdm(ex.map(one, tasks), total=len(tasks),
                           desc=f"3-arm ({workers} 병렬)"):
                rows.append(r_)

    res = pd.DataFrame(rows)
    md = summarize(res, n_dup=n_dup, qa_weight=qa_weight, doc_weight=doc_weight,
                   top_k=top_k, seed=seed)
    (CFG.work_dir / "3arm_ablation.md").write_text(md, encoding="utf-8")
    res.to_parquet(CFG.work_dir / "3arm_results.parquet", index=False)
    print("\n" + md)
    print(f"\n저장: {CFG.work_dir / '3arm_ablation.md'}")
    return res, md


# ===========================================================================
# 요약
# ===========================================================================
ARMS = ["norag", "qa_rag", "fused"]


def _sig(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def _fmt_p(p: float) -> str:
    """0.0000 으로 뭉개지 않는다 — p=1e-12 와 p=0.00004 는 다른 이야기다."""
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def _pair_table(sub: pd.DataFrame, seed: int, title: str) -> list[str]:
    """쌍별 McNemar + Holm 보정 표 한 덩어리."""
    if len(sub) == 0:
        return [f"### {title}", "", "_문항 없음_", ""]
    stats = {}
    for x, y in combinations(ARMS, 2):
        s = pair_stats(sub, x, y, seed=seed)
        stats[s["pair"]] = s
    adj = holm({k: v["p"] for k, v in stats.items()})

    L = [f"### {title} (n={len(sub):,})", "",
         "| 비교 | 정확도 변화 | 차이 95% CI | b(살림) | c(죽임) | p | Holm p | |",
         "|---|---|---|---:|---:|---:|---:|:--|"]
    for key, s in stats.items():
        L.append(
            f"| {s['x']} → {s['y']} | {s['acc_x']:.1%} → {s['acc_y']:.1%} "
            f"({s['diff']:+.1%}p) | [{s['ci_lo']:+.1%}, {s['ci_hi']:+.1%}] | "
            f"{s['b']} | {s['c']} | {_fmt_p(s['p'])} | {_fmt_p(adj[key])} | "
            f"{_sig(adj[key])} |")
    L.append("")

    # 검정력 주석 — 유의하지 않은 쌍에 대해 "표본 부족"인지 알려준다
    weak = [s for k, s in stats.items() if adj[k] >= 0.05 and s["n_disc"] > 0]
    for s in weak:
        if s["min_b"] is None:
            L.append(f"> ⚠️ {s['x']}→{s['y']}: 불일치 쌍이 {s['n_disc']}개뿐이라 "
                     f"**한쪽이 전승해도 유의할 수 없다**. 검정력 부족이지 "
                     f"'차이 없음'의 근거가 아니다 — 문항 수를 늘려야 한다.")
        else:
            L.append(f"> {s['x']}→{s['y']}: 불일치 쌍 {s['n_disc']}개 중 {s['b']}건 우세. "
                     f"이 표본에서 유의해지려면 {s['min_b']}건 이상이어야 했다.")
    if weak:
        L.append("")
    return L


def summarize(res: pd.DataFrame, n_dup: int = 0, n_options: float = 5.0,
              qa_weight: float = 0.3, doc_weight: float = 0.7,
              top_k: int = 8, seed: int = 42) -> str:
    N = len(res)
    chance = 1.0 / n_options
    mat = res[[f"{a}_ok" for a in ARMS]].to_numpy(int)
    Q, pq, dfq = cochran_q(mat)

    L = ["# 객관식 정량평가 — No-RAG vs QA-RAG vs Fused-RAG", "",
         f"- 평가 문항 **{N:,}개** (Validation 객관식, 근접중복 ≥0.95 {n_dup}건 제외)",
         "- 완전 대응표본: 동일 문항을 세 조건에 모두 적용",
         f"- Fused 구성: 3-way RRF hybrid(리랭커 없음) + QA {qa_weight}:원천 {doc_weight}, top-{top_k}",
         f"- 무작위 기준선 {chance:.0%} ({n_options:.0f}지선다)",
         "- **주 평가지표(사전 지정): `<0.80` 일반화 구간의 No-RAG 대비 개선**", "",
         "## 1. 전체 정확도", "",
         "| 조건 | 정확도 | 95% CI (Wilson) | 파싱률 |",
         "|---|---:|---|---:|"]
    for a in ARMS:
        kk = int(res[f"{a}_ok"].sum())
        lo, hi = wilson_ci(kk, N)
        pr = res[f"{a}_parsed"].mean() if f"{a}_parsed" in res else 1.0
        L.append(f"| {ARM_SPEC[a][0]} | {kk/N:.1%} | [{lo:.1%}, {hi:.1%}] | {pr:.1%} |")
    L += ["",
          f"**Cochran's Q = {Q:.2f}, df={dfq}, p = {pq:.4g}** "
          f"— 세 조건의 정확도가 모두 같다는 귀무가설을 "
          f"{'기각한다. 아래 쌍별 사후검정이 정당하다.' if pq < 0.05 else '기각하지 못한다. 쌍별 결과는 탐색적으로만 해석한다.'}",
          ""]

    # 건전성 경고
    accs = [res[f"{a}_ok"].mean() for a in ARMS]
    if min(accs) < chance:
        L += ["> ⛔ **무작위 기준선 이하 — 측정 오류를 의심할 것.** "
              "`diagnose_mcq.run_all(res)` 로 모델 원문을 확인하세요.", ""]
    prs = [res[f"{a}_parsed"].mean() for a in ARMS]
    if min(prs) < 0.98:
        both = res[res.norag_parsed & res.qa_rag_parsed & res.fused_parsed]
        L += [f"> ⚠️ 파싱률 최저 {min(prs):.1%} — 미응답이 오답으로 집계되어 과소평가됩니다.",
              "", "| 세 조건 모두 응답한 문항만 | 문항 | No-RAG | QA-RAG | Fused |",
              "|---|---:|---:|---:|---:|",
              f"| — | {len(both):,} | {both.norag_ok.mean():.1%} | "
              f"{both.qa_rag_ok.mean():.1%} | {both.fused_ok.mean():.1%} |", ""]

    # 2. 주 평가지표
    primary = res[res.max_sim < 0.80]
    L += ["## 2. 주 평가지표 ★ — `<0.80` 일반화 구간", "",
          "이 구간의 문항은 Training QA 어디에도 유사한 것이 없다. 여기서 개선이",
          "유지되어야 그 이득이 '훈련 데이터 조회'가 아닌 **실제 검색 효과**다.", ""]
    L += _pair_table(primary, seed, "일반화 구간 (max_sim < 0.80)")

    if len(primary):
        pq2 = cochran_q(primary[[f"{a}_ok" for a in ARMS]].to_numpy(int))
        L += [f"Cochran's Q = {pq2[0]:.2f}, p = {pq2[1]:.4g}", ""]

    # 3. 전체 구간 쌍별
    L += ["## 3. 전체 구간 쌍별 비교 (참고)", ""]
    L += _pair_table(res, seed, "전체")

    # 4. 구간별 분해
    L += ["## 4. 유사도 구간별 분해 (탐색적)", "",
          "| 구간 | 문항 | No-RAG | QA-RAG | Fused | QA−No | Fused−No | Fused−QA |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for lo, hi, lab in [(0.90, 0.95, "0.90–0.95 같은 주제"),
                        (0.80, 0.90, "0.80–0.90 관련 주제"),
                        (0.00, 0.80, "**<0.80 일반화 ★**")]:
        s_ = res[(res.max_sim >= lo) & (res.max_sim < hi)]
        if len(s_) == 0:
            continue
        a0, a1, a2 = (s_.norag_ok.mean(), s_.qa_rag_ok.mean(), s_.fused_ok.mean())
        L.append(f"| {lab} | {len(s_):,} | {a0:.1%} | {a1:.1%} | {a2:.1%} | "
                 f"{a1-a0:+.1%}p | {a2-a0:+.1%}p | {a2-a1:+.1%}p |")

    # 5. 진료과별
    L += ["", "## 5. 진료과별 (n≥20)", "",
          "| 진료과 | 문항 | No-RAG | QA-RAG | Fused | Fused−No |",
          "|---|---:|---:|---:|---:|---:|"]
    g = res.groupby("domain_name").agg(n=("gold", "size"),
                                       a0=("norag_ok", "mean"),
                                       a1=("qa_rag_ok", "mean"),
                                       a2=("fused_ok", "mean"))
    g = g[g.n >= 20].assign(d=lambda d: d.a2 - d.a0).sort_values("d", ascending=False)
    for dom, r in g.iterrows():
        L.append(f"| {dom} | {int(r.n):,} | {r.a0:.1%} | {r.a1:.1%} | {r.a2:.1%} | "
                 f"{r['d']:+.1%}p |")

    # 6. 해석
    if len(primary):
        s_nf = pair_stats(primary, "norag", "fused", seed=seed)
        s_nq = pair_stats(primary, "norag", "qa_rag", seed=seed)
        adjp = holm({"nf": s_nf["p"], "nq": s_nq["p"],
                     "qf": pair_stats(primary, "qa_rag", "fused", seed=seed)["p"]})
        ok_f = adjp["nf"] < 0.05 and s_nf["diff"] > 0
        ok_q = adjp["nq"] < 0.05 and s_nq["diff"] > 0
        verdict = ("**충족**" if ok_f else "**미충족**")
        L += ["", "## 6. 결론", "",
              f"- 1차 목표(No-RAG 대비 개선의 통계적 유의성): 전체 Cochran's Q p={pq:.4g}",
              f"- 핵심 성공 조건(`<0.80` 구간 개선 유지): {verdict}",
              f"  - No-RAG → Fused: {s_nf['diff']:+.1%}p "
              f"[{s_nf['ci_lo']:+.1%}, {s_nf['ci_hi']:+.1%}], Holm p={_fmt_p(adjp['nf'])}",
              f"  - No-RAG → QA-RAG: {s_nq['diff']:+.1%}p "
              f"[{s_nq['ci_lo']:+.1%}, {s_nq['ci_hi']:+.1%}], Holm p={_fmt_p(adjp['nq'])}", ""]
        if not ok_f and not ok_q:
            L += ["> 일반화 구간에서 유의한 개선이 확인되지 않았다. 이 경우 결과를",
                  "> 감추지 말고 '검색이 이 구간에서 아직 근거를 못 찾는다'로 정직하게",
                  "> 보고하고, 검색 평가(Hit@8)와 대조해 원인이 검색인지 생성인지 분리한다.", ""]
        elif ok_f and not ok_q:
            L += ["> QA 단독으로는 일반화 구간에서 이득이 없고, 원천데이터를 융합했을 때",
                  "> 비로소 유의한 개선이 나타났다. 원천 코퍼스 구축의 정당성을 뒷받침한다.", ""]

    L += ["## 읽는 법", "",
          "- b = 앞 조건이 틀리고 뒤 조건이 맞은 문항 수(개선), c = 그 반대(퇴행).",
          "  McNemar 는 두 조건이 갈린 문항만 본다 — 둘 다 맞거나 둘 다 틀린 문항은",
          "  난이도 정보만 있고 조건 간 차이 정보가 없기 때문이다.",
          "- 차이 CI 가 0을 포함하면, 부호가 +여도 개선을 주장할 수 없다.",
          "- Holm p 를 보고 판단한다. 보정 전 p 는 비교를 3번 했다는 사실을 반영하지 않는다.", ""]
    return "\n".join(L)


# ===========================================================================
# 발표용 그림 (한글 폰트 문제를 피하려고 라벨은 영문)
# ===========================================================================
def plot(res: pd.DataFrame, out: str | Path | None = None):
    """구간별 3-arm 정확도 막대그래프 + Wilson CI. 발표 슬라이드용."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bands = [(0.90, 0.95, "0.90-0.95"), (0.80, 0.90, "0.80-0.90"),
             (0.00, 0.80, "<0.80 (primary)")]
    bands = [(lo, hi, lab) for lo, hi, lab in bands
             if len(res[(res.max_sim >= lo) & (res.max_sim < hi)])]
    labels = ["Overall"] + [b[2] for b in bands]
    subs = [res] + [res[(res.max_sim >= lo) & (res.max_sim < hi)] for lo, hi, _ in bands]

    fig, ax = plt.subplots(figsize=(9, 4.6))
    w, colors = 0.26, ["#9e9e9e", "#1565c0", "#2e7d32"]
    names = ["No-RAG", "QA-RAG", "Fused-RAG"]
    for j, a in enumerate(ARMS):
        vals, errs = [], [[], []]
        for s in subs:
            kk, nn = int(s[f"{a}_ok"].sum()), len(s)
            p = kk / nn if nn else 0
            lo_, hi_ = wilson_ci(kk, nn)
            vals.append(p)
            errs[0].append(p - lo_)
            errs[1].append(hi_ - p)
        xs = np.arange(len(subs)) + (j - 1) * w
        ax.bar(xs, vals, w, label=names[j], color=colors[j])
        ax.errorbar(xs, vals, yerr=errs, fmt="none", ecolor="#333", capsize=3, lw=1)
    ax.axhline(0.2, ls="--", c="#c62828", lw=1)
    ax.text(len(subs) - 0.5, 0.21, "chance (20%)", color="#c62828", fontsize=8)
    ax.set_xticks(range(len(subs)))
    ax.set_xticklabels([f"{l}\n(n={len(s)})" for l, s in zip(labels, subs)], fontsize=9)
    ax.set_ylabel("MCQ accuracy")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = Path(out) if out else CFG.work_dir / "3arm_accuracy.png"
    fig.savefig(out, dpi=200)
    print(f"저장: {out}")
    return out
