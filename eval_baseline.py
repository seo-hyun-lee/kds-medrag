"""
객관식 정량평가 — No-RAG 베이스라인 vs QA-RAG (대응표본).

설계 포인트
1. **대응(paired) 설계**: 같은 문항을 두 조건에 모두 돌린다. 독립표본보다 훨씬
   검정력이 높고, McNemar 검정으로 차이의 유의성을 바로 말할 수 있다.
2. **유사도 구간별 분해**: leakage_analysis 가 만든 max_sim 을 붙여서
   "RAG 이득이 근접 문항에서만 나오는지, 일반화 구간에서도 나오는지"를 본다.
   ★ 이게 이 평가의 핵심 결과. 전체 정확도 하나보다 훨씬 강하다.
3. **디스크 캐시**: 재실행해도 재과금 없음.

Colab 사용:
    import eval_baseline, importlib; importlib.reload(eval_baseline)
    from eval_baseline import run
    res = run(index, train, embed_model, n=None)     # n=None 이면 전량
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from config import CFG

MODEL = "claude-haiku-4-5-20251001"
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
        # ★ TypeError 도 잡는 이유: temperature 미지원은 두 경로로 나타난다.
        #   - BadRequestError : 서버가 400 으로 거부 (모델별 제약)
        #   - TypeError       : SDK 가 인자 자체를 안 받아 클라이언트에서 먼저 차단
        #   후자를 놓치면 자가복구가 작동하지 않고 실행 전체가 죽는다.
        if "temperature" in str(e) and "temperature" in kw:
            _NO_TEMPERATURE.add(model)
            kw.pop("temperature")
            return client.messages.create(**kw)
        raise

# 모델이 추론을 하려는 성향을 억지로 막으면 태그에 도달하기 전에 잘린다.
# 짧은 추론을 허용하되, 마지막 줄에 태그를 반드시 두게 한다.
_FORMAT = """
핵심 근거를 3문장 이내로 간단히 정리한 뒤, 마지막 줄에 반드시 아래 형식으로 답하세요.
<answer>번호</answer>"""

SYSTEM_NORAG = "당신은 한국 의사 국가고시 수준의 의학 객관식 문제를 푸는 시스템입니다." + _FORMAT

SYSTEM_RAG = ("당신은 한국 의사 국가고시 수준의 의학 객관식 문제를 푸는 시스템입니다.\n"
              "[참고자료]는 유사한 과거 의학 질의응답 사례입니다. 참고하되 맹신하지 말고, "
              "반드시 [문제]의 보기 중 하나를 고르세요." + _FORMAT)

# 파싱 실패 시 재시도용: assistant 턴을 <answer> 로 미리 채워 즉답을 강제한다.
PREFILL = "<answer>"


# ---------------------------------------------------------------------------
def parse_choice(text: str) -> int | None:
    """
    모델 출력에서 보기 번호 추출 — **엄격 파싱**.

    이전 버전은 아무 자리의 숫자나 집는 폴백이 있었는데, 응답이 잘렸을 때
    본문 속 나이·수치(48세, 2.5cm)를 답으로 오인해 무작위 이하의 정확도를
    만들어냈다. 못 읽으면 None 을 돌려주고, 호출부가 별도로 집계한다.
    """
    m = re.search(r"<answer>\s*([1-9])\s*(?:</answer>|$)", text.strip())
    if m:
        return int(m.group(1))
    m = re.search(r"<answer>\s*([1-9])", text)      # 닫는 태그가 잘린 경우
    if m:
        return int(m.group(1))
    tail = text.strip()[-30:]                        # 마지막 줄의 단독 번호만 허용
    m = re.search(r"(?:^|\n)\s*([1-9])\s*[\).]?\s*$", tail)
    return int(m.group(1)) if m else None


def parse_gold(answer: str) -> int | None:
    """정답 문자열에서 보기 번호 추출. 예: '2) 엽상종양' -> 2"""
    s = str(answer).strip()
    m = re.match(r"\s*\(?([1-9])\s*[\)\.\,]", s)
    if m:
        return int(m.group(1))
    if s and s[0].isdigit():
        return int(s[0])
    return None


# ---------------------------------------------------------------------------
def _call(client, system: str, user: str, max_tokens: int = 512,
          prefill: str | None = None) -> str:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # max_tokens / prefill 을 키에 넣지 않으면, 설정을 바꿔도 옛 잘린 응답이 재사용된다.
    key = hashlib.sha256(
        json.dumps({"m": MODEL, "s": system, "u": user, "mt": max_tokens, "pf": prefill},
                   ensure_ascii=False).encode()
    ).hexdigest()[:24]
    cp = CACHE_DIR / f"{key}.json"
    if cp.exists():
        return json.loads(cp.read_text(encoding="utf-8"))["text"]

    import time, random
    import anthropic
    msgs = [{"role": "user", "content": user}]
    if prefill:
        msgs.append({"role": "assistant", "content": prefill})
    for attempt in range(6):
        try:
            r = _create(client, model=MODEL, max_tokens=max_tokens,
                        temperature=0.0, system=system, messages=msgs)
            break
        except (anthropic.RateLimitError, anthropic.InternalServerError,
                anthropic.APIConnectionError, anthropic.APITimeoutError):
            if attempt == 5:
                raise
            time.sleep(2 * 2 ** attempt + random.uniform(0, 1))
    text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    if prefill:
        text = prefill + text          # 프리필은 응답에 포함되지 않으므로 붙여준다
    cp.write_text(json.dumps({"text": text}, ensure_ascii=False), encoding="utf-8")
    return text


# ---------------------------------------------------------------------------
def mcnemar(b: int, c: int) -> tuple[float, str]:
    """
    대응표본 이항검정 (McNemar 정확검정).
      b = No-RAG 오답 & RAG 정답  (RAG 덕분에 맞춘 수)
      c = No-RAG 정답 & RAG 오답  (RAG 때문에 틀린 수)
    """
    n = b + c
    if n == 0:
        return 1.0, "불일치 쌍 없음"
    try:
        from scipy.stats import binomtest
        p = binomtest(b, n, 0.5).pvalue
    except Exception:
        from math import comb
        p = min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)
    return p, f"b={b} (RAG가 살림) / c={c} (RAG가 죽임), p={p:.4g}"


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 신뢰구간 — 정규근사보다 소표본에서 안정적."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ---------------------------------------------------------------------------
def run(index, train, embed_model, n: int | None = None,
        k: int = 5, exclude_near_dup: bool = True, client=None, workers: int = 6):
    """
    workers: API 호출 병렬 수. 6이면 순차 대비 약 5배 빠르다.
             429(rate limit)가 자주 뜨면 3으로 낮출 것 (재시도는 자동).

    Returns: (결과 DataFrame, 요약 마크다운 문자열)
    """
    import anthropic
    from qa_index_split import retrieve, format_context
    from tqdm.auto import tqdm

    client = client or anthropic.Anthropic()

    simp = CFG.work_dir / "val_with_sim.parquet"
    if not simp.exists():
        raise SystemExit("val_with_sim.parquet 없음 — leakage_analysis() 를 먼저 실행하세요.")
    val = pd.read_parquet(simp)
    df = val[val["q_type_name"] == "객관식"].copy()

    df["gold"] = df["answer"].map(parse_gold)
    n_bad = int(df["gold"].isna().sum())
    df = df[df["gold"].notna()].copy()
    if n_bad:
        print(f"[주의] 정답 파싱 실패 {n_bad}건 제외 — answer 형식을 확인하세요")

    n_dup = 0
    if exclude_near_dup:
        n_dup = int((df["max_sim"] >= 0.95).sum())
        df = df[df["max_sim"] < 0.95].copy()

    if n:
        df = df.sample(min(n, len(df)), random_state=42)
    df = df.reset_index(drop=True)
    print(f"평가 {len(df):,}문항 (근접중복 {n_dup}건 제외) / 병렬 {workers}")

    def ask(system: str, user: str) -> tuple[int | None, bool]:
        """(선택번호, 재시도여부). 태그를 못 읽으면 프리필로 즉답을 강제해 한 번 더 시도."""
        c = parse_choice(_call(client, system, user, max_tokens=512))
        if c is not None:
            return c, False
        c = parse_choice(_call(client, system, user, max_tokens=8, prefill=PREFILL))
        return c, True

    # ── 1단계: 검색을 먼저 일괄 처리 ────────────────────────────────
    # 문항마다 encode 를 한 번씩 부르면 GPU 왕복이 1,118번 생긴다.
    # 전체를 한 번에 인코딩하고 FAISS 도 배치 검색하면 30초면 끝난다.
    print("검색 일괄 처리 중...")
    qs = df["question"].tolist()
    qv = embed_model.encode(qs, batch_size=64, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=True).astype("float32")
    sims, idxs = index.search(qv, k)
    contexts = []
    for row_s, row_i in zip(sims, idxs):
        contexts.append("\n\n".join(
            f"[참고자료 {j+1}] (유사도 {sc:.2f}, {train.iloc[ix]['domain_name']})\n"
            f"Q: {train.iloc[ix]['question']}\nA: {train.iloc[ix]['answer']}"
            for j, (sc, ix) in enumerate(zip(row_s, row_i))))

    # ── 2단계: API 호출만 병렬 처리 ─────────────────────────────────
    # 디스크 캐시는 키별 개별 파일이라 스레드 충돌이 없고, SDK 클라이언트도 스레드 안전하다.
    def one(args):
        i, q, ctx, gold, qa_id, dom, msim = args
        a_n, rt_n = ask(SYSTEM_NORAG, f"[문제]\n{q}")
        a_r, rt_r = ask(SYSTEM_RAG, f"[참고자료]\n{ctx}\n\n[문제]\n{q}")
        return {"qa_id": qa_id, "domain_name": dom, "max_sim": msim, "gold": gold,
                "norag": a_n, "rag": a_r,
                "norag_ok": a_n == gold, "rag_ok": a_r == gold,
                "norag_parsed": a_n is not None, "rag_parsed": a_r is not None,
                "norag_retry": rt_n, "rag_retry": rt_r}

    tasks = [(i, df.at[i, "question"], contexts[i], int(df.at[i, "gold"]),
              df.at[i, "qa_id"], df.at[i, "domain_name"], df.at[i, "max_sim"])
             for i in range(len(df))]

    rows = []
    if workers <= 1:
        for t in tqdm(tasks, desc="No-RAG + RAG"):
            rows.append(one(t))
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for r_ in tqdm(ex.map(one, tasks), total=len(tasks),
                           desc=f"No-RAG + RAG ({workers} 병렬)"):
                rows.append(r_)

    res = pd.DataFrame(rows)
    md = summarize(res, n_dup)
    out = CFG.work_dir / "baseline_ablation.md"
    out.write_text(md, encoding="utf-8")
    res.to_parquet(CFG.work_dir / "baseline_results.parquet", index=False)
    print("\n" + md)
    print(f"\n저장: {out}")
    return res, md


# ---------------------------------------------------------------------------
def summarize(res: pd.DataFrame, n_dup: int = 0, n_options: float = 5.0) -> str:
    N = len(res)
    kn, kr = int(res.norag_ok.sum()), int(res.rag_ok.sum())
    lo_n, hi_n = wilson_ci(kn, N)
    lo_r, hi_r = wilson_ci(kr, N)
    b = int((~res.norag_ok & res.rag_ok).sum())
    c = int((res.norag_ok & ~res.rag_ok).sum())
    p, detail = mcnemar(b, c)

    pn = res["norag_parsed"].mean() if "norag_parsed" in res else 1.0
    pr = res["rag_parsed"].mean() if "rag_parsed" in res else 1.0
    chance = 1.0 / n_options

    L = ["# 객관식 정량평가 — No-RAG vs QA-RAG", "",
         f"- 평가 문항 {N:,}개 (Validation 객관식, 근접중복 ≥0.95 {n_dup}건 제외)",
         "- 대응표본 설계: 동일 문항을 두 조건에 모두 적용",
         f"- 무작위 기준선 {chance:.0%} ({n_options:.0f}지선다)", "",
         "| 조건 | 정확도 | 95% CI | 응답 파싱률 |",
         "|---|---:|---|---:|",
         f"| ① No-RAG (베이스라인) | {kn/N:.1%} | [{lo_n:.1%}, {hi_n:.1%}] | {pn:.1%} |",
         f"| ② QA-RAG (top-5) | {kr/N:.1%} | [{lo_r:.1%}, {hi_r:.1%}] | {pr:.1%} |",
         f"| **차이** | **{(kr-kn)/N:+.1%}p** | McNemar {detail} | |", ""]

    # 측정 건전성 경고 — 무작위 이하이거나 미응답이 많으면 결과를 신뢰하지 않는다
    if min(kn, kr) / N < chance:
        L += ["> ⛔ **무작위 기준선 이하 — 측정 오류를 의심할 것.**",
              "> `diagnose_mcq.run_all(res)` 로 모델 원문을 확인하세요.", ""]
    if min(pn, pr) < 0.98:
        L += [f"> ⚠️ 파싱률 {min(pn, pr):.1%} — 미응답이 오답으로 집계되어 정확도가 과소평가됩니다.",
              "> 아래 '응답한 문항만' 표를 함께 보세요.", ""]
        both = res[res.norag_parsed & res.rag_parsed]
        if len(both):
            L += ["| 두 조건 모두 응답한 문항만 | 문항 | No-RAG | RAG |",
                  "|---|---:|---:|---:|",
                  f"| — | {len(both):,} | {both.norag_ok.mean():.1%} | {both.rag_ok.mean():.1%} |", ""]

    L += ["## 유사도 구간별 분해 ★", "",
          "| 구간 | 문항 | No-RAG | RAG | 차이 |", "|---|---:|---:|---:|---:|"]
    for lo, hi, lab in [(0.90, 0.95, "0.90–0.95 같은 주제"),
                        (0.80, 0.90, "0.80–0.90 관련 주제"),
                        (0.00, 0.80, "<0.80 일반화 구간")]:
        s_ = res[(res.max_sim >= lo) & (res.max_sim < hi)]
        if len(s_) == 0:
            continue
        an, ar = s_.norag_ok.mean(), s_.rag_ok.mean()
        L.append(f"| {lab} | {len(s_):,} | {an:.1%} | {ar:.1%} | {ar-an:+.1%}p |")

    L += ["", "## 진료과별 (n≥20만)", "",
          "| 진료과 | 문항 | No-RAG | RAG | 차이 |", "|---|---:|---:|---:|---:|"]
    g = res.groupby("domain_name").agg(n=("gold", "size"),
                                       norag=("norag_ok", "mean"),
                                       rag=("rag_ok", "mean"))
    g = g[g.n >= 20].assign(diff=lambda d: d.rag - d.norag).sort_values("diff", ascending=False)
    for dom, r in g.iterrows():
        L.append(f"| {dom} | {int(r.n):,} | {r.norag:.1%} | {r.rag:.1%} | {r['diff']:+.1%}p |")

    L += ["", "## 읽는 법", "",
          "`<0.80` 일반화 구간에서도 RAG 이득이 유지되면, 그 이득은 근접 문항 조회가",
          "아니라 실제 검색 효과다. 반대로 이득이 고유사도 구간에만 몰려 있으면",
          "정직하게 그렇게 보고하고 원천데이터 보강의 근거로 삼는다.", ""]
    return "\n".join(L)
