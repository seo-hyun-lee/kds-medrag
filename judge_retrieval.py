"""
검색 결과 관련성 판정 — 어휘 중첩(hit) 대신 의미 기반 LLM 판정.

배경: eval_retrieval.py의 hit = (정답 단어 ∩ 청크 단어)/정답 단어 수 ≥ 0.5는
"디설피람" vs "Disulfiram", "전립선" vs "전립샘" 같이 의미는 같은데 글자가
다른 경우를 전부 0점 처리한다. B티어(영문 68%)가 커질수록 이 문제가 커진다.
(정지윤님 진단 — eval_retrieval.py의 tau 기반 proxy 지표는 학계에서도 알려진
한계를 가진 방식이고, 우리 데이터가 한국어+영문 혼재라 그 한계가 유독 크게
드러난 것.)

이 스크립트는 두 단계로 쓴다:

  1) validate — 사람이 라벨링한 manual_eval.csv와 LLM 판정을 대조해서
     LLM 판정을 믿어도 되는지 먼저 확인한다. (TREC/RAGAS/ARES가 쓰는 것과
     같은 "LLM-as-judge를 인간 라벨과 대조 검증" 방식.)

         python judge_retrieval.py validate --csv data/work/manual_eval.csv

  2) eval — validate에서 충분히 신뢰할 만하다고 나오면, 그 판정기로
     n=100~200 규모 재평가를 돌린다. bm25/dense/hybrid/hybrid_rerank를
     같은 방식으로 비교할 수 있다.

         python judge_retrieval.py eval --n 150 --split Training --modes bm25 dense hybrid hybrid_rerank

라벨 기준 (정지윤님이 정한 것과 동일하게 고정):
    2 = 직접 관련: 이 청크만으로 질문에 답할 수 있음
    1 = 부분 관련: 답의 일부를 뒷받침하거나 배경지식 제공
    0 = 무관: 같은 질병/장기를 다뤄도 질문이 묻는 것과 다름
    ★ 언어는 판단 기준이 아니다 — 영문 청크도 내용이 맞으면 그대로 2점.

Recall@k는 label≥1을 히트로 본다. nDCG는 label(0/1/2)을 그대로 등급형
relevance로 써서 계산한다 — 이진 hit보다 nDCG 본래 설계 의도에 맞는
쓰임이다 (nDCG는 애초에 "얼마나 관련 있는지"의 정도를 반영하도록 만들어짔다).

필요 패키지: pip install anthropic scikit-learn --break-system-packages
환경변수 ANTHROPIC_API_KEY 필요.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from config import CFG
from retrieve import HybridRetriever, MODES

MODEL = "claude-sonnet-5"

JUDGE_PROMPT = """다음은 의료 질문과, 검색으로 찾아온 청크(참고자료) 하나입니다.
이 청크가 질문에 답하는 데 얼마나 관련 있는지 아래 기준으로 판정하세요.

2 = 직접 관련: 이 청크만으로 질문에 답할 수 있다
1 = 부분 관련: 답의 일부를 뒷받침하거나 배경지식을 제공한다
0 = 무관: 같은 질병/장기를 다루더라도 질문이 실제로 묻는 것과는 다르다

★ 청크가 영문이어도 내용이 맞으면 그대로 2점을 주세요. 언어는 판단 기준이
아니고, 오직 의미상 관련 있는지만 보세요. 표기가 다른 동의어(예: 전립선/전립샘,
한글 약물명/영문 성분명)도 같은 의미면 관련 있는 것으로 취급하세요.

질문: {question}
정답(참고용, 이것과 글자가 같아야 하는 게 아니라 주제 판단용): {answer}
청크: {chunk}

숫자 하나만(0, 1, 또는 2) 답하세요. 다른 설명은 쓰지 마세요."""

_MAX_RETRIES = 5
_incompatible_params: dict[str, set[str]] = {}
_param_lock = threading.Lock()


def _status_code(exc: Exception) -> int | None:
    return getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)


def _call_with_healing(client, **kwargs) -> str:
    model = kwargs.get("model", "")
    with _param_lock:
        for p in _incompatible_params.get(model, ()):
            kwargs.pop(p, None)
    last_exc = None
    for attempt in range(_MAX_RETRIES):
        try:
            resp = client.messages.create(**kwargs)
            return "".join(b.text for b in resp.content if b.type == "text").strip()
        except Exception as e:
            last_exc = e
            status = _status_code(e)
            msg = str(e)
            if status == 400:
                hit = False
                for p in ("temperature", "top_p", "top_k"):
                    if p in kwargs and p in msg:
                        with _param_lock:
                            _incompatible_params.setdefault(model, set()).add(p)
                        kwargs.pop(p, None)
                        hit = True
                        break
                if hit:
                    continue
                raise
            if status == 429 or (status and status >= 500) or status is None:
                time.sleep(min(2 ** attempt, 30))
                continue
            raise
    raise RuntimeError(f"{_MAX_RETRIES}회 재시도 후에도 실패 ({model}): {last_exc}")


_DIGIT_RE = re.compile(r"[012]")


def judge_one(client, question: str, answer: str, chunk: str) -> int | None:
    text = _call_with_healing(
        client, model=MODEL, max_tokens=10,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(
            question=question, answer=answer, chunk=chunk[:1500])}],
    )
    m = _DIGIT_RE.search(text)
    return int(m.group()) if m else None


def _judge_batch(pairs: list[tuple], workers: int = 8) -> dict:
    """pairs: [(key, question, answer, chunk_text), ...] -> {key: label}"""
    import anthropic
    client = anthropic.Anthropic()
    out: dict = {}
    lock = threading.Lock()

    def work(item):
        key, q, a, c = item
        label = judge_one(client, q, a, c)
        with lock:
            out[key] = label

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(work, p) for p in pairs]
        n_done, n_fail = 0, 0
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as e:
                n_fail += 1
            n_done += 1
            if n_done % 20 == 0 or n_done == len(pairs):
                print(f"\r판정 진행: {n_done}/{len(pairs)} (실패 {n_fail})", end="", flush=True)
    print()
    return out


# ---------------------------------------------------------------------------
def cmd_validate(args):
    df = pd.read_csv(args.csv)
    human_col = args.human_col
    if human_col not in df.columns:
        # label_person1/2가 일치하는 행만 정답으로 쓰고, 불일치 행은 스킵
        if {"label_person1", "label_person2"}.issubset(df.columns):
            print(f"'{human_col}' 없음 — label_person1==label_person2인 행만 정답으로 사용")
            df = df.dropna(subset=["label_person1", "label_person2"])
            df = df[df["label_person1"] == df["label_person2"]].copy()
            df[human_col] = df["label_person1"]
        else:
            raise SystemExit(f"[오류] '{human_col}' 컬럼도 없고 label_person1/2도 없습니다.")
    df = df.dropna(subset=[human_col])
    print(f"검증 대상: {len(df):,}행")

    pairs = [(i, r["question"], r["answer"], r["chunk_text"]) for i, r in df.iterrows()]
    labels = _judge_batch(pairs, workers=args.workers)
    df["llm_label"] = df.index.map(labels.get)
    df = df.dropna(subset=["llm_label"])
    df["llm_label"] = df["llm_label"].astype(int)
    df[human_col] = df[human_col].astype(int)

    from sklearn.metrics import cohen_kappa_score
    acc = (df["llm_label"] == df[human_col]).mean()
    kappa_raw = cohen_kappa_score(df[human_col], df["llm_label"])
    kappa_w = cohen_kappa_score(df[human_col], df["llm_label"], weights="quadratic")
    print(f"\n판정 가능 {len(df):,}행")
    print(f"정확히 일치: {acc:.1%}")
    print(f"Cohen's kappa (단순): {kappa_raw:.3f}")
    print(f"Cohen's kappa (가중, quadratic): {kappa_w:.3f}   ← 등급형(0/1/2)이라 이걸 기준으로 볼 것")
    print("\n혼동행렬 (행=사람, 열=LLM):")
    print(pd.crosstab(df[human_col], df["llm_label"]))

    out = args.csv.with_name(args.csv.stem + "_llm_checked.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n저장: {out}")
    if kappa_w >= 0.6:
        print("\n가중 kappa ≥ 0.6 — LLM 판정기를 믿고 eval로 넘어가도 됩니다.")
        print(f"  python judge_retrieval.py eval --n 150 --split Training "
              f"--modes bm25 dense hybrid hybrid_rerank")
    else:
        print("\n가중 kappa < 0.6 — 아직 못 믿을 수준입니다. 불일치 행(위 크로스탭에서 "
              "대각선 밖)을 몇 개 눈으로 보고 프롬프트를 조정하거나, 사람 라벨 기준을 "
              "다시 맞춰야 합니다.")


# ---------------------------------------------------------------------------
def _dcg(labels: list[int]) -> float:
    return sum((2 ** rel - 1) / math.log2(rank + 2) for rank, rel in enumerate(labels))


def _ndcg_at_k(ranked_labels: list[int], k: int) -> float:
    dcg = _dcg(ranked_labels[:k])
    ideal = _dcg(sorted(ranked_labels, reverse=True)[:k])
    return dcg / ideal if ideal > 0 else 0.0


def cmd_eval(args):
    qa = pd.read_parquet(CFG.qa_path)
    pool = qa[qa["split"] == args.split]
    if args.q_types:
        pool = pool[pool["q_type_name"].isin(args.q_types)]
    sample = pool.sample(min(args.n, len(pool)), random_state=args.seed)
    print(f"평가 질의 {len(sample):,}건 (split={args.split})")

    modes = args.modes or list(MODES)
    r = HybridRetriever(use_reranker=any("rerank" in m for m in modes))

    # 1) 모드별로 top-k 검색 결과를 모으고, (question_idx, chunk_id) 쌍을 dedup
    per_mode_hits: dict[str, list[list[dict]]] = {m: [] for m in modes}
    to_judge: dict[tuple, tuple] = {}  # (qidx, chunk_id) -> (question, answer, chunk_text)
    for qidx, (_, row) in enumerate(sample.iterrows()):
        for mode in modes:
            hits = r.search(row["question"], top_k=args.k, mode=mode)
            per_mode_hits[mode].append(hits)
            for h in hits:
                key = (qidx, h["chunk_id"])
                if key not in to_judge:
                    to_judge[key] = (row["question"], row["answer"], h["text"])

    print(f"판정 필요한 (질문,청크) 쌍: {len(to_judge):,}건 (모드 간 중복 제거됨)")
    pairs = [(k, *v) for k, v in to_judge.items()]
    labels = _judge_batch(pairs, workers=args.workers)

    # 2) 지표 계산
    rows = []
    for mode in modes:
        recalls = {k: [] for k in (1, 3, 5, 10)}
        ndcgs = {k: [] for k in (1, 3, 5, 10)}
        rr = []
        for qidx, hits in enumerate(per_mode_hits[mode]):
            rel = [labels.get((qidx, h["chunk_id"]), 0) or 0 for h in hits]
            first_hit = next((i for i, v in enumerate(rel) if v >= 1), None)
            rr.append(1.0 / (first_hit + 1) if first_hit is not None else 0.0)
            for k in recalls:
                recalls[k].append(1.0 if any(v >= 1 for v in rel[:k]) else 0.0)
                ndcgs[k].append(_ndcg_at_k(rel, k))
        row = {"mode": mode, "MRR": sum(rr) / len(rr)}
        for k in (1, 3, 5, 10):
            row[f"Recall@{k}"] = sum(recalls[k]) / len(recalls[k])
            row[f"nDCG@{k}"] = sum(ndcgs[k]) / len(ndcgs[k])
        rows.append(row)
        print(f"  {mode:<14} MRR={row['MRR']:.3f}  " +
              "  ".join(f"R@{k}={row[f'Recall@{k}']:.3f}" for k in (1, 3, 5, 10)))

    out_df = pd.DataFrame(rows)
    out_path = CFG.work_dir / "retrieval_llm_judged.md"
    out_df.to_markdown(out_path, index=False)
    print(f"\n저장: {out_path}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pv = sub.add_parser("validate")
    pv.add_argument("--csv", type=Path, required=True)
    pv.add_argument("--human-col", default="label_final")
    pv.add_argument("--workers", type=int, default=8)

    pe = sub.add_parser("eval")
    pe.add_argument("--n", type=int, default=150)
    pe.add_argument("--k", type=int, default=10)
    pe.add_argument("--split", default="Training")
    pe.add_argument("--q-types", nargs="*", default=[])
    pe.add_argument("--modes", nargs="*", default=[])
    pe.add_argument("--seed", type=int, default=42)
    pe.add_argument("--workers", type=int, default=8)

    args = ap.parse_args()
    {"validate": cmd_validate, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
