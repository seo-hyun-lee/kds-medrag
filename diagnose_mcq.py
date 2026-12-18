"""
객관식 평가가 무작위(20%)보다 낮게 나온 원인 진단.

무작위보다 낮다 = 모델이 못 푼 게 아니라 측정이 깨졌다는 신호다.
아래 5가지를 순서대로 확인한다. 대부분 1번에서 끝난다.

Colab:
    import diagnose_mcq, importlib; importlib.reload(diagnose_mcq)
    diagnose_mcq.run_all(res)          # res = eval_baseline.run() 이 돌려준 것
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from config import CFG

CACHE_DIR = CFG.work_dir / "llm_cache"
MODEL = "claude-haiku-4-5-20251001"


def _cached(system: str, user: str) -> str | None:
    key = hashlib.sha256(
        json.dumps({"m": MODEL, "s": system, "u": user}, ensure_ascii=False).encode()
    ).hexdigest()[:24]
    p = CACHE_DIR / f"{key}.json"
    return json.loads(p.read_text(encoding="utf-8"))["text"] if p.exists() else None


# ---------------------------------------------------------------------------
def check_1_options_present(n: int = 5):
    """★ 1순위: 문제에 보기가 실제로 들어있는가?"""
    print("=" * 72)
    print("[1] 객관식 문제에 보기 목록이 포함돼 있는가?")
    print("=" * 72)
    qa = pd.read_parquet(CFG.qa_path)
    mcq = qa[qa["q_type_name"] == "객관식"]

    pat = r"(?:^|\n)\s*[1-9][\)\.]|[①②③④⑤⑥⑦⑧⑨]|(?:^|\n)\s*[가나다라마]\."
    mcq = mcq.assign(n_opt=mcq["question"].str.count(pat))
    print(f"\n보기 개수 분포 (객관식 {len(mcq):,}문항):")
    print(mcq["n_opt"].value_counts().sort_index().to_string())
    zero = (mcq["n_opt"] == 0).mean()
    print(f"\n보기가 0개인 문항: {zero:.1%}")
    if zero > 0.5:
        print("  ⛔ 원인 확정 — 문제에 보기가 없습니다. 모델은 선택지를 모른 채 찍고 있습니다.")
        print("     -> 보기가 담긴 필드를 찾거나(원본 JSON 재확인), 객관식 평가를 포기하고")
        print("        단답형/서술형 평가로 전환해야 합니다.")
    else:
        print("  ✅ 보기는 포함돼 있음 -> [2]로 진행")

    print(f"\n--- 전문 샘플 {n}건 ---")
    for _, r in mcq.head(n).iterrows():
        print(f"\n[qa_id {r['qa_id']} | {r['domain_name']}]")
        print("Q:", r["question"][:700])
        print("A:", str(r["answer"])[:200])
    return mcq


# ---------------------------------------------------------------------------
def check_2_gold_distribution():
    """정답 번호 분포가 자연스러운가? (한쪽으로 쏠리면 파싱 오류)"""
    print("\n" + "=" * 72)
    print("[2] 정답 번호 분포")
    print("=" * 72)
    from eval_baseline import parse_gold
    qa = pd.read_parquet(CFG.qa_path)
    mcq = qa[qa["q_type_name"] == "객관식"].copy()
    mcq["gold"] = mcq["answer"].map(parse_gold)
    print(mcq["gold"].value_counts(dropna=False).sort_index().to_string())
    fail = mcq["gold"].isna().mean()
    print(f"\n파싱 실패: {fail:.1%}")
    if fail > 0.05:
        print("  ⚠️ 정답 형식이 균일하지 않습니다. 아래 실패 샘플 확인:")
        for a in mcq[mcq["gold"].isna()]["answer"].head(5):
            print("   ", repr(str(a)[:120]))
    return mcq


# ---------------------------------------------------------------------------
def check_3_raw_outputs(res: pd.DataFrame, n: int = 8):
    """★ 모델이 실제로 뭐라고 답했는가? (캐시에서 원문 복원 — 추가 과금 없음)"""
    print("\n" + "=" * 72)
    print("[3] 모델 원문 응답")
    print("=" * 72)
    from eval_baseline import SYSTEM_NORAG, SYSTEM_RAG
    qa = pd.read_parquet(CFG.qa_path).set_index("qa_id")

    shown = 0
    for _, r in res.iterrows():
        try:
            q = qa.loc[r["qa_id"], "question"]
        except KeyError:
            continue
        if isinstance(q, pd.Series):
            q = q.iloc[0]
        raw = _cached(SYSTEM_NORAG, f"[문제]\n{q}")
        if raw is None:
            continue
        print(f"\n[qa_id {r['qa_id']}] 정답={r['gold']} / 파싱결과 No-RAG={r['norag']}")
        print(f"  모델 원문: {raw!r}")
        shown += 1
        if shown >= n:
            break
    if shown == 0:
        print("  캐시에서 원문을 찾지 못했습니다 (MEDRAG_WORK 경로 확인).")
    print("\n판독:")
    print("  <answer>N</answer> 형식이면 -> 파싱은 정상, 문제는 다른 곳")
    print("  설명문이 잘려 있으면   -> max_tokens=16 부족. 폴백 파서가 엉뚱한 숫자를 집는 중")
    print("  '참고자료 N' 이 보이면  -> RAG 조건에서 참고자료 번호를 답으로 오인 (RAG 급락 설명)")


# ---------------------------------------------------------------------------
def check_4_parse_failures(res: pd.DataFrame):
    print("\n" + "=" * 72)
    print("[4] 응답 파싱 실패율")
    print("=" * 72)
    for col in ["norag", "rag"]:
        na = res[col].isna().mean()
        print(f"  {col:<6} 파싱 실패 {na:.1%}")
        vc = res[col].value_counts(dropna=False).sort_index()
        print(f"    선택 분포: {vc.to_dict()}")
    print("\n  선택이 특정 숫자(예: 1)에 쏠려 있으면 폴백 파서가 오작동 중입니다.")


# ---------------------------------------------------------------------------
def check_5_chance_level(res: pd.DataFrame):
    print("\n" + "=" * 72)
    print("[5] 무작위 기준선 대비")
    print("=" * 72)
    qa = pd.read_parquet(CFG.qa_path)
    mcq = qa[qa["q_type_name"] == "객관식"]
    pat = r"(?:^|\n)\s*[1-9][\)\.]|[①②③④⑤]"
    k = mcq["question"].str.count(pat)
    k = k[k > 0]
    avg_opt = k.mean() if len(k) else 5.0
    chance = 1 / avg_opt if avg_opt else 0.2
    print(f"  평균 보기 수 {avg_opt:.1f} -> 무작위 기준선 {chance:.1%}")
    for col, lab in [("norag_ok", "No-RAG"), ("rag_ok", "RAG")]:
        acc = res[col].mean()
        flag = "⛔ 무작위 이하 — 측정 버그" if acc < chance else "✅ 무작위 초과"
        print(f"  {lab:<8} {acc:.1%}   {flag}")


# ---------------------------------------------------------------------------
def run_all(res: pd.DataFrame | None = None):
    check_1_options_present()
    check_2_gold_distribution()
    if res is not None:
        check_4_parse_failures(res)
        check_3_raw_outputs(res)
        check_5_chance_level(res)
    else:
        print("\n(res 를 넘기면 [3][4][5]도 확인합니다)")
