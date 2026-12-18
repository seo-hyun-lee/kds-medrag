"""
QA 기반 RAG — Training 전용 인덱스 + 누수(leakage) 분석.

문제:
  인덱스를 Training+Validation 전체로 만들면, Validation 질문이 자기 자신을
  유사도 1.00 으로 검색해 오고 참고자료에 정답이 그대로 실린다.
  이 상태의 정확도는 시스템 성능이 아니라 정답 조회 결과다.

해결:
  지식베이스 = Training QA 만
  평가·데모   = Validation QA 만
  그리고 "분리했다"로 끝내지 않고, Validation 질문이 Training 에 얼마나
  가까운 쌍둥이를 갖는지 분포를 측정해서 난이도를 함께 보고한다.
  (이 데이터셋은 한 주제를 증상/원인/진단/치료로 쪼갠 문항이 많아
   split 을 나눠도 근접 중복이 남는다. 숨기지 말고 수치로 밝히는 편이 강하다.)

    python qa_index_split.py --build
    python qa_index_split.py --leakage
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import CFG

INDEX_PATH = CFG.work_dir / "qa_train.index"
META_PATH = CFG.work_dir / "qa_train_meta.parquet"
LEAK_PATH = CFG.work_dir / "leakage_report.md"


# ---------------------------------------------------------------------------
def build_train_index(model_name: str = CFG.embed_model):
    """Training QA 만으로 인덱스를 만든다."""
    import faiss
    from sentence_transformers import SentenceTransformer

    qa = pd.read_parquet(CFG.qa_path)
    train = qa[qa["split"] == "Training"].reset_index(drop=True)
    val = qa[qa["split"] == "Validation"].reset_index(drop=True)
    print(f"Training {len(train):,} (지식베이스) / Validation {len(val):,} (평가·데모)")

    model = SentenceTransformer(model_name)
    emb = model.encode(train["question"].tolist(), batch_size=64,
                       normalize_embeddings=True, show_progress_bar=True,
                       convert_to_numpy=True).astype("float32")

    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    faiss.write_index(index, str(INDEX_PATH))
    train.to_parquet(META_PATH, index=False)
    np.save(CFG.work_dir / "qa_train_emb.npy", emb)
    print(f"저장: {INDEX_PATH}  ({index.ntotal:,}개)")
    return index, train


def load_train_index():
    import faiss
    return faiss.read_index(str(INDEX_PATH)), pd.read_parquet(META_PATH)


# ---------------------------------------------------------------------------
def leakage_analysis(model_name: str = CFG.embed_model, n_val: int | None = None):
    """
    Validation 질문 각각에 대해 Training 내 최대 유사도를 구한다.

    해석:
      ≥0.95  사실상 같은 질문. 정답 조회에 가깝다 → 별도 보고 필요
      ≥0.90  같은 주제의 다른 측면. RAG 가 유리한 '쉬운' 문항
      <0.80  진짜 일반화가 필요한 문항 → 여기 성능이 시스템의 실력
    """
    from sentence_transformers import SentenceTransformer

    index, train = load_train_index()
    qa = pd.read_parquet(CFG.qa_path)
    val = qa[qa["split"] == "Validation"].reset_index(drop=True)
    if n_val:
        val = val.sample(min(n_val, len(val)), random_state=42).reset_index(drop=True)

    model = SentenceTransformer(model_name)
    q = model.encode(val["question"].tolist(), batch_size=64,
                     normalize_embeddings=True, show_progress_bar=True,
                     convert_to_numpy=True).astype("float32")
    sims, idxs = index.search(q, 1)
    val["max_sim"] = sims[:, 0]
    val["nearest_train_q"] = [train.iloc[i]["question"][:80] for i in idxs[:, 0]]

    bins = [(0.95, 1.01, "≥0.95  거의 동일 (정답 조회 위험)"),
            (0.90, 0.95, "0.90–0.95  같은 주제·다른 측면"),
            (0.80, 0.90, "0.80–0.90  관련 주제"),
            (0.00, 0.80, "<0.80  일반화 필요 ★ 진짜 실력 구간")]

    lines = ["# Validation ↔ Training 근접도 분석", "",
             f"- Training(지식베이스) {len(train):,}건 / Validation(평가) {len(val):,}건",
             "- 지표: 각 Validation 질문의 Training 내 **최대 코사인 유사도**", "",
             "| 구간 | 문항 수 | 비중 |", "|---|---:|---:|"]
    for lo, hi, label in bins:
        n = int(((val["max_sim"] >= lo) & (val["max_sim"] < hi)).sum())
        lines.append(f"| {label} | {n:,} | {n/len(val):.1%} |")

    lines += ["", f"- 평균 {val['max_sim'].mean():.3f} / 중앙값 {val['max_sim'].median():.3f}", "",
              "## 진료과별 평균 근접도", "",
              "| 진료과 | 문항 | 평균 최대유사도 |", "|---|---:|---:|"]
    g = val.groupby("domain_name")["max_sim"].agg(["size", "mean"]).sort_values("mean", ascending=False)
    for dom, r in g.iterrows():
        lines.append(f"| {dom} | {int(r['size']):,} | {r['mean']:.3f} |")

    lines += ["", "## 해석", "",
              "이 데이터셋은 한 주제를 증상·원인·진단·치료로 나눠 출제한 문항이 많아,",
              "split 을 분리해도 근접 문항이 남는다. 따라서 전체 정확도 하나로 보고하지 않고",
              "**유사도 구간별로 나눠 보고**한다. `<0.80` 구간의 성능이 시스템의 실제 일반화 성능이다.", ""]

    LEAK_PATH.write_text("\n".join(lines), encoding="utf-8")
    val.to_parquet(CFG.work_dir / "val_with_sim.parquet", index=False)
    print("\n".join(lines))
    print(f"\n저장: {LEAK_PATH}")
    return val


# ---------------------------------------------------------------------------
def retrieve(question: str, model, index, train: pd.DataFrame, k: int = 5):
    q = model.encode([question], normalize_embeddings=True,
                     convert_to_numpy=True).astype("float32")
    sims, idxs = index.search(q, k)
    return [(train.iloc[i], float(s)) for s, i in zip(sims[0], idxs[0])]


def format_context(retrieved) -> str:
    return "\n\n".join(
        f"[참고자료 {i+1}] (유사도 {s:.2f}, {r['domain_name']})\nQ: {r['question']}\nA: {r['answer']}"
        for i, (r, s) in enumerate(retrieved))


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--leakage", action="store_true")
    ap.add_argument("--n-val", type=int, default=None)
    # parse_known_args: 주피터/Colab 커널이 붙이는 -f kernel.json 을 무시한다.
    # (%run 이나 셀 내 실행에서 argparse 가 죽는 것을 방지)
    args, _ = ap.parse_known_args()

    if args.build or not INDEX_PATH.exists():
        build_train_index()
    if args.leakage:
        leakage_analysis(n_val=args.n_val)


if __name__ == "__main__":
    main()
