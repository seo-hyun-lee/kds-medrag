"""
STEP 1. 원천데이터(코퍼스) + 라벨링데이터(QA 15,286쌍) 로딩.

    python load_data.py                 # 전체 로드 후 요약 + qa.parquet 저장
    python load_data.py --qa-only

설계 메모
- AI Hub 배포본은 폴더명/키명이 배포차수마다 다르다. 그래서 키를 하드코딩하지 않고
  '후보 키 목록 + 재귀 탐색' 방식으로 텍스트를 뽑는다.
- inspect_data.py 결과를 보고 TEXT_KEYS 에 실제 키를 추가하면 정확도가 올라간다.
- qa_id 에 BOM(\ufeff)이 붙어있는 케이스가 실제로 존재 → 키 정규화 필수.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterator

import pandas as pd
from tqdm import tqdm

from config import (CFG, DOMAIN_MAP, INSTITUTION_MAP, QTYPE_MAP, SOURCE_CODE_MAP,
                    SOURCE_PATH_RULES, SOURCE_SPEC_MAP, SOURCE_TRUST)

# 원천데이터에서 본문으로 취급할 후보 키 (소문자 비교)
TEXT_KEYS = {
    "content",            # ← 이 데이터셋의 실제 본문 키
    "text", "contents", "body", "paragraph", "paragraphs",
    "sentence", "sentences", "passage", "abstract", "summary",
    "본문", "내용", "문단", "원문", "문장",
}
# 메타로 보존할 후보 키
META_KEYS = {
    "title", "doc_id", "docid", "id", "source", "url", "category",
    "제목", "출처", "분류", "doc_type", "publisher", "year",
}
# 명백히 본문이 아닌 키
SKIP_KEYS = {"license", "copyright", "version", "checksum"}

HANGUL = re.compile(r"[가-힣]")


# ---------------------------------------------------------------------------
# 공통 유틸
# ---------------------------------------------------------------------------
def norm_keys(d: dict) -> dict:
    """BOM/공백 제거한 키로 정규화."""
    return {str(k).replace("\ufeff", "").strip(): v for k, v in d.items()}


def read_json(path: Path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def iter_json_files(root: Path, include: tuple[str, ...] = (), exclude: tuple[str, ...] = ()) -> list[Path]:
    files = sorted(root.rglob("*.json"))
    if include:
        files = [p for p in files if any(k in str(p) for k in include)]
    if exclude:
        files = [p for p in files if not any(k in str(p) for k in exclude)]
    return files


def is_qa_record(rec: dict) -> bool:
    """
    라벨링데이터(QA) 레코드인지 판별.

    ★ 이 검사가 없으면 Validation QA 문항이 지식베이스에 섞여 들어간다.
      _collect_text 의 폴백 경로가 100자 이상 문자열을 본문으로 간주하는데,
      QA 의 question 이 대부분 100자를 넘기 때문이다.
      그렇게 되면 평가 시 시스템이 정답을 그대로 조회하게 되어
      성능 수치와 누수 분석이 전부 무의미해진다.
    """
    if not isinstance(rec, dict):
        return False
    keys = {str(k).replace("\ufeff", "").strip().lower() for k in rec}
    if {"question", "answer"} <= keys:
        return True
    if "qa_id" in keys:
        return True
    # 원천데이터라면 content 와 source 중 최소 하나는 있어야 한다
    if "content" not in keys and "source" not in keys:
        return True
    return False


def norm_spec(v) -> str:
    """
    source_spec 정규화.

    실측 결과 이 필드는 두 가지 형태로 들어온다:
      - 문자열:  "nedrug", "Cochrane Library", "영상의학회"
      - 리스트:  ['10984', 'docx']   ← 원본 파일명+확장자. 출처 유형 정보가 없다.

    리스트형은 str() 하면 "['10984', 'docx']" 가 되어 어떤 매핑에도 걸리지 않는다.
    이 경우 빈 문자열을 돌려 source(숫자) 폴백으로 넘긴다.
    """
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return ""                      # 유형 정보 없음 -> source 코드로 판정
    return str(v).strip().lower()


def infer_source_type(path: Path, rec: dict | None = None) -> str:
    """
    출처 유형 판정. source_spec(문자열) -> source(숫자) -> 경로 순.

    이 데이터셋은 출처 정보가 경로가 아니라 JSON 필드에 들어있다.
    경로만 보면 전부 unknown 이 되고, --source-types 필터가 전량을 걸러낸다.
    """
    if rec:
        spec = norm_spec(rec.get("source_spec"))
        if spec and spec in SOURCE_SPEC_MAP:
            return SOURCE_SPEC_MAP[spec]
        code = rec.get("source")
        if code is not None:
            try:
                hit = SOURCE_CODE_MAP.get(int(code))
            except (TypeError, ValueError):
                hit = SOURCE_CODE_MAP.get(str(code))
            if hit:
                return hit
    s = str(path)
    for key, stype in SOURCE_PATH_RULES:
        if key in s:
            return stype
    return "unknown"


def detect_lang(text: str) -> str:
    sample = text[:2000]
    if not sample:
        return "unknown"
    ko = len(HANGUL.findall(sample))
    return "ko" if ko / max(len(sample), 1) > 0.05 else "en"


def detect_split(path: Path) -> str:
    """경로에서 Training / Validation 구분을 뽑는다 (AI Hub 기본 배포 구조)."""
    s = str(path)
    for key, name in (("Training", "Training"), ("Train", "Training"),
                      ("학습", "Training"), ("Validation", "Validation"),
                      ("Valid", "Validation"), ("검증", "Validation")):
        if key in s:
            return name
    return "unknown"


# ---------------------------------------------------------------------------
# 1) 라벨링 데이터 (QA 15,286쌍)
# ---------------------------------------------------------------------------
def load_qa(raw_dir: Path | None = None) -> pd.DataFrame:
    raw_dir = raw_dir or CFG.raw_dir
    # 라벨링 폴더를 우선 탐색, 못 찾으면 전체에서 question 키를 가진 파일을 줍는다
    files = iter_json_files(raw_dir, include=("TL_", "VL_", "라벨링", "라벨", "label", "Label", "LABEL"))
    if not files:
        files = iter_json_files(raw_dir)

    rows: list[dict] = []
    for fp in tqdm(files, desc="QA 로딩"):
        try:
            obj = read_json(fp)
        except Exception:
            continue

        # 레코드 리스트 추출
        if isinstance(obj, list):
            records = obj
        elif isinstance(obj, dict):
            obj = norm_keys(obj)
            lists = [v for v in obj.values() if isinstance(v, list) and v and isinstance(v[0], dict)]
            records = lists[0] if lists else [obj]
        else:
            continue

        for rec in records:
            if not isinstance(rec, dict):
                continue
            rec = norm_keys(rec)
            if "question" not in rec or "answer" not in rec:
                continue
            rows.append(
                {
                    "qa_id": str(rec.get("qa_id", "")).strip(),
                    "domain": str(rec.get("domain", "")).strip(),
                    "q_type": str(rec.get("q_type", "")).strip(),
                    "question": str(rec.get("question", "")).strip(),
                    "answer": str(rec.get("answer", "")).strip(),
                    "split": detect_split(fp),
                    "src_file": str(fp.relative_to(raw_dir)),
                }
            )

    df = pd.DataFrame(rows).drop_duplicates(subset=["qa_id", "question"])
    if df.empty:
        raise SystemExit("QA 레코드를 찾지 못했습니다. inspect_data.py 로 키 이름을 확인하세요.")

    df["domain_name"] = df["domain"].map(DOMAIN_MAP).fillna("미상")
    df["q_type_name"] = df["q_type"].map(QTYPE_MAP).fillna("미상")
    df["institution"] = df["qa_id"].str[:1].map(INSTITUTION_MAP).fillna("미상")
    df["n_options"] = df["question"].str.count(r"\n\s*\d\)")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2) 원천데이터 (코퍼스)
# ---------------------------------------------------------------------------
def _collect_text(obj, out: list[str], depth: int = 0) -> None:
    """dict/list 를 재귀 탐색하며 본문으로 보이는 문자열을 수집."""
    if depth > 6:
        return
    if isinstance(obj, str):
        if len(obj) >= 30:
            out.append(obj)
        return
    if isinstance(obj, list):
        for v in obj:
            _collect_text(v, out, depth + 1)
        return
    if isinstance(obj, dict):
        obj = norm_keys(obj)
        hit = False
        for k, v in obj.items():
            kl = k.lower()
            if kl in SKIP_KEYS:
                continue
            if kl in TEXT_KEYS or k in TEXT_KEYS:
                _collect_text(v, out, depth + 1)
                hit = True
        if not hit:
            # 알려진 키가 없으면 전체를 훑되, 긴 문자열만 취한다
            for k, v in obj.items():
                if k.lower() in SKIP_KEYS or k.lower() in META_KEYS:
                    continue
                if isinstance(v, str):
                    if len(v) >= 100:
                        out.append(v)
                else:
                    _collect_text(v, out, depth + 1)


def _collect_meta(obj) -> dict:
    meta = {}
    if isinstance(obj, dict):
        for k, v in norm_keys(obj).items():
            if k.lower() in META_KEYS and isinstance(v, (str, int, float)):
                meta[k.lower()] = str(v)[:200]
    return meta


def iter_documents(raw_dir: Path | None = None,
                   include_source_types: tuple[str, ...] = (),
                   splits: tuple[str, ...] = (),
                   limit_files: int | None = None) -> Iterator[dict]:
    """
    원천데이터를 문서 단위로 yield.
      {doc_id, text, source_type, trust, lang, split, meta, src_file}

    include_source_types 로 예선용 코퍼스를 좁힐 수 있다.
    예: ("guideline_soc", "guideline_intl", "textbook", "paper")

    splits 로 Training/Validation 을 고를 수 있다.
    ※ 코퍼스(지식베이스)는 Training/Validation 을 굳이 나눌 필요가 없다.
      RAG에서 검색 대상은 '지식'이지 '정답'이 아니기 때문. 기본값은 전체 사용.
    """
    raw_dir = raw_dir or CFG.raw_dir
    files = iter_json_files(raw_dir, exclude=("TL_", "VL_", "라벨링", "라벨", "label", "Label", "LABEL"))
    if limit_files:
        files = files[:limit_files]

    seen = 0
    for fp in tqdm(files, desc="코퍼스 로딩"):
        split = detect_split(fp)
        if splits and split not in splits:
            continue
        try:
            obj = read_json(fp)
        except Exception:
            continue

        records = obj if isinstance(obj, list) else [obj]
        for i, rec in enumerate(records):
            if not isinstance(rec, dict):
                continue
            rec = norm_keys(rec)
            # ★ QA(라벨링) 레코드는 절대 지식베이스에 넣지 않는다
            if is_qa_record(rec):
                continue
            # 출처 판정은 레코드를 읽은 뒤에 한다 (필드 기반이므로)
            stype = infer_source_type(fp, rec)
            if include_source_types and stype not in include_source_types:
                continue

            texts: list[str] = []
            _collect_text(rec, texts)
            text = "\n".join(t.strip() for t in texts if t.strip())
            if len(text) < CFG.min_doc_chars:
                continue
            seen += 1
            yield {
                "doc_id": str(rec.get("c_id") or f"{fp.stem}#{i}"),
                "text": text,
                "source_type": stype,
                "source_spec": str(rec.get("source_spec", "")),
                "domain": str(rec.get("domain", "")),
                "trust": SOURCE_TRUST.get(stype, SOURCE_TRUST["unknown"]),
                "lang": detect_lang(text),
                "split": split,
                "meta": _collect_meta(rec),
                "src_file": str(fp.relative_to(raw_dir)),
            }


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=CFG.raw_dir)
    ap.add_argument("--qa-only", action="store_true")
    ap.add_argument("--limit-files", type=int, default=None)
    args = ap.parse_args()

    CFG.ensure_dirs()

    qa = load_qa(args.raw)
    qa.to_parquet(CFG.qa_path, index=False)
    print(f"\n[QA] {len(qa):,}쌍  ->  {CFG.qa_path}")
    print(pd.crosstab(qa["split"], qa["q_type_name"], margins=True).to_string())
    print()
    print(qa.groupby("domain_name").size().sort_values(ascending=False).to_string())
    print("\n[샘플]")
    print(qa.iloc[0][["qa_id", "domain_name", "q_type_name", "split"]].to_string())
    print(qa.iloc[0]["question"][:300])

    if args.qa_only:
        return

    n, chars = 0, 0
    stypes: dict[str, int] = {}
    specs: dict[str, int] = {}
    for d in iter_documents(args.raw, limit_files=args.limit_files):
        n += 1
        chars += len(d["text"])
        stypes[d["source_type"]] = stypes.get(d["source_type"], 0) + 1
        specs[d.get("source_spec", "")] = specs.get(d.get("source_spec", ""), 0) + 1
    print(f"\n[코퍼스] 문서 {n:,}건 / 총 {chars:,}자 (≈{chars/2.5:,.0f} 토큰 추정)")
    print("  [source_type]")
    for k, v in sorted(stypes.items(), key=lambda x: -x[1]):
        print(f"    {k:<18} {v:,}")
    print("  [source_spec]")
    for k, v in sorted(specs.items(), key=lambda x: -x[1])[:20]:
        print(f"    {k:<18} {v:,}")
    if stypes.get("unknown", 0) > n * 0.5:
        print("\n  ⚠️ unknown 이 과반입니다. inspect_sources.py 로 코드를 확인하고")
        print("     config.py 의 SOURCE_SPEC_MAP 을 채우세요. 안 채우면 필터가 전량을 걸러냅니다.")


if __name__ == "__main__":
    main()
