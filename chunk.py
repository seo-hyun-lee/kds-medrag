"""
STEP 2. 문서 -> 청크.

    python chunk.py                                    # 전체
    python chunk.py --source-types guideline_soc textbook paper   # 예선 권장(신뢰도 높은 소스)
    python chunk.py --limit-files 20                   # 스모크 테스트

핵심 설계
- 문장 경계를 지키며 토큰 예산까지 그리디하게 채운다 (문장 중간 절단 금지).
- 토큰 수는 임베딩 모델의 실제 토크나이저로 센다. 한국어를 글자수로 어림하면
  bge-m3(XLM-R) 기준 30~50% 오차가 나서 청크가 잘리거나 낭비된다.
- overlap 은 문장 단위로 되감기 → 문맥이 잘려서 근거 문장이 반쪽 나는 걸 방지.
- source_type / trust / lang / doc_id 를 청크마다 보존해야 나중에 인용 표시와
  출처 신뢰도 가중치를 쓸 수 있다.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from tqdm import tqdm

from config import CFG
from load_data import iter_documents

# ---------------------------------------------------------------------------
# 문장 분할: kiwi 우선, 없으면 정규식 폴백
# ---------------------------------------------------------------------------
_kiwi = None


def get_kiwi():
    global _kiwi
    if _kiwi is None:
        from kiwipiepy import Kiwi
        _kiwi = Kiwi()
    return _kiwi


_FALLBACK_SPLIT = re.compile(r"(?<=[.!?。？！])\s+|\n{2,}")


_HANGUL = re.compile(r"[가-힣]")


def is_korean(text: str) -> bool:
    head = text[:1000]
    return bool(head) and len(_HANGUL.findall(head)) / len(head) > 0.05


def split_sentences(text: str, use_kiwi: bool = True) -> list[str]:
    """
    문장 분할. 한국어는 kiwi, 영문은 정규식.

    ★ 영문 문서에 kiwi 를 쓰면 느리기만 하고 품질도 나쁘다.
      이 코퍼스는 영문이 절반 이상(wikidoc, Cochrane, WHO 등)이라 차이가 크다.
    """
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        return []
    if use_kiwi and is_korean(text):
        try:
            return [s.text.strip() for s in get_kiwi().split_into_sents(text) if s.text.strip()]
        except Exception:
            pass
    return [s.strip() for s in _FALLBACK_SPLIT.split(text) if s.strip()]


# ---------------------------------------------------------------------------
# 토큰 카운터
# ---------------------------------------------------------------------------
class TokenCounter:
    """
    임베딩 모델의 실제 토크나이저로 토큰 수를 센다.

    ★ 반드시 batch() 를 쓸 것.
      문장마다 encode() 를 부르면 파이썬↔Rust 왕복이 문장 수만큼 발생한다.
      원천데이터 11만 건 = 수백만 문장이라, 개별 호출이면 몇 시간이 걸리고
      배치 호출이면 몇 분이면 끝난다.
    """

    def __init__(self, model_name: str = CFG.embed_model):
        self.tok = None
        try:
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        except Exception as e:
            print(f"[warn] 토크나이저 로드 실패({e}). 글자수 근사로 대체합니다.")

    def _approx(self, text: str) -> int:
        # XLM-R 한국어 대략 1토큰 ≈ 1.6자, 영문 ≈ 4자
        ko = len(re.findall(r"[가-힣]", text))
        return int(ko / 1.6 + (len(text) - ko) / 4) + 1

    def __call__(self, text: str) -> int:
        if self.tok is None:
            return self._approx(text)
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def batch(self, texts: list[str]) -> list[int]:
        """문장 리스트를 한 번에 토큰화. 개별 호출 대비 수십 배 빠르다."""
        if not texts:
            return []
        if self.tok is None:
            return [self._approx(t) for t in texts]
        enc = self.tok(texts, add_special_tokens=False)["input_ids"]
        return [len(x) for x in enc]


# ---------------------------------------------------------------------------
def pack_sentences(sents: list[str], n_tokens: list[int],
                   max_tokens: int, overlap_tokens: int) -> list[tuple[int, int]]:
    """문장 인덱스 구간 [start, end) 리스트를 반환."""
    spans, i, N = [], 0, len(sents)
    while i < N:
        total, j = 0, i
        while j < N and (total + n_tokens[j] <= max_tokens or j == i):
            total += n_tokens[j]
            j += 1
        spans.append((i, j))
        if j >= N:
            break
        # overlap 만큼 문장 단위로 되감기
        back, k = 0, j
        while k > i + 1 and back < overlap_tokens:
            k -= 1
            back += n_tokens[k]
        i = k if k > i else j
    return spans


def build_chunks(doc: dict, counter: TokenCounter, use_kiwi: bool = True) -> list[dict]:
    sents = split_sentences(doc["text"], use_kiwi=use_kiwi)
    if not sents:
        return []
    n_tok = counter.batch(sents)          # ← 개별 호출 금지 (성능)
    out = []
    for ci, (a, b) in enumerate(pack_sentences(sents, n_tok, CFG.chunk_tokens, CFG.chunk_overlap_tokens)):
        text = " ".join(sents[a:b]).strip()
        if len(text) < CFG.min_chunk_chars:
            continue
        out.append({
            "chunk_id": f"{doc['doc_id']}::c{ci}",
            "doc_id": doc["doc_id"],
            "text": text,
            "n_tokens": sum(n_tok[a:b]),
            "sent_range": [a, b],
            "source_type": doc["source_type"],
            "source_spec": doc.get("source_spec", ""),   # 화면의 출처 배지에 그대로 노출
            "domain": doc.get("domain", ""),
            "trust": doc["trust"],
            "lang": doc["lang"],
            "split": doc.get("split", "unknown"),
            "title": doc["meta"].get("title") or doc["meta"].get("제목", ""),
            "src_file": doc["src_file"],
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=CFG.raw_dir)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--source-types", nargs="*", default=[],
                    help="예: guideline_soc guideline_intl textbook paper")
    ap.add_argument("--tiers", nargs="*", default=[],
                    help="A(한국어 임상) B(영문 임상) C(의약품). 예: --tiers A B")
    ap.add_argument("--lang", default=None, choices=[None, "ko", "en"])
    ap.add_argument("--splits", nargs="*", default=[],
                    help="Training / Validation. 비우면 전체 (코퍼스는 전체 사용 권장)")
    ap.add_argument("--limit-files", type=int, default=None)
    ap.add_argument("--no-kiwi", action="store_true")
    ap.add_argument("--chunk-tokens", type=int, default=CFG.chunk_tokens)
    ap.add_argument("--overlap", type=int, default=CFG.chunk_overlap_tokens)
    args, _ = ap.parse_known_args()

    CFG.chunk_tokens = args.chunk_tokens
    CFG.chunk_overlap_tokens = args.overlap

    from config import tier_types
    src_types = tuple(args.source_types)
    if args.tiers:
        src_types = tier_types(*args.tiers)
        print(f"티어 {args.tiers} -> {src_types}")
    CFG.ensure_dirs()
    out_path = args.out or CFG.chunks_path

    counter = TokenCounter()
    n_docs = n_chunks = n_tokens = 0
    by_type: dict[str, int] = {}

    docs_path = CFG.docs_path
    docs_seen: set[str] = set()

    with open(out_path, "w", encoding="utf-8") as f, \
         open(docs_path, "w", encoding="utf-8") as fd:
        for doc in iter_documents(args.raw,
                                  include_source_types=src_types,
                                  splits=tuple(args.splits),
                                  limit_files=args.limit_files):
            if args.lang and doc["lang"] != args.lang:
                continue

            # ★ doc_id 충돌 방지.
            #   AI Hub 원본은 긴 문서를 여러 파일로 쪼개 배포하면서 c_id를 원문서 단위로
            #   유지한다. 실측: cid_20_2.json 과 cid_20_2_1562.json 이 둘 다 c_id="20_2",
            #   source_spec="Medscape" 인데 content 는 완전히 다름 (같은 문서의 다른 조각).
            #   따라서 c_id / source_type / source_spec 중 무엇을 붙여도 구분되지 않는다.
            #   유일하게 파일 경로만이 조각을 구분하므로 src_file 을 doc_id 에 포함한다.
            #   이 줄은 반드시 docs_seen 체크보다 앞에 있어야 한다 — docs.jsonl 과
            #   chunks.jsonl 이 같은 doc_id 를 쓰게 하기 위함.
            _stem = Path(doc["src_file"]).stem
            doc["doc_id"] = f"{doc['source_type']}__{_stem}"

            # ★ Contextual Retrieval(contextualize.py)이 나중에 참조할 문서 원문.
            #   doc_id당 한 번만 쓴다 (같은 doc이 여러 청크를 낳으므로).
            if doc["doc_id"] not in docs_seen:
                docs_seen.add(doc["doc_id"])
                fd.write(json.dumps({
                    "doc_id": doc["doc_id"],
                    "text": doc["text"],
                    "title": doc["meta"].get("title") or doc["meta"].get("제목", ""),
                    "source_type": doc["source_type"],
                    "source_spec": doc.get("source_spec", ""),
                    "lang": doc["lang"],
                    "src_file": doc["src_file"],
                }, ensure_ascii=False) + "\n")

            chunks = build_chunks(doc, counter, use_kiwi=not args.no_kiwi)
            n_docs += 1
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
                n_chunks += 1
                n_tokens += c["n_tokens"]
                by_type[c["source_type"]] = by_type.get(c["source_type"], 0) + 1

    print(f"\n문서 {n_docs:,} -> 청크 {n_chunks:,} (총 {n_tokens:,} 토큰)")
    print(f"평균 {n_tokens / max(n_chunks,1):.0f} 토큰/청크")
    for k, v in sorted(by_type.items(), key=lambda x: -x[1]):
        print(f"  {k:<18} {v:,}")
    print(f"저장: {out_path}")
    print(f"문서 원문 저장: {docs_path}  ({len(docs_seen):,}건, Contextual Retrieval용)")
    print(f"\n임베딩 예상 시간: T4 GPU 기준 약 {n_chunks/3000:.0f}~{n_chunks/1500:.0f}분")


if __name__ == "__main__":
    main()
