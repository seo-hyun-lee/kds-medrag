"""
STEP 3. 인덱스 구축 (BM25 + Dense/FAISS).

    python build_index.py --bm25 --dense
    python build_index.py --dense --limit 2000      # 스모크 테스트
    python build_index.py --dense                   # 중단됐다 다시 실행하면 이어서 진행

임베딩은 shard(기본 2000개) 단위로 .npy 저장한다. Colab 세션이 끊겨도
같은 명령을 다시 돌리면 남은 shard부터 이어서 계산한다. (해커톤에서 이거 없으면 밤샘한다)
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np
from tqdm import tqdm

from config import CFG


# ---------------------------------------------------------------------------
def load_chunks(path: Path | None = None, limit: int | None = None) -> list[dict]:
    path = path or CFG.chunks_path
    chunks = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            chunks.append(json.loads(line))
    return chunks


# ---------------------------------------------------------------------------
# BM25 (한국어 형태소 토큰화)
# ---------------------------------------------------------------------------
_kiwi = None


def get_kiwi():
    global _kiwi
    if _kiwi is None:
        from kiwipiepy import Kiwi
        _kiwi = Kiwi()
    return _kiwi


_HANGUL_RE = re.compile(r"[가-힣]")
_EN_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9\-]+|\d+(?:\.\d+)?")


def ko_tokenize(text: str, keep_tags=CFG.kiwi_keep_tags) -> list[str]:
    """
    BM25용 토큰화. 한국어는 형태소 분석, 영문은 정규식.

    한국어를 공백으로 자르면 '심근경색증의'와 '심근경색증을'이 다른 토큰이 되므로
    형태소 분석 후 명사·외국어·숫자·한자만 남긴다.

    ★ 영문에 kiwi 를 돌리면 느리기만 하다. 이 코퍼스는 영문 청크가 16만 개라
      언어를 먼저 판별해 분기하지 않으면 인덱싱이 몇 배로 길어진다.
    """
    head = text[:400]
    if head and len(_HANGUL_RE.findall(head)) / len(head) > 0.05:
        try:
            toks = [t.form.lower() for t in get_kiwi().tokenize(text) if t.tag in keep_tags]
        except Exception:
            toks = text.lower().split()
    else:
        toks = [m.group(0).lower() for m in _EN_TOKEN.finditer(text)]
    return [t for t in toks if len(t) > 1 or t.isdigit()]


def build_bm25(chunks: list[dict], out_path: Path, use_context: bool = True) -> None:
    """
    ★ rank_bm25(BM25Okapi) -> bm25s 로 교체.
      rank_bm25 는 순수 파이썬 루프로 전체 문서 점수를 계산해, 195,109개 코퍼스에서
      질의 1회당 실측 12.2초가 걸렸다(Dense 는 0.8초). 질의 번역 때문에 BM25 를
      한국어/영문 2회 실행하므로 부담이 배가된다. bm25s 는 희소행렬 연산 기반이라
      같은 인덱스를 훨씬 빠르게 조회한다. 토큰화(ko_tokenize, kiwi 형태소)는 동일.
    """
    import bm25s

    n_ctx = sum(1 for c in chunks if c.get("embed_text"))
    texts = [c["embed_text"] if (use_context and c.get("embed_text")) else c["text"] for c in chunks]
    corpus = [ko_tokenize(t) for t in tqdm(texts, desc="BM25 토큰화")]

    bm25 = bm25s.BM25()
    bm25.index(corpus, show_progress=True)

    # bm25s 는 전용 디렉터리 포맷으로 저장한다 (pickle 아님)
    save_dir = out_path.with_suffix("")  # .../bm25
    bm25.save(str(save_dir))
    with open(save_dir / "chunk_ids.json", "w", encoding="utf-8") as f:
        json.dump([c["chunk_id"] for c in chunks], f)

    avg = sum(len(c) for c in corpus) / max(len(corpus), 1)
    tag = f", 맥락부착 {n_ctx:,}/{len(chunks):,}" if use_context else " (맥락 미사용)"
    print(f"BM25 저장: {save_dir}  (문서 {len(corpus):,}, 평균 {avg:.0f} 토큰{tag})")


# ---------------------------------------------------------------------------
# Dense (BGE-m3 + FAISS)
# ---------------------------------------------------------------------------
def build_dense(chunks: list[dict], emb_dir: Path, faiss_path: Path,
                model_name: str = CFG.embed_model, index_type: str = "flat",
                batch_size: int | None = None, max_len: int | None = None,
                fp16: bool = True, use_context: bool = True) -> None:
    """
    밀집 임베딩. 속도가 곧 일정이므로 세 가지를 조정할 수 있게 열어둔다.

      fp16       : T4/A100 에서 half precision. 정확도 손실은 무시할 수준인데 1.5~2배 빠르다.
      max_len    : 청크가 500토큰이면 1024로 둘 이유가 없다. 512면 충분하고 더 빠르다.
      batch_size : GPU 메모리가 남으면 키운다. OOM 나면 자동으로 절반씩 줄인다.
    """
    import time
    from sentence_transformers import SentenceTransformer

    emb_dir.mkdir(parents=True, exist_ok=True)
    shard = CFG.embed_shard
    n_shards = (len(chunks) + shard - 1) // shard

    todo = [s for s in range(n_shards) if not (emb_dir / f"emb_{s:05d}.npy").exists()]
    if todo:
        print(f"임베딩 {len(todo)}/{n_shards} shard 계산 (완료분은 건너뜀)")
        model = SentenceTransformer(model_name)
        model.max_seq_length = max_len or CFG.embed_max_len

        bs = batch_size or CFG.embed_batch
        try:
            import torch
            if torch.cuda.is_available():
                name = torch.cuda.get_device_name(0)
                if fp16:
                    model = model.half()
                print(f"  GPU {name} / fp16={fp16} / batch={bs} / max_len={model.max_seq_length}")
            else:
                print("  ⚠️ GPU 미사용 — 런타임 유형을 확인하세요 (CPU면 몇 배 느립니다)")
        except ImportError:
            pass

        t0, done = time.time(), 0
        for s in tqdm(todo, desc="임베딩"):
            batch = chunks[s * shard:(s + 1) * shard]
            texts = [c["embed_text"] if (use_context and c.get("embed_text")) else c["text"] for c in batch]
            cur = bs
            while True:
                try:
                    vec = model.encode(
                        texts,
                        batch_size=cur,
                        normalize_embeddings=True,   # 코사인 = 내적
                        convert_to_numpy=True,
                        show_progress_bar=False,
                    ).astype("float32")
                    break
                except RuntimeError as e:
                    if "out of memory" not in str(e).lower() or cur <= 4:
                        raise
                    cur //= 2
                    print(f"    OOM -> batch {cur} 로 재시도")
                    try:
                        import torch; torch.cuda.empty_cache()
                    except ImportError:
                        pass
            np.save(emb_dir / f"emb_{s:05d}.npy", vec)
            done += len(texts)
            if done and (time.time() - t0) > 0:
                rate = done / (time.time() - t0) * 60
                left = (len(todo) * shard - done) / max(rate, 1)
                tqdm.write(f"    {rate:,.0f} 청크/분 · 남은 예상 {left:.0f}분", end="\r")
        print()
    else:
        print("모든 shard 임베딩 완료 상태 — FAISS 인덱스만 재구성합니다.")

    embs = np.vstack([np.load(emb_dir / f"emb_{s:05d}.npy") for s in range(n_shards)])
    assert len(embs) == len(chunks), f"임베딩 {len(embs)} != 청크 {len(chunks)} — emb 폴더를 비우고 다시 실행하세요."

    import faiss
    dim = embs.shape[1]
    if index_type == "hnsw":
        index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 200
    else:
        index = faiss.IndexFlatIP(dim)
    index.add(embs)
    faiss.write_index(index, str(faiss_path))

    with open(faiss_path.with_suffix(".ids.json"), "w", encoding="utf-8") as f:
        json.dump([c["chunk_id"] for c in chunks], f)
    n_ctx = sum(1 for c in chunks if c.get("embed_text"))
    tag = f", 맥락부착 {n_ctx:,}/{len(chunks):,}" if use_context else " (맥락 미사용)"
    print(f"FAISS 저장: {faiss_path}  (벡터 {index.ntotal:,} × {dim}{tag})")


# ---------------------------------------------------------------------------
def _emb_cache_dir(chunks: list[dict]) -> Path:
    """청크 구성이 바뀌면(A티어 <-> A+B 등) 다른 폴더를 쓰도록 내용 기반 태그를 만든다.

    ★ 왜 필요한가: build_dense()의 shard 이어하기 로직은 "emb_XXXXX.npy가 이미
      존재하면 재사용"인데, 폴더 경로가 고정(work/emb/)이면 청크 파일을 다른 걸로
      바꿔도(예: A티어 7,658개 -> A+B 195,109개) 예전 shard가 그대로 재사용된다.
      개수가 다르면 결국 assert에서 걸리지만(이번에 잡힌 경우), shard 크기가
      우연히 맞아떨어지면 조용히 엉뚱한 벡터가 섞여도 아무 에러 없이 넘어간다 —
      훨씬 위험하다. 청크 개수 + 첫/마지막 chunk_id로 해시를 만들어 폴더를
      구분하면, 구성이 다른 두 청크 파일이 같은 shard 캐시를 절대 공유하지 않는다.
    """
    import hashlib
    sig = f"{len(chunks)}:{chunks[0]['chunk_id']}:{chunks[-1]['chunk_id']}" if chunks else "empty"
    tag = hashlib.md5(sig.encode()).hexdigest()[:8]
    return CFG.work_dir / f"emb_{tag}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--bm25", action="store_true")
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--index-type", default="flat", choices=["flat", "hnsw"])
    ap.add_argument("--batch-size", type=int, default=64, help="GPU 여유 있으면 키울 것")
    ap.add_argument("--max-len", type=int, default=512, help="청크가 500토큰이면 512로 충분")
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--no-context", action="store_true",
                    help="embed_text(Contextual Retrieval 결과)가 있어도 무시하고 원문(text)만 사용. "
                         "맥락부착 전/후 ablation 비교용.")
    args, _ = ap.parse_known_args()

    if not (args.bm25 or args.dense):
        args.bm25 = args.dense = True

    CFG.ensure_dirs()
    chunks = load_chunks(args.chunks, args.limit)
    use_context = not args.no_context
    n_ctx = sum(1 for c in chunks if c.get("embed_text"))
    print(f"청크 {len(chunks):,}개 로드 (맥락 부착된 청크 {n_ctx:,}건, "
          f"{'사용함' if use_context else '사용 안 함(--no-context)'})")

    if args.bm25:
        build_bm25(chunks, CFG.bm25_path, use_context=use_context)
    if args.dense:
        emb_dir = _emb_cache_dir(chunks)
        print(f"임베딩 캐시 폴더: {emb_dir.name}  "
              f"(청크 구성이 바뀌면 자동으로 다른 폴더를 써서 이전 임베딩과 안 섞입니다)")
        build_dense(chunks, emb_dir, CFG.faiss_path, index_type=args.index_type,
                    batch_size=args.batch_size, max_len=args.max_len, fp16=not args.no_fp16,
                    use_context=use_context)


if __name__ == "__main__":
    main()
