"""
STEP 4. 하이브리드 검색기 (BM25 + Dense -> RRF -> Reranker).

CLI:
    python retrieve.py --query "심방세동 환자의 항응고 치료 시작 기준은?"
    python retrieve.py --interactive --no-rerank

코드에서:
    from retrieve import HybridRetriever
    r = HybridRetriever()
    hits = r.search("...", top_k=5, mode="hybrid_rerank")

RRF(Reciprocal Rank Fusion)를 쓰는 이유:
BM25 점수(무한대 범위)와 코사인 유사도(0~1)는 스케일이 달라서 그냥 더하면
한쪽이 지배한다. 정규화 방식은 쿼리마다 분포가 달라 불안정하고,
RRF는 점수 대신 '순위'만 쓰므로 스케일 문제가 원천적으로 없다.
    score(d) = Σ_i 1 / (k + rank_i(d)),  k=60
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from build_index import ko_tokenize, load_chunks
from config import CFG

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


class HybridRetriever:
    def __init__(self,
                 chunks_path: Path | None = None,
                 use_reranker: bool = True,
                 trust_weight: float = 0.0,
                 translate_query: bool = True,
                 dedup_threshold: float = 0.75,
                 expand_query: bool = True,
                 encoder=None):
        """
        trust_weight: 출처 신뢰도 가산점 계수 (0이면 미사용).
            final = fusion_score * (1 + trust_weight * (trust - 0.6))
            학회 가이드라인·교과서를 온라인 정보보다 위로 올리고 싶을 때 0.3~0.5 권장.
            반드시 ablation으로 효과를 확인하고 쓸 것.
        """
        self.chunks = load_chunks(chunks_path)
        self.id2idx = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}
        self.trust_weight = trust_weight
        self.translate_query = translate_query
        self.dedup_threshold = dedup_threshold
        self.expand_query = expand_query
        self._exp_cache: dict[str, str] = {}
        self._trans_cache: dict[str, str] = {}

        # --- BM25 (bm25s) ---
        self.bm25 = None
        _bm25_dir = CFG.bm25_path.with_suffix("")
        if _bm25_dir.exists():
            import bm25s
            self.bm25 = bm25s.BM25.load(str(_bm25_dir), mmap=False)
            with open(_bm25_dir / "chunk_ids.json", encoding="utf-8") as f:
                self.bm25_ids = json.load(f)

        # --- Dense ---
        self.index = None
        if CFG.faiss_path.exists():
            import faiss
            from sentence_transformers import SentenceTransformer
            self.index = faiss.read_index(str(CFG.faiss_path))
            with open(CFG.faiss_path.with_suffix(".ids.json"), encoding="utf-8") as f:
                self.dense_ids = json.load(f)
            # ★ 외부에서 이미 로드한 모델이 있으면 재사용한다.
            #   app.py 고정 셀이 embed_model 을 따로 만들기 때문에, 여기서 또 로드하면
            #   BGE-m3 가 GPU 에 두 번 올라가 리랭커까지 얹을 때 OOM 이 난다.
            if encoder is not None:
                self.encoder = encoder
            else:
                self.encoder = SentenceTransformer(CFG.embed_model)
                self.encoder.max_seq_length = CFG.embed_max_len

        # --- Reranker (지연 로딩) ---
        self._reranker = None
        self.use_reranker = use_reranker

    # -----------------------------------------------------------------
    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(CFG.rerank_model, max_length=512)
        return self._reranker

    # -----------------------------------------------------------------
    def _translate_query(self, query: str) -> str:
        """한국어 질문을 영문 의학 용어로 번역.

        ★ 왜 필요한가: 코퍼스의 68%가 영문(online_clin, online_pt)인데 BM25는
          어휘 매칭이라 한국어 질문으로는 영문 청크를 원리적으로 찾을 수 없다.
          실측 결과 BM25 단독은 무관한 한국어 문서를 억지로 상위에 올렸고,
          RRF에서 Dense가 찾은 정답을 밀어냈다. 질문을 번역해 영문 BM25도
          함께 돌리면 BM25가 코퍼스 전체를 볼 수 있게 된다."""
        if query in self._trans_cache:
            return self._trans_cache[query]
        try:
            import anthropic
            client = anthropic.Anthropic()
            r = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=300,
                system=("You translate Korean medical questions into English. "
                        "Output ONLY the translation, using standard medical terminology. "
                        "No explanation, no preamble."),
                messages=[{"role": "user", "content": query}],
            )
            out = "".join(b.text for b in r.content if hasattr(b, "text")).strip()
        except Exception as e:
            print(f"[warn] 번역 실패({e}) — 원문으로만 검색합니다")
            out = ""
        self._trans_cache[query] = out
        return out

    def _expand_query(self, query: str) -> str:
        """질문이 함의하는 의학 용어를 뽑아 검색어로 확장한다.

        ★ 답변을 생성하는 게 아니라 '검색어'만 만든다. 최종 답변의 근거는
          여전히 실제로 검색된 원문이므로, 모델 지식이 답변에 새는 일은 없다."""
        if query in self._exp_cache:
            return self._exp_cache[query]
        try:
            import anthropic
            client = anthropic.Anthropic()
            r = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=150,
                system=("의학 질문을 검색용 키워드로 확장하세요. "
                        "질문이 다루는 질환·검사·약물·기전의 정식 명칭과 영문 용어를 "
                        "쉼표로 나열하세요. 설명이나 문장은 쓰지 말고 용어만 출력하세요. "
                        "질문에 없더라도 임상적으로 직결되는 핵심 용어는 포함하세요."),
                messages=[{"role": "user", "content": query}],
            )
            out = "".join(b.text for b in r.content if hasattr(b, "text")).strip()
            # 마크다운 헤더·불릿을 제거한다 — "검색용", "키워드" 같은 단어가
            # BM25 토큰이 되어 노이즈로 작용한다.
            out = "\n".join(l for l in out.split("\n")
                            if not l.strip().startswith("#")).strip()
        except Exception as e:
            print(f"[warn] 질의 확장 실패({e})")
            out = ""
        self._exp_cache[query] = out
        return out

    def _bm25_rank(self, query: str, k: int) -> list[tuple[str, float]]:
        """한국어 원문 + 영문 번역으로 각각 BM25를 돌리고 RRF로 합친다.

        두 결과를 먼저 하나로 합치는 이유: 나중에 Dense와 다시 RRF할 때
        BM25 계열이 두 표(한국어/영문)를 갖게 되면 Dense 대비 가중치가
        2배가 되어버린다."""
        if self.bm25 is None:
            return []

        def _rank_one(q: str) -> list[tuple[str, float]]:
            toks = ko_tokenize(q)
            if not toks:
                return []
            # bm25s 는 쿼리를 배치로 받으므로 [toks] 로 감싸고 [0] 으로 꺼낸다
            docs, scores = self.bm25.retrieve([toks], k=k, show_progress=False)
            return [(self.bm25_ids[int(i)], float(s))
                    for i, s in zip(docs[0], scores[0]) if s > 0]

        ko_hits = _rank_one(query)
        if not self.translate_query:
            return [ko_hits]

        en_query = self._translate_query(query)
        en_hits = _rank_one(en_query) if en_query else []

        # ★ 질의 확장.
        #   긴 임상 질문은 Dense 벡터에서 핵심 조건이 희석된다. 실측 —
        #   "만성 신장질환 + 마취 전 + 심장 부정맥 예방" 질문에서 정답 근거
        #   (고칼륨혈증-부정맥)가 11위에 머물고 top-8 에 들지 못했다.
        #   질문이 함의하는 의학 용어를 뽑아 별도 BM25 표로 투입해 이를 보완한다.
        exp_hits = []
        if self.expand_query:
            exp_query = self._expand_query(query)
            if exp_query:
                exp_hits = _rank_one(exp_query)

        # ★ 여기서 합치지 않고 두 목록을 그대로 돌려준다.
        #   search()에서 Dense와 함께 3-way RRF로 한 번에 융합하기 위함.
        #   미리 합치면 BM25 계열이 하나의 표로 뭉쳐져, 한국어 무매칭 결과가
        #   영문 정답을 절반씩 밀어내는 구조가 그대로 남는다.
        return [h for h in (ko_hits, en_hits, exp_hits) if h]

    def _dense_rank(self, query: str, k: int) -> list[tuple[str, float]]:
        if self.index is None:
            return []
        q = self.encoder.encode([query], normalize_embeddings=True,
                                convert_to_numpy=True).astype("float32")
        sim, idx = self.index.search(q, k)
        return [(self.dense_ids[i], float(s)) for s, i in zip(sim[0], idx[0]) if i >= 0]

    @staticmethod
    def _rrf(rankings: list[list[tuple[str, float]]], k: int = CFG.rrf_k) -> dict[str, float]:
        fused: dict[str, float] = {}
        for ranking in rankings:
            for rank, (cid, _) in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank + 1)
        return fused

    # -----------------------------------------------------------------
    def search(self, query: str, top_k: int = CFG.top_k_final,
               mode: str = "hybrid_rerank") -> list[dict]:
        assert mode in MODES, f"mode must be one of {MODES}"

        # sparse 는 이제 '순위 목록들의 리스트' (한국어 BM25, 영문 BM25)
        sparse_lists = self._bm25_rank(query, CFG.top_k_sparse) if mode != "dense" else []
        dense = self._dense_rank(query, CFG.top_k_dense) if mode != "bm25" else []

        if mode == "bm25":
            fused = self._rrf(sparse_lists) if sparse_lists else {}
        elif mode == "dense":
            fused = {cid: 1.0 / (CFG.rrf_k + r + 1) for r, (cid, _) in enumerate(dense)}
        else:
            # ★ 3-way RRF: 한국어 BM25 / 영문 BM25 / Dense 를 각각 독립된 표로 취급.
            #   실측 근거 — 한국어 코퍼스(32%)에 답이 없는 질의에서 BM25는 빈손으로
            #   돌아오지 않고 '지역/사회/영향' 같은 흔한 단어로 무관 문서를 올린다.
            #   2-way(BM25 합본 vs Dense)로 묶으면 이 무매칭 결과가 BM25 표의 절반을
            #   차지해 영문 정답을 밀어내지만, 3-way 로 나누면 정답 청크는 영문 BM25와
            #   Dense 양쪽에서 표를 받아 상위로 올라온다.
            fused = self._rrf(list(sparse_lists) + [dense])

        if not fused:
            return []

        if self.trust_weight:
            for cid in fused:
                c = self.chunks[self.id2idx[cid]]
                fused[cid] *= 1 + self.trust_weight * (c.get("trust", 0.6) - 0.6)

        ranked = sorted(fused.items(), key=lambda x: -x[1])

        # --- 리랭킹 ---
        if mode == "hybrid_rerank" and self.use_reranker:
            cand = ranked[:CFG.rerank_candidates]
            pairs = [(query, self.chunks[self.id2idx[cid]]["text"]) for cid, _ in cand]
            scores = self.reranker.predict(pairs, show_progress_bar=False)
            ranked = sorted(zip([c for c, _ in cand], scores), key=lambda x: -x[1])

        # ★ 근사 중복 제거.
        #   AI Hub 원본은 같은 자료를 다른 출처 유형으로 중복 수록한다
        #   (예: 동일 내용이 lecture 와 guideline_soc 양쪽에 존재).
        #   실측: Validation 5건 중 3건에서 top-8 안에 중복이 발생했고,
        #   심한 경우 동일 청크가 3자리를 차지해 다양한 근거를 볼 기회를 잃었다.
        #   자카드 유사도 실측 — 중복 쌍 0.812 / 비중복 쌍 0.062 로 명확히 갈려
        #   임계값 0.75 로 둔다.
        out, kept_tokens = [], []
        for cid, score in ranked:
            if len(out) >= top_k:
                break
            c = dict(self.chunks[self.id2idx[cid]])
            toks = set(ko_tokenize(c["text"]))
            if any(len(toks & prev) / len(toks | prev) >= self.dedup_threshold
                   for prev in kept_tokens if (toks | prev)):
                continue
            kept_tokens.append(toks)
            c["rank"] = len(out) + 1
            c["score"] = float(score)
            out.append(c)
        return out

    # -----------------------------------------------------------------
    def format_context(self, hits: list[dict], max_chars: int = 6000) -> str:
        """LLM 프롬프트에 넣을 근거 블록. [1] [2] 인용 번호를 강제하기 위한 포맷."""
        parts, total = [], 0
        for h in hits:
            src = h.get("title") or h["src_file"]
            block = f"[{h['rank']}] (출처유형: {h['source_type']}, 신뢰도: {h['trust']:.2f}, 문서: {src})\n{h['text']}"
            if total + len(block) > max_chars:
                break
            parts.append(block)
            total += len(block)
        return "\n\n".join(parts)


# ---------------------------------------------------------------------------
def _show(hits: list[dict]) -> None:
    if not hits:
        print("  (검색 결과 없음)")
        return
    for h in hits:
        print(f"\n[{h['rank']}] score={h['score']:.4f}  {h['source_type']}(trust {h['trust']:.2f})  {h['chunk_id']}")
        print("   " + h["text"][:300].replace("\n", " ") + "...")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", type=str, default=None)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--mode", default="hybrid_rerank", choices=MODES)
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--trust-weight", type=float, default=0.0)
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()

    r = HybridRetriever(use_reranker=not args.no_rerank, trust_weight=args.trust_weight)
    print(f"청크 {len(r.chunks):,} / BM25 {'O' if r.bm25 else 'X'} / Dense {'O' if r.index else 'X'}")

    if args.query:
        _show(r.search(args.query, args.top_k, args.mode))
    if args.interactive or not args.query:
        while True:
            try:
                q = input("\n질문> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q or q in {"exit", "quit"}:
                break
            _show(r.search(q, args.top_k, args.mode))


if __name__ == "__main__":
    main()
