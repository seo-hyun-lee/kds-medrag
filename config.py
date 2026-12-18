"""
공통 설정. 모든 스크립트가 여기서 경로/모델명을 읽어간다.
경로는 환경변수로 덮어쓸 수 있음:  MEDRAG_RAW=/path/to/data python build_index.py
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_path(key: str, default: str) -> Path:
    return Path(os.environ.get(key, default)).expanduser().resolve()


@dataclass
class Config:
    # ---------- 경로 ----------
    # AI Hub 압축 해제 루트 (하위에 원천데이터/ 라벨링데이터/ 가 있는 폴더)
    raw_dir: Path = field(default_factory=lambda: _env_path("MEDRAG_RAW", "data/raw"))
    # 중간 산출물 (청크, 임베딩, 인덱스)
    work_dir: Path = field(default_factory=lambda: _env_path("MEDRAG_WORK", "data/work"))

    # ---------- 청킹 ----------
    chunk_tokens: int = 500
    chunk_overlap_tokens: int = 100
    min_chunk_chars: int = 80          # 이보다 짧은 조각은 버림 (목차/머리말 노이즈)
    min_doc_chars: int = 200

    # ---------- 모델 ----------
    embed_model: str = "BAAI/bge-m3"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    embed_batch: int = 32
    embed_shard: int = 2000            # 이 단위로 .npy 저장 → 중단돼도 이어서 실행 가능
    embed_max_len: int = 1024

    # ---------- 검색 ----------
    # ★ A+B(195,109개) 확장 후 hybrid가 bm25 단독보다 못한 현상이 있어 150으로
    #   올려봤다. 결과: hybrid(리랭커 전)는 개선됐지만, 실제 배포 모드인
    #   hybrid_rerank는 오히려 나빠짐(R@10 0.184->0.163, tau=0.5, n=49).
    #   rerank_candidates(30/50)는 무관함을 확인 — 범인은 top_k 자체.
    #   다만 이 차이는 49문항 중 약 1문항 수준이라 표본 노이즈일 가능성이
    #   높고, 이 스케일에서 더 튜닝해봤자 신호를 못 얻는다. 원래 값(50)이
    #   지금까지 나온 근거로는 최소한 더 나쁘지 않으므로 복귀. 파라미터
    #   튜닝은 Validation 전체(1,528건)로 정량평가를 키운 뒤 재론할 것.
    top_k_sparse: int = 50
    top_k_dense: int = 50
    rrf_k: int = 60                    # RRF 상수. 클수록 상위 랭크 가중치가 완만해짐
    top_k_final: int = 10
    rerank_candidates: int = 30        # 리랭커에 넣을 후보 수 (CPU면 20 이하 권장)

    # BM25 토큰으로 살릴 형태소 태그.
    # NNG 일반명사 / NNP 고유명사 / SL 외국어(영문 의학용어) / SN 숫자 / SH 한자 / XR 어근
    kiwi_keep_tags: tuple = ("NNG", "NNP", "SL", "SN", "SH", "XR")

    @property
    def chunks_path(self) -> Path:
        return self.work_dir / "chunks.jsonl"

    @property
    def docs_path(self) -> Path:
        """chunk.py가 청킹 직전 문서 원문을 doc_id별로 1건씩 저장하는 곳.
        Contextual Retrieval(contextualize.py)이 청크가 문서 전체에서
        어디에 위치하는지 판단할 때 이 원문을 읽는다."""
        return self.work_dir / "docs.jsonl"

    @property
    def qa_path(self) -> Path:
        return self.work_dir / "qa.parquet"

    @property
    def emb_dir(self) -> Path:
        return self.work_dir / "emb"

    @property
    def faiss_path(self) -> Path:
        return self.work_dir / "faiss.index"

    @property
    def bm25_path(self) -> Path:
        return self.work_dir / "bm25.pkl"

    def ensure_dirs(self) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.emb_dir.mkdir(parents=True, exist_ok=True)


CFG = Config()


# ---------------------------------------------------------------------------
# AI Hub 「전문 의학지식 데이터」 코드표 (데이터 설명서 기준)
# ---------------------------------------------------------------------------
DOMAIN_MAP = {
    "1": "외과", "2": "예방의학", "3": "정신건강의학과", "4": "신경과/신경외과",
    "5": "피부과", "6": "안과", "7": "이비인후과", "8": "비뇨의학과",
    "9": "방사선종양학과", "10": "병리과", "11": "마취통증의학과", "12": "의료법규",
    "13": "기타", "14": "산부인과", "15": "소아청소년과", "16": "응급의학과", "17": "내과",
}

QTYPE_MAP = {"1": "객관식", "2": "단답형", "3": "서술형"}

# qa_id 앞자리 = 구축 기관 (설명서 기재. 실제 데이터로 반드시 검증할 것)
INSTITUTION_MAP = {
    "1": "보라매병원", "2": "삼성서울병원", "3": "서울대병원",
    "4": "서울성모병원", "5": "세브란스병원", "6": "크라우드웍스",
}

# ---------------------------------------------------------------------------
# 출처 유형별 신뢰 가중치.
# 하이브리드 랭킹에서 동점 처리 / 가산점에 사용하고, 답변 화면에서 근거 등급으로 노출한다.
# (발표에서 "모든 근거를 동등하게 취급하지 않았다"는 설계 근거가 됨)
# ---------------------------------------------------------------------------
SOURCE_TRUST = {
    "guideline_intl": 1.00,   # 국제기관 가이드라인
    "guideline_soc": 1.00,    # 학회 가이드라인
    "guideline_gov": 1.00,    # 정부기관 가이드라인
    "textbook": 0.95,         # 의학 교과서
    "paper": 0.85,            # 학술 논문 및 저널
    "online": 0.65,           # 온라인 의료 정보 제공 사이트
    "lecture": 0.80,          # 의대 강의록 · 병원 자료
    "online_clin": 0.70,      # 임상의 대상 온라인 (wikidoc, Medscape)
    "online_pt": 0.65,        # 환자 대상 온라인 (MedlinePlus)
    "consent": 0.55,          # 수술/검사/기타 동의서
    "drug_label": 0.70,       # 의약품 허가정보 (약물 문항엔 유용, 임상판단엔 약함)
    "unknown": 0.60,
}

# ---------------------------------------------------------------------------
# 출처 판정
#
# 실측 결과 원천데이터의 출처 정보는 파일 경로가 아니라 JSON 필드에 있다:
#   {"c_id": "10_1", "domain": 1, "source": 1, "source_spec": "cdc",
#    "creation_year": 2023, "content": "..."}
# 따라서 source_spec(문자열) -> source(숫자) -> 경로 순으로 판정한다.
#
# ★ inspect_sources.py 를 돌려 실제 코드 목록을 확인한 뒤 아래를 채울 것.
#   여기 없는 코드는 unknown 으로 떨어지고, unknown 이 많으면 필터가 다 걸러낸다.
# ---------------------------------------------------------------------------
SOURCE_SPEC_MAP = {
    # ── A티어: 한국어 임상지식 (질문과 언어·유형이 정확히 일치. 최우선) ──
    "영상의학회":   "guideline_soc",
    "안과학회":     "guideline_soc",
    "비뇨의학회":   "guideline_soc",
    "통증학회":     "guideline_soc",
    "신경외과학회": "guideline_soc",
    "중환자의학회": "guideline_soc",
    "대한의학회":   "guideline_soc",
    "guide_kr":     "guideline_soc",
    "harrison-21":  "textbook",       # 해리슨 내과학
    "campbell":     "textbook",       # 캠벨 비뇨기과학
    "성균관대학교 의과대학 학생강의록": "lecture",
    "세브란스병원": "lecture",

    # ── B티어: 영문 임상지식 (양이 압도적. BGE-m3 다국어로 교차언어 검색) ──
    "cochrane library": "paper",      # 체계적 문헌고찰
    "who":              "guideline_intl",
    "cdc":              "guideline_gov",
    "medscape":         "online_clin",
    "wikidoc":          "online_clin",
    "medlineplus":      "online_pt",  # 환자 대상 설명 → 환자 모드에 유용

    # ── C티어: 의약품 허가정보 (문서의 31%. 약물 문항 외엔 노이즈) ──
    "nedrug":           "drug_label",
}

# ---------------------------------------------------------------------------
# source(숫자) 폴백 — spec 이 매핑에 없거나 리스트 형태일 때 사용.
#
# ★ 아래 값은 20,000건 샘플의 (source, source_spec) 교차표에서 추론한 것이다.
#   preflight.py 를 전수로 돌려 반드시 검증하고 수정할 것.
#   특히 source 6 은 ['10984','docx'] 같은 리스트형 spec 이 몰려 있는 구간이라
#   이 폴백이 없으면 의학 교과서가 통째로 unknown 으로 빠진다.
# ---------------------------------------------------------------------------
SOURCE_CODE_MAP = {
    1: "paper",           # Cochrane Library, cdc, guide_kr
    2: "online_clin",     # nedrug, wikidoc, medlineplus, cdc
    4: "guideline_soc",   # 각 학회
    5: "guideline_intl",  # who, Medscape
    6: "textbook",        # Harrison-21, Campbell, 리스트형 spec
    7: "lecture",         # 학생강의록, 병원자료, 학회 발표
}

# ---------------------------------------------------------------------------
# 코퍼스 티어 — 한 번에 전부 넣지 말고 티어별로 실험한다.
#   A: 한국어 임상지식. 질문과 언어·유형이 정확히 일치. 양이 적어 2분이면 인덱싱 끝.
#   B: 영문 임상지식. 양이 압도적. BGE-m3 다국어라 한국어 질문으로 검색 가능.
#   C: 의약품 허가정보. 문서의 31%지만 국시형 임상 문항엔 노이즈.
# ---------------------------------------------------------------------------
TIERS = {
    "A": ("guideline_soc", "textbook", "lecture"),
    "B": ("paper", "guideline_intl", "guideline_gov", "online_clin", "online_pt"),
    "C": ("drug_label",),
}


def tier_types(*tiers: str) -> tuple:
    """TIERS 조합을 source_type 튜플로 펼친다. tier_types('A','B')"""
    out = []
    for t in tiers:
        out += list(TIERS[t.upper()])
    return tuple(dict.fromkeys(out))

# 경로 기반 판정 (마지막 폴백)
SOURCE_PATH_RULES = [
    ("국제기관", "guideline_intl"),
    ("학회", "guideline_soc"),
    ("정부기관", "guideline_gov"),
    ("가이드라인", "guideline_soc"),
    ("교과서", "textbook"),
    ("논문", "paper"),
    ("저널", "paper"),
    ("온라인", "online"),
    ("동의서", "consent"),
]
