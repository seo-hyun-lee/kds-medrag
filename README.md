# RAG와 자동 근거검증 기반 임상 의사결정 지원 시스템

> "AI가 정답을 맞히는 것과, 그 답을 믿을 수 있는 것은 다른 문제다."

2026 K-DATA SCIENCE 해커톤(주제 4, 주식회사 아이들) 본선 출품작입니다.
의학 질문에 근거를 검색해 답하고, **답변의 각 문장이 인용한 근거에 실제로 적혀 있는지를 별도 모델이 다시 판정**해 화면에 색으로 표시합니다.

- 팀 근거있조: 이서현, 정지윤 (고려대학교)
- 수상: 한국연구재단 이사장상 (2026.09)

![demo](docs/demo.png)

## 핵심 아이디어

1. **생성과 판정의 모델 분리.** 답변은 Claude Haiku가 쓰고, 근거 판정은 Claude Sonnet이 합니다. 같은 모델이 자기 답을 채점할 때 생기는 자기선호 편향을 피하기 위한 구조입니다.
2. **판정 기준은 "사실인가"가 아니라 "출처에 적혀 있는가".** 문장마다 SUPPORTED / PARTIAL / UNSUPPORTED / NO_CITATION 중 하나로 판정합니다.
3. **근거가 부족하면 답을 지어내지 않습니다.** "제공된 근거만으로는 판단하기 어렵습니다"라고 답하고 부족한 정보를 명시하며, 다중턴 문진에서는 필요한 정보를 되묻습니다.
4. **평가를 누수와 분리.** Validation 문항을 Training과의 최대 유사도로 구간화해, 유사 문항이 없는 구간(`<0.80`)의 성능을 따로 보고합니다.

## 시스템 구조

| 단계 | 내용 |
|---|---|
| 1. 응급 감지 | 규칙 기반 선별. 검색·생성보다 먼저 실행 |
| 2. 근거 검색 | 3-way RRF(한국어 BM25 / 영문 BM25 / Dense) + 질의 확장 |
| 3. 답변 생성 | 소거법 감별진단, 후보별 순위와 확신도 (Claude Haiku) |
| 4. 근거 검증 | 문장 단위 판정 (Claude Sonnet) |
| 5. 색상 표시 | 판정 결과를 문장별 색상과 툴팁(판정 이유)으로 표시 |
| 6. 환자 안전 재검증 | 환자 모드에서 미검증 문장 필터링 → 재생성 → 재판정 |

### 검색

- 지식베이스: QA 12,228쌍(Training) + 원천데이터 195,109 청크
- QA 인덱스와 원천데이터 인덱스를 각각 검색한 뒤 RRF로 융합 (QA 0.3 : 원천 0.7, top-8)
- Dense: BGE-m3 + FAISS / Sparse: Kiwi 형태소 분석 기반 BM25
- 코퍼스의 68%가 영문이라, 질의를 번역해 영문 BM25를 병행
- 질의 확장: 질문이 함의하는 의학 용어(정식 명칭, 영문 용어)를 LLM으로 뽑아 검색어에 추가
- Jaccard 0.75 기준 근사 중복 제거
- 리랭커는 도입 전후 비교에서 개선 0건, 악화 5건(p = 0.062)으로 최종 구성에서 제외

### 근거 검증

1. 구조 검사: 문장마다 인용이 있는지, 존재하는 번호를 가리키는지 확인 (LLM 호출 없음)
2. 판정: 인용된 참고자료가 그 문장을 실제로 뒷받침하는지 판정 모델이 판단
3. 표시: 문장별 색상 렌더링

### 의료진 / 환자 이중 모드

환자 모드는 판정 결과로 답변을 한 번 더 거릅니다. UNSUPPORTED와 NO_CITATION 문장은 숨기고, PARTIAL은 "추가 확인이 필요한 정보" 영역으로 분리한 뒤, 남은 문장만으로 답변을 다시 쓰고 재판정합니다.

### 다중턴 문진

정보가 부족하면 되묻고, 답을 반영해 다시 판단합니다.

- 응급 감지는 매 턴 최우선으로 실행
- 되묻는 턴에는 근거 판정을 하지 않고, 최종 답변에만 판정
- 검색은 정보가 충분하다고 판정된 뒤 누적 대화를 합친 질의로 한 번만 실행
- 되묻기 상한 5회

## 데이터

[AI Hub 「전문 의학지식 데이터」](https://aihub.or.kr) (dataSetSn=71874, 13개 진료과)를 사용했습니다.
**데이터는 이 저장소에 포함되어 있지 않습니다.** AI Hub에서 직접 내려받아야 합니다.

| 구분 | 용도 |
|---|---|
| Training QA 12,228쌍 | 지식베이스 |
| Validation QA 1,528쌍 | 평가 전용 (지식베이스와 완전 분리) |
| 원천데이터 A티어: 국내 학회 가이드라인, 교과서, 강의록 | 지식베이스 |
| 원천데이터 B티어: 영문 논문, 국제기관·정부기관 가이드라인, 임상 온라인 자료 | 지식베이스 |
| 원천데이터 C티어: 의약품 허가정보 | 제외 (임상 문항에 노이즈) |

Validation 문항의 74.8%(1,143개)는 Training 내 최대 코사인 유사도가 0.80 미만입니다. 자세한 분포는 [`results/leakage_report.md`](results/leakage_report.md)에 있습니다.

## 결과

### 검색 (Validation `<0.80` 구간, n=50, LLM 판정)

| 지표 | 질의 확장 전 | 질의 확장 후 |
|---|---:|---:|
| Hit@8 | 0.56 | **0.72** |
| 평균 관련성 | 0.458 | 0.595 |
| MRR | 0.386 | 0.482 |

Hit@8은 상위 8개 안에 정답을 직접 뒷받침하는 근거가 있는 질문의 비율입니다.

### 답변 근거 충실성 (의료진 모드, n=30)

| 지표 | 값 | 의미 |
|---|---:|---|
| 인용률 | 57.5% | 주장에 근거 번호를 붙였는가 |
| 인용된 주장 중 지지율 | 69.8% | 붙인 근거가 실제로 뒷받침하는가 |
| 환각 의심 | 4.9% | UNSUPPORTED 비율 |
| 존재하지 않는 번호 인용 | 0건 | |

인용률과 지지율은 원인이 달라 분리해 보고합니다. 인용률이 낮은 것은 "근거 없는 내용에는 인용을 붙이지 않는다"는 규칙이 작동한 결과이고, 억지로 붙이게 하면 인용률은 오르지만 지지율이 떨어집니다.

### 판정 모델 검증

| 대상 | 비교 | N | 일치율 | κ |
|---|---|---:|---:|---:|
| 근거 판정 | 모델 vs 사람 1인 | 46 문장 | 95.7% | **0.940** |
| 검색 관련성 판정 | 모델 vs 사람 2인 | 60 | 73.3% | 0.443 (가중 0.569) |
| 검색 관련성 (참고) | 사람 vs 사람 | 80 | 75.0% | 0.587 (가중 0.688) |

근거 판정의 불일치 2건은 모두 모델이 사람보다 보수적으로 판정한 경우입니다.

### No-RAG 대비 정답률

객관식 400문항 (Validation, 완전 대응표본)

| 조건 | 정확도 | 95% CI (Wilson) |
|---|---:|---|
| No-RAG | 84.2% | [80.4%, 87.5%] |
| QA-RAG | 85.5% | [81.7%, 88.6%] |
| Fused-RAG | 82.8% | [78.7%, 86.1%] |

Cochran's Q = 2.43, p = 0.297로 **세 조건 간 유의한 차이가 없습니다.** 사전 지정한 주 평가지표인 `<0.80` 구간(n=274)에서도 No-RAG 83.9% → Fused 84.7%(Holm p = 1.0)로 개선을 확인하지 못했습니다. 전체 분석은 [`results/3arm_ablation.md`](results/3arm_ablation.md)에 있습니다.

![3arm](results/3arm_accuracy.png)

서술형·단답형 50문항 (LLM 채점, 2점 만점)

| 조건 | 2점 비율 | 평균 점수 |
|---|---:|---:|
| No-RAG | 0.74 | 1.62 |
| QA-RAG | 0.36 | 0.90 |
| Fused-RAG | 0.62 | 1.36 |

## 한계

- **No-RAG 대비 정답률 개선은 확인하지 못했습니다.** 객관식은 No-RAG가 이미 84.2%라 개선 여지가 작았고, 서술형·단답형에서는 Fused가 No-RAG보다 낮았습니다. 열세 사례를 분해하면 검색 실패, 코퍼스 범위 밖, 근거 부족 시 판단 유보(설계대로 작동), 답변 불완전으로 나뉩니다.
- 응답 시간이 20~30초입니다. 검색은 0.4초이고 나머지는 생성·판정 LLM 호출입니다.
- 검색 평가(n=50)와 근거 충실성 평가(n=30)는 표본이 작습니다.
- 검색 관련성 판정은 사람 간 일치도도 κ 0.587에 그쳐, 판단 여지가 큰 과제입니다.

## 저장소 구조

```
├── config.py                공통 설정 (경로, 모델, 검색 파라미터, 출처 코드표)
├── colab_bootstrap.py       Colab 환경 준비 (원본은 로컬로 복사, 산출물은 Drive에 저장)
├── inspect_data.py          데이터 폴더 구조와 JSON 스키마 확인
├── inspect_sources.py       원천데이터 출처 코드 확인
├── preflight.py             청킹·임베딩 전 사전 점검 (출처 매핑, 예상 청크 수)
├── load_data.py             QA와 원천 코퍼스 로딩
├── chunk.py                 문장 경계 유지 청킹
├── contextualize.py         청크에 문서 맥락 요약 부착 (Batch API)
├── build_index.py           BM25 + BGE-m3/FAISS 인덱스 구축
├── qa_index_split.py        Training 전용 QA 인덱스, Validation 근접도 분석
├── retrieve.py              원천데이터 하이브리드 검색 (HybridRetriever)
├── fuse.py                  QA 검색 결과와 원천데이터 검색 결과를 RRF로 융합
├── verify.py                답변 생성, 문장 단위 근거 판정, 색상 렌더링
├── app.py                   Gradio 단일 질의 데모
├── multiturn.py             Gradio 다중턴 문진 데모
├── progress.py              데모 화면의 단계별 진행 상태 표시
├── eval_3arm.py             No-RAG / QA-RAG / Fused 객관식 비교
├── eval_baseline.py         No-RAG vs QA-RAG 객관식 비교
├── eval_freeform.py         서술형·단답형 채점
├── eval_search_ablation.py  검색 구성 비교 (LLM 판정)
├── eval_answer_quality.py   인용률, 지지율, 환각률
├── eval_llm_judge.py        판정 모델과 사람 라벨 일치도
├── judge_retrieval.py       검색 관련성 LLM 판정
├── eval_retrieval.py        어휘 중첩 기반 검색 평가 (LLM 판정으로 대체)
├── diagnose_chunk.py, diagnose_mcq.py   진단 스크립트
├── notebooks/               Colab 실행 노트북
├── results/                 평가 리포트와 요약 수치
└── docs/                    그림, 라벨링 기준표
```

## 실행

Google Colab(GPU)과 Google Drive 환경에서 개발했습니다. 경로는 환경변수 `MEDRAG_RAW`(AI Hub 데이터 압축 해제 루트)와 `MEDRAG_WORK`(인덱스·캐시·결과 저장 위치)로 지정하고, Colab에서는 `colab_bootstrap.bootstrap()`이 설정합니다.

**1. 환경**

```python
!pip install -q anthropic faiss-cpu sentence-transformers rank_bm25 bm25s kiwipiepy gradio

import os
from google.colab import userdata
os.environ["ANTHROPIC_API_KEY"] = userdata.get("ANTHROPIC_API_KEY")

from colab_bootstrap import bootstrap
paths = bootstrap()
```

**2. 인덱스 구축** (최초 1회)

```bash
python preflight.py                     # 출처 매핑 점검
python load_data.py                     # QA, 코퍼스 로딩
python chunk.py --tiers A B             # 청킹
python build_index.py --bm25 --dense    # 인덱싱 (중단 후 재실행 시 이어서 진행)
python qa_index_split.py --build --leakage   # Training QA 인덱스, 근접도 분석
```

**3. 데모**

QA 인덱스(`index`, `train`, `embed_model`)는 `notebooks/RAG.ipynb`의 첫 셀에서 로드합니다.

```python
from retrieve import HybridRetriever
r = HybridRetriever(use_reranker=False, translate_query=True,
                    expand_query=True, encoder=embed_model)

import app
app.launch(index, train, embed_model, retriever=r)          # 단일 질의

import multiturn
multiturn.launch(index, train, embed_model, retriever=r)    # 다중턴 문진
```

**4. 평가**

```python
import eval_3arm
res, md = eval_3arm.run(index, train, embed_model, retriever=r, n=400, doc_k=8)
eval_3arm.plot(res)
```
