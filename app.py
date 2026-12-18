"""
STEP 8. Gradio 데모 (영상 녹화용).

네 장면을 한 화면에:
  1. 질문 -> 검색된 참고자료(유사도 표시) -> 답변 -> 문장별 근거 색상
  2. 의료진 / 환자 모드 토글
  3. 응급 증상 감지 경고 배너
  4. 검색 참고자료 유사도 표시

Colab 사용:
    import app, importlib; importlib.reload(app)
    app.launch(index, train, embed_model)      # share=True 공개링크가 뜬다

의존성: 앞서 만든 verify.py 를 그대로 재사용한다 (생성·판정·렌더링·응급감지).
"""
from __future__ import annotations

import html
import re
import pandas as pd

import verify
from config import CFG


# ---------------------------------------------------------------------------
# 응급 감지 (verify 에 없으면 여기 정의)
# ---------------------------------------------------------------------------
EMERGENCY_PATTERNS = [
    r"의식\s*(?:소실|없|잃)", r"호흡\s*곤란", r"숨\s*(?:을\s*)?못\s*쉬",
    r"흉통", r"가슴\s*(?:이\s*)?(?:아프|답답|조이)", r"각혈", r"토혈",
    r"경련", r"발작", r"마비", r"말이\s*어눌", r"한쪽\s*(?:팔|다리).{0,6}(?:힘|마비)",
    r"대량\s*출혈", r"피가\s*멈추지", r"자살", r"음독", r"아나필락시스", r"쇼크",
]


def is_emergency(text: str) -> bool:
    return any(re.search(p, text) for p in EMERGENCY_PATTERNS)


# ---------------------------------------------------------------------------
# 답변 후처리 — 모델이 내부 판단 과정을 노출하는 경우 제거
# ---------------------------------------------------------------------------
# COMBINED_SYSTEM 은 "유형(A)/(B) 판단은 내부적으로만" 이라고 지시하지만, 모델이
# "## 질문 분석 / 이 질문은 유형(B)입니다" 처럼 노출하는 경우가 있다. 프롬프트만으로는
# 100% 막히지 않으므로 렌더링 전에 잘라낸다. 판정(judge_grounding) 이전에 적용해야
# 근거 없는 메타 문장이 환각으로 잘못 집계되지 않는다.
_META_HEADING = re.compile(
    r"^\s*#{1,6}\s*(질문\s*분석|질문\s*유형|분석|유형\s*판단)\s*$",
    re.MULTILINE)
_ANSWER_HEADING = re.compile(r"^\s*#{1,6}\s*(답변|답)\s*$", re.MULTILINE)
_TYPE_SENTENCE = re.compile(
    r"^.*(?:유형\s*\([AB]\)|유형\s*[AB])\s*(?:입니다|이다|로\s*판단)[^\n]*\n?",
    re.MULTILINE)


def strip_meta_sections(text: str) -> str:
    """'## 질문 분석' 섹션과 유형 판단 문장을 답변에서 제거한다."""
    if not text:
        return text

    m = _META_HEADING.search(text)
    if m:
        # 질문 분석 헤딩부터 다음 '## 답변' 헤딩(또는 구분선)까지 잘라낸다
        rest = text[m.end():]
        nxt = _ANSWER_HEADING.search(rest)
        if nxt:
            text = text[:m.start()] + rest[nxt.end():]
        else:
            # '## 답변' 이 없으면 구분선(---) 이나 다음 헤딩까지만 제거
            sep = re.search(r"^\s*(?:---+|#{1,6}\s+\S)", rest, re.MULTILINE)
            text = text[:m.start()] + (rest[sep.start():] if sep else rest)

    # 헤딩 없이 유형 문장만 나온 경우도 제거
    text = _TYPE_SENTENCE.sub("", text)
    # 남은 선행 구분선/빈 줄 정리
    text = re.sub(r"^\s*(?:---+\s*)+", "", text)
    return text.strip()


EMERGENCY_HTML = """
<div style="background:#c62828;color:#fff;padding:16px 20px;border-radius:10px;font-size:16px">
  🚨 <b>응급 상황이 의심되는 증상입니다</b><br>
  지금 즉시 <b>119</b> 에 신고하거나 가까운 응급실을 방문하세요.
  이 시스템은 응급 처치를 대신할 수 없습니다.
</div>"""


def _section(title: str, body: str) -> str:
    """제목은 내용이 있을 때만 붙인다. 첫 화면에 빈 제목이 남지 않게."""
    if not body:
        return ""
    return (f'<div style="font-size:17px;font-weight:700;color:#1e3a8a;'
            f'margin:4px 0 10px">{title}</div>{body}')


def _esc(t: str) -> str:
    return html.escape(str(t))


def progress_html(done: list[str], current: str | None = None) -> str:
    """파이프라인 진행 표시. 완료 단계는 ✓, 진행 중 단계는 회전 아이콘.

    체크가 하나씩 늘어나는 것만으로 진행감이 생기고, 동시에 파이프라인
    구조를 말로 설명하지 않아도 화면이 대신 보여준다.
    단일 질의 탭과 다중턴 문진 탭이 이 함수를 공유한다.
    """
    if not done and not current:
        return ""
    rows = []
    for d in done:
        rows.append(
            f'<div style="display:flex;align-items:center;gap:8px;'
            f'padding:3px 0;font-size:13px;color:#166534">'
            f'<span style="font-weight:700">&#10003;</span>'
            f'<span>{_esc(d)}</span></div>')
    if current:
        # gg-elapsed span 은 _TIMER_JS 가 경과 시간을 채워 넣는 자리다.
        rows.append(
            '<style>@keyframes gg-spin{to{transform:rotate(360deg)}}'
            '.gg-s{display:inline-block;animation:gg-spin 1s linear infinite}'
            '</style>'
            f'<div style="display:flex;align-items:center;gap:8px;'
            f'padding:3px 0;font-size:13px;color:#1e3a8a;font-weight:600">'
            f'<span class="gg-s">&#10227;</span>'
            f'<span>{_esc(current)}...</span>'
            f'<span id="gg-elapsed" style="color:#9e9e9e;font-weight:400"></span>'
            f'</div>')
    return (f'<div style="background:#f8fafc;border:1px solid #e2e8f0;'
            f'border-radius:8px;padding:10px 14px;margin:8px 0">'
            f'{"".join(rows)}</div>')


# ---------------------------------------------------------------------------
def build_context(hits, max_chars: int = 8000) -> str:
    parts, total = [], 0
    for i, (r, s) in enumerate(hits, 1):
        block = (f"[참고자료 {i}] (유사도 {s:.2f}, {r['domain_name']})\n"
                 f"Q: {r['question']}\nA: {r['answer']}")
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n\n".join(parts)


def evidence_html(hits) -> str:
    """검색된 참고자료를 유사도 배지와 함께 카드로."""
    cards = []
    for i, (r, s) in enumerate(hits, 1):
        pct = int(s * 100)
        color = "#2e7d32" if s >= 0.8 else ("#f9a825" if s >= 0.7 else "#9e9e9e")
        cards.append(f"""
        <div style="border:1px solid #e0e0e0;border-radius:8px;padding:10px 12px;margin-bottom:8px">
          <div style="display:flex;justify-content:space-between;align-items:center">
            <b>참고자료 {i}</b>
            <span style="background:{color};color:#fff;padding:2px 8px;border-radius:10px;font-size:12px">
              유사도 {pct}% · {r['domain_name']}</span>
          </div>
          <div style="color:#555;font-size:13px;margin-top:6px">{r['question'][:120]}...</div>
        </div>""")
    return "".join(cards)


# ---------------------------------------------------------------------------
def make_handler(index, train, embed_model, k: int = 5, retriever=None):
    """
    retriever: 원천데이터 HybridRetriever 인스턴스.
        None이면 QA 인덱스만 사용(예선 동작). 넘기면 QA + 원천데이터를 RRF로 융합한다.
        ★ 인스턴스를 여기서 만들지 않고 밖에서 받는 이유: 청크 195,109개 + BM25 +
          FAISS + BGE-m3 + 리랭커가 올라가므로, 여러 번 생성하면 Colab RAM이 터진다.
    """
    from qa_index_split import retrieve
    import fuse

    def handle(question: str, mode_label: str):
        """제너레이터. 파이프라인 단계마다 화면을 갱신한다.
        yield: (배너, 근거, 답변, 진행표시)
        """
        if not question or len(question.strip()) < 5:
            yield "", "<i>질문을 입력하세요.</i>", "", ""
            return

        # 1) 응급 감지 — 검색·생성보다 먼저 판단한다.
        #    ★ 환자 모드: 즉시 응급 안내만 하고 중단. 검색·생성을 하면 환자가
        #      그 내용을 읽느라 대응이 늦어질 수 있다.
        #    ★ 의료진 모드: 배너는 띄우되 답변은 계속 생성한다. 의료진은 이미
        #      환자 앞에 있거나 학습 목적으로 묻는 경우가 많고, 실제로 국시형
        #      문항("의식 저하·마비 소견이 있는 환자의 진단은?")이 키워드만으로
        #      응급으로 분류되어 답변이 아예 나오지 않는 문제가 확인되었다.
        emergency = is_emergency(question)
        if emergency and "환자" in mode_label:
            yield (EMERGENCY_HTML, "", "",
                   progress_html(["응급 징후 감지 — 답변 중단"]))
            return
        banner_html = EMERGENCY_HTML if emergency else ""

        done = ["응급 징후 선별 완료"]
        yield banner_html, "", "", progress_html(done, "근거 검색 중")

        # 2) 검색 — QA 사례 + 원천데이터 문서를 RRF로 융합
        qa_hits = retrieve(question, embed_model, index, train, k=k)
        if retriever is not None:
            # ★ 최종 구성 (n=50 낯선구간 ablation 결과):
            #   - mode="hybrid" (3-way RRF). 리랭커는 개선이 확인되지 않았고
            #     (Hit@8 0.60→0.50, 개선 0건/악화 5건, p=0.062) 검색 2.6초와
            #     GPU 2.27GB를 추가로 쓰므로 제외했다.
            #   - QA 가중치 0.3 / 원천 0.7. 사람 2인 라벨의 관련성 평균
            #     (원천 0.950 : QA 0.412)에 비례해 정했다. 1:1 융합 대비
            #     MRR 0.285→0.386 으로 회복되어 원천 단독(0.394)과 동등하다.
            doc_hits = retriever.search(question, top_k=k, mode="hybrid")
            items = fuse.fuse_evidence(question, qa_hits, doc_hits, top_k=8,
                                       qa_weight=0.3, doc_weight=0.7)
            ev_html = fuse.evidence_html(items)
            context = fuse.build_context(items)
            n_ev = len(items)
        else:
            ev_html = evidence_html(qa_hits)
            context = build_context(qa_hits)
            n_ev = len(qa_hits)

        ev_sec = _section("검색된 근거", ev_html)
        done.append(f"근거 검색 완료 — {n_ev}건")
        yield banner_html, ev_sec, "", progress_html(done, "답변 생성 중")

        # 3) 생성 (모드에 따라 시스템 프롬프트 선택)
        is_patient = "환자" in mode_label
        system = _PATIENT_SYSTEM if is_patient else COMBINED_SYSTEM
        r = verify.answer_with_citations(question, context, system=system)

        # 3-1) 의료진 모드: 모델이 노출한 '질문 분석' 메타 섹션 제거
        #      판정 전에 잘라내야 근거 없는 메타 문장이 환각으로 집계되지 않는다.
        if not is_patient:
            r["answer"] = strip_meta_sections(r["answer"])

        done.append("답변 생성 완료")
        yield banner_html, ev_sec, "", progress_html(done, "근거 검증 중")

        # 4) 근거 판정
        j = verify.judge_grounding(r["answer"], context)
        done.append("근거 검증 완료")

        if is_patient:
            # 환자 모드: 검증된 문장만으로 재생성 -> 재판정(이중 안전장치) -> 렌더링
            yield (banner_html, ev_sec, "",
                   progress_html(done, "환자 안전 재검증 중"))
            kept = verify.build_verified_sentence_list(j)
            smoothed = verify.regenerate_patient_safe_guarded(kept)
            j2 = verify.judge_grounding(smoothed, context)
            answer_html = verify.render_html(smoothed, j2, patient_mode=True)
            done.append("환자 안전 재검증 완료")
        else:
            # 의료진 모드: 기존 그대로, 전부 노출
            answer_html = verify.render_html(r["answer"], j)

        yield (banner_html, ev_sec,
               _section("답변 (문장별 근거 검증)", answer_html),
               progress_html(done))

    return handle


# 환자 모드 프롬프트 (verify.SYSTEM_GEN 을 런타임에 교체하지 않고, answer_with_citations 에
# system 을 넘길 수 있으면 그걸 쓰는 게 낫다. 여기선 데모 단순화를 위해 모듈 상수를 사용)

COMBINED_SYSTEM = """당신은 근거 기반 임상 의사결정 지원 시스템입니다.

## 출력 형식 (최우선 규칙)
답변은 곧바로 본문 내용으로 시작합니다.
"## 질문 분석", "## 답변", "이 질문은 유형(B)입니다" 같은 머리말이나 분류 결과를
절대 출력하지 마세요. 아래의 유형 판단은 머릿속으로만 하고, 그 결과는
어떤 형태로도 답변에 쓰지 않습니다.

## 질문 유형 판단 (내부적으로만 판단, 답변에 절대 명시하지 마세요)
(A) 환자 사례 제시 후 진단/치료를 추론해야 하는 질문:
   - 가능성 높은 순으로 최대 2~3개 후보를 확신도(높음/중간/낮음)와 함께 제시
   - 각 후보를 왜 채택/배제하는지(소거법) 설명
   - 확진을 위해 추가로 필요한 검사·조치를 제안하세요
(B) 이미 알려진 개념/기전을 설명하는 질문:
   - 순위 없이 명확하게 구조화해서 설명
   - 질문이 요구하는 범위(증상만? 원인까지? 치료까지?)를 벗어나 불필요하게 확장하지 마세요
   - 참고자료들 사이에 서로 다르거나 상충되는 내용이 있다면, 감추지 말고 그 차이를 명시하세요

## 인용 형식 (엄격히 준수)
반드시 대괄호 안에 숫자만 쓰세요: [1] 또는 [2][4]
절대 "[참고자료 1]"처럼 쓰지 마세요. 숫자만: [1]

## 인용 규칙 (가장 중요, 두 유형 모두 적용)
답변의 모든 문장은 예외 없이 그 문장을 뒷받침하는 참고자료 번호로 끝나야 합니다.
형식: 문장 끝에 [1] 또는 [2][4].
인용을 붙일 수 없는 문장은 아예 쓰지 마세요.

## 소거법 설명 시 주의사항
각 후보를 채택/배제하는 이유를 설명할 때, 참고자료에 명시적으로 나오지 않은
세부 근거(예: 왜 부족한지, 왜 통합적 접근이 필요한지 등)를 임의로 덧붙이지 마세요.
참고자료가 짧으면, 그 문장 그대로만 인용하고 확장하지 않습니다.
근거를 확장하고 싶다면 인용 없이 "일반적으로"라고 명시하거나, 아예 생략하세요.

## 내용 규칙
1. [참고자료]에 있는 내용만 사용합니다.
2. 근거가 부족하면 "제공된 근거만으로는 판단하기 어렵습니다"라고 밝히세요. (인용 없이 허용)
3. 답변 마지막 줄에 "최종 판단은 담당 의료진의 몫입니다."를 넣습니다."""

_PATIENT_SYSTEM = verify.SYSTEM_GEN.replace(
    "당신은 근거 기반 의학 질의응답 시스템입니다.",
    "당신은 일반인에게 의학 정보를 쉽게 설명하는 시스템입니다. "
    "중학생도 이해할 수 있는 말로 쓰고, 전문 용어는 괄호 안에 뜻을 풀어 씁니다. "
    "진단하거나 특정 치료를 권하지 않고 정보만 제공합니다. "
    "참고자료에 명시되지 않은 일반 상식(예: 특정 약물이 '첫 번째 선택약'이라는 것, "
    "통상적인 용법·용량 등)을 인용번호와 함께 단정적으로 말하지 마세요. "
    "참고자료에 없는 내용은 아예 언급을 생략하거나, 인용번호 없이 "
    "'일반적으로 알려진 바로는'이라고만 표현하세요. 확신이 없으면 "
    "'제공된 근거만으로는 답하기 어렵습니다'라고 답하는 것이 틀린 정보를 "
    "주는 것보다 낫습니다.")


EXAMPLES = [
    ["45세 남성이 3개월간 어깨 통증과 야간통을 호소하고, 팔을 올릴 때 통증이 심해지며 운동범위가 제한된다. 가능한 진단과 감별점은?", "의료진 모드"],
    ["2형 당뇨병으로 진단받았는데 메트포르민을 왜 먼저 쓰나요?", "환자 모드"],
    ["갑자기 가슴이 조이듯 아프고 식은땀이 나면서 숨쉬기가 힘들어요", "환자 모드"],
]


# ---------------------------------------------------------------------------
def launch(index, train, embed_model, k: int = 5, share: bool = True, retriever=None):
    """retriever: 원천데이터 HybridRetriever. 넘기면 QA + 원천 융합 검색을 사용한다."""
    import gradio as gr

    # show_progress 인자는 Gradio 3 에서는 bool, 4 이상에서는
    # "full"/"minimal"/"hidden" 문자열이다. 3 에 문자열을 넘기면 truthy 로
    # 해석돼 오히려 진행 표시가 켜지므로 버전을 보고 값을 정한다.
    _v = str(getattr(gr, "__version__", "4")).split(".")[0]
    _NOPROG = "hidden" if (_v.isdigit() and int(_v) >= 4) else False

    handle = make_handler(index, train, embed_model, k=k, retriever=retriever)

    with gr.Blocks(title="근거있조 — 근거 기반 임상 질의응답 시스템", theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
        font=[gr.themes.GoogleFont("Noto Sans KR"), "sans-serif"]
    ),
    css="""
    h2 {color: #1e3a8a !important;}
    button.primary, button.primary:hover {
        background: #1e3a8a !important;
        border-color: #1e3a8a !important;
    }
    .selected {
        background: #1e3a8a !important;
        border-color: #1e3a8a !important;
        color: #ffffff !important;
    }
    /* 자체 로딩 표시용 스피너. Gradio 기본 진행 표시(show_progress)는 출력
       컴포넌트마다 하나씩 뜨고 '경과/예상' 시간을 함께 보여주므로 전부 끄고,
       여기서 만든 표시 하나만 쓴다. */
    @keyframes gg-spin { to { transform: rotate(360deg); } }
    .gg-spinner {
        display:inline-block; width:14px; height:14px;
        border:2px solid #c7d2fe; border-top-color:#1e3a8a;
        border-radius:50%; animation: gg-spin 0.7s linear infinite;
        vertical-align:middle; margin-right:8px;
    }
    """) as demo:
        gr.Markdown("## 🩺 근거있조 — 근거 기반 임상 질의응답 시스템\n"
                    "질문에 대해 관련 의학 사례를 검색하고, **문장마다 근거를 표시**합니다.")

        with gr.Tabs():
            with gr.Tab("단일 질의"):
                with gr.Row():
                    with gr.Column(scale=3):
                        q = gr.Textbox(label="질문", lines=3,
                                       placeholder="증상·병력·검사 소견을 입력하세요")
                    with gr.Column(scale=1):
                        mode = gr.Radio(["의료진 모드", "환자 모드"], value="의료진 모드",
                                        label="답변 대상")
                btn = gr.Button("질문하기", variant="primary")

                # 로딩 표시 전용 슬롯 (Gradio 기본 진행 표시 대신 사용)
                status = gr.HTML()

                banner = gr.HTML()
                with gr.Row():
                    with gr.Column(scale=2):
                        answer = gr.HTML()
                    with gr.Column(scale=1):
                        evidence = gr.HTML()

                # 진행 표시는 handle 제너레이터가 단계마다 직접 내보낸다.
                # 별도의 시작/해제 콜백이 필요 없다.
                # 경과 시간은 브라우저에서 세야 하므로 _TIMER_JS 가
                # progress_html 안의 #gg-elapsed span 을 채운다.
                def _bind(trigger):
                    trigger(handle, [q, mode],
                            [banner, evidence, answer, status],
                            show_progress=_NOPROG)

                _bind(btn.click)
                _bind(q.submit)
                gr.Examples(EXAMPLES, inputs=[q, mode])

            with gr.Tab("다중턴 문진"):
                # 되묻기 UI. Blocks 는 여기서 만들지 않고 이 탭 컨텍스트에
                # 그대로 그려진다. multiturn.py 가 깨져도 이 탭만 빠지도록
                # import 를 함수 안에서 하고 예외를 삼킨다.
                try:
                    import multiturn
                    multiturn.build_ui(index, train, embed_model,
                                       k=k, retriever=retriever)
                except Exception as _e:
                    gr.Markdown(f"다중턴 모듈을 불러오지 못했습니다: {_e}")

        gr.Markdown("---\n<small>본 시스템은 의료진의 판단을 보조하기 위한 것으로, "
                    "진단·치료의 최종 책임은 담당 의료진에게 있습니다.</small>")

        # 경과 시간 카운터. #gg-elapsed 가 화면에 나타난 순간을 시작점으로 잡고
        # 0.1초마다 갱신하다가, 사라지면 시작점을 초기화한다.
        # (Gradio 는 HTML 갱신을 innerHTML 로 하므로 HTML 안에 넣은 <script> 는
        #  실행되지 않는다. 그래서 페이지 로드 시 한 번 설치하는 방식을 쓴다.)
        _TIMER_JS = """
        () => {
          if (window.__ggTimer) return;
          window.__ggStart = null;
          window.__ggTimer = setInterval(() => {
            const el = document.getElementById('gg-elapsed');
            if (el) {
              if (window.__ggStart === null) window.__ggStart = Date.now();
              el.textContent = ((Date.now() - window.__ggStart) / 1000).toFixed(1) + 's';
            } else {
              window.__ggStart = null;
            }
          }, 100);
        }
        """
        try:
            demo.load(None, None, None, js=_TIMER_JS, show_progress=_NOPROG)
        except Exception:
            # js/show_progress 인자를 지원하지 않는 버전이면 경과 시간만 표시되지 않는다.
            try:
                demo.load(None, None, None, js=_TIMER_JS)
            except Exception:
                pass

    demo.launch(share=share, debug=False)
    return demo
