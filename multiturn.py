"""
STEP 9. 다중턴 되묻기 데모 (app.py 와 독립 실행).

설계 원칙 — app.py 는 한 글자도 고치지 않는다.
    기존 단일턴 데모(app.launch)와 완전히 분리된 Gradio 앱을 띄운다.
    이 파일이 깨져도 app.py 의 시연은 영향을 받지 않는다.

안전장치 4가지 (본선 설계 논의에서 확정)
    1) 응급 감지는 매 턴 최우선. 되묻기 루프 안에서도 절대 건너뛰지 않는다.
       "가슴이 아파요" -> "언제부터 그러셨나요?" 가 되면 안 된다.
    2) 되묻기 턴에는 judge_grounding() 을 돌리지 않는다.
       되묻는 질문 문장("팔을 들기 힘드신가요?")은 근거가 있을 수 없어
       전부 UNSUPPORTED 로 잡힌다. 검증은 최종 답변 턴에서만.
    3) 검색은 매 턴 하지 않는다. 정보 충분 판정이 난 뒤, 누적 정보를 합성한
       질의 하나로 한 번만 검색한다. (시간·근거 안정성 둘 다를 위해)
    4) 되묻기 상한 5턴 — 비상 브레이크. 정상 종료는 판정 모델의 '정보 충분'
       판단으로 이루어지고, 상한은 그 판단이 실패했을 때만 걸린다.
       상한을 없애면 사용자가 "네"/"모르겠어요"만 반복할 때 무한 루프에
       빠지며, 라이브 시연 중에는 복구할 방법이 없다.

화면 갱신 — 3단계 체인 (echo -> plan -> finalize)
    Gradio 는 콜백이 끝나야 화면을 갱신한다. 한 함수에서 판정과 답변 생성을
    모두 처리하면, 사용자가 입력한 말풍선이 15초 뒤 최종 답변과 동시에
    나타나 "전송이 안 됐다"고 느끼게 된다. 그래서 셋으로 쪼갠다.
      echo     : 입력 즉시 말풍선 표시 (LLM 호출 없음, 체감 0초)
      plan     : 정보 충분 판정 + 되묻기 질문 생성 (Haiku 1회, 1~2초)
      finalize : 검색 -> 생성 -> 근거 판정 (최종 턴에만, 10~20초)

Colab 사용:
    import multiturn, importlib; importlib.reload(multiturn)
    multiturn.launch(index, train, embed_model, retriever=r)
"""
from __future__ import annotations

import html
import json
import re

import verify
from app import (
    EMERGENCY_HTML,
    COMBINED_SYSTEM,
    _PATIENT_SYSTEM,
    is_emergency,
    strip_meta_sections,
    progress_html,
    build_context as qa_build_context,
    evidence_html as qa_evidence_html,
)

MAX_CLARIFY = 5          # 되묻기 강제 상한 (안전장치 4) — 비상 브레이크용

# 문진 종료 안내. '충분/부족'이라는 표현을 쓰지 않는다.
# 이 판정은 '문진 정보가 모였는가'이고, 생성 단계의 '제공된 근거만으로는
# 판단하기 어렵습니다'는 '검색된 참고자료가 뒷받침하는가'이다. 서로 다른
# 대상에 대한 판정인데 같은 어휘를 쓰면 모순으로 읽힌다.
READY_MSG = "문진을 마쳤습니다. 말씀해주신 내용을 기반으로 근거를 검색합니다."


def _new_state() -> dict:
    return {"turns": [], "n_clarify": 0, "pending": False,
            "final": False, "query": "", "done": False}


# ---------------------------------------------------------------------------
# 1) 정보 충분 판정 + 되묻기 질문 생성 — Haiku 1회 호출
# ---------------------------------------------------------------------------
_DECIDE_SYSTEM = """당신은 임상 문진을 보조하는 시스템입니다.
지금까지의 대화를 보고, 근거 기반 답변을 생성하기에 정보가 충분한지 판단합니다.

반드시 아래 형식의 JSON 객체 하나만 출력하세요. 설명·머리말·코드펜스 금지.

정보가 부족하면:
{"status": "ASK", "question": "되물을 질문 한 문장", "merged_query": ""}

정보가 충분하면:
{"status": "ENOUGH", "question": "", "merged_query": "검색에 쓸 통합 질의문"}

## 판단 기준
- ASK: 진단·치료 판단에 결정적인 정보가 빠져 있을 때.
  (발병 시점과 경과 / 동반 증상 / 기저질환·복용약 / 악화·완화 인자 / 연령·성별)
  질문은 한 번에 하나만, 한 문장으로, 상대가 바로 답할 수 있게 씁니다.
  이미 나온 정보를 다시 묻지 말고, 가장 결정적인 것부터 묻습니다.
  이름·연락처 등 신원 정보는 절대 묻지 마세요.
- ENOUGH: 이미 충분히 구체적이거나, 개념·기전을 묻는 설명형 질문이라
  추가 정보가 필요 없을 때.
  merged_query 는 검색에 그대로 넣을 문장입니다. 대화를 나열하지 말고,
  임상 문헌에 실릴 법한 **하나의 질문문**으로 다시 쓰세요.
  형식: "(연령·성별) (핵심 증상과 경과, 악화 요인, 동반 증상)일 때
  가능한 원인과 감별점은?"
  예: "42세 여성이 3개월간 야간에 악화되는 어깨 통증과 팔 거상 제한,
  손저림을 호소할 때 가능한 원인과 감별점은?"
  나이·성별을 모르면 생략하고, 대화에서 나온 증상 정보는 빠뜨리지 마세요.

## 되묻기를 중단해야 하는 경우 (반드시 ENOUGH)
- 사용자가 "모르겠어요", "없어요", "네" 처럼 답해 최근 답변에서 새로운
  정보가 나오지 않았을 때. 더 물어도 정보가 늘지 않으므로 답변으로 넘어갑니다.
- 남은 정보가 있으면 좋지만 없어도 답변이 가능한 수준일 때.
  완벽한 문진보다, 지금 가진 정보로 근거 있는 답을 주는 쪽이 낫습니다.

## 상한
되묻기는 최대 5회입니다. 이미 5회 되물었다면 무조건 ENOUGH 로 판단하세요."""


def _extract_json(text: str) -> dict | None:
    """모델이 코드펜스나 군더더기를 붙여도 첫 JSON 객체를 건져낸다."""
    if not text:
        return None
    t = re.sub(r"```(?:json)?", "", text).strip()
    m = re.search(r"\{.*\}", t, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _merged_fallback(turns: list[dict]) -> str:
    return " ".join(t["content"] for t in turns if t["role"] == "user")


def decide(turns: list[dict], n_clarify: int, client=None) -> dict:
    """
    turns: [{"role": "user"|"assistant", "content": str}, ...]
    반환: {"status": "ASK"|"ENOUGH", "question": str, "merged_query": str}

    ★ 실패 시 항상 ENOUGH 로 폴백한다. ASK 로 폴백하면 루프 위험이 있고,
      ENOUGH 로 폴백하면 최악의 경우에도 '되묻지 않는 단일턴'으로 동작한다.
    """
    joined = "\n".join(
        f"{'환자/사용자' if t['role'] == 'user' else '시스템'}: {t['content']}"
        for t in turns
    )
    user = (f"[지금까지의 대화]\n{joined}\n\n"
            f"[되묻기 횟수] 이미 {n_clarify}회 되물었습니다 (상한 {MAX_CLARIFY}회).\n\n"
            f"위 규칙에 따라 JSON 하나만 출력하세요.")
    fallback = _merged_fallback(turns)

    try:
        raw = verify._call(_DECIDE_SYSTEM, user, verify.GEN_MODEL,
                           max_tokens=400, client=client)
    except Exception:
        return {"status": "ENOUGH", "question": "", "merged_query": fallback}

    d = _extract_json(raw)
    if not d or d.get("status") not in ("ASK", "ENOUGH"):
        return {"status": "ENOUGH", "question": "", "merged_query": fallback}

    if d["status"] == "ASK":
        q = (d.get("question") or "").strip()
        if not q:                       # 질문이 비면 되물을 수 없다 -> 답변으로
            return {"status": "ENOUGH", "question": "", "merged_query": fallback}
        return {"status": "ASK", "question": q, "merged_query": ""}

    return {"status": "ENOUGH", "question": "",
            "merged_query": (d.get("merged_query") or "").strip() or fallback}


# ---------------------------------------------------------------------------
# 2) 렌더링
# ---------------------------------------------------------------------------
def chat_html(turns: list[dict], thinking: bool = False) -> str:
    """대화 로그. 첫 화면(대화 없음)에서는 아무것도 그리지 않는다."""
    if not turns and not thinking:
        return ""
    rows = []
    for t in turns:
        me = t["role"] == "user"
        align = "flex-end" if me else "flex-start"
        bg = "#1e3a8a" if me else "#f1f5f9"
        fg = "#ffffff" if me else "#1f2937"
        who = "사용자" if me else "시스템"
        rows.append(
            f'<div style="display:flex;justify-content:{align};margin-bottom:8px">'
            f'<div style="max-width:78%">'
            f'<div style="font-size:11px;color:#9e9e9e;margin-bottom:2px;'
            f'text-align:{"right" if me else "left"}">{who}</div>'
            f'<div style="background:{bg};color:{fg};padding:9px 13px;'
            f'border-radius:12px;font-size:14px;line-height:1.55;'
            f'white-space:pre-wrap">{html.escape(t["content"])}</div>'
            f'</div></div>')
    if thinking:
        rows.append(
            '<style>@keyframes gg-blink{0%,80%,100%{opacity:.25}40%{opacity:1}}'
            '.gg-d{display:inline-block;width:6px;height:6px;border-radius:50%;'
            'background:#64748b;margin:0 2px;animation:gg-blink 1.2s infinite}'
            '</style>'
            '<div style="display:flex;justify-content:flex-start;margin-bottom:8px">'
            '<div><div style="font-size:11px;color:#9e9e9e;margin-bottom:2px">'
            '시스템</div>'
            '<div style="background:#f1f5f9;padding:11px 15px;border-radius:12px">'
            '<span class="gg-d"></span>'
            '<span class="gg-d" style="animation-delay:.2s"></span>'
            '<span class="gg-d" style="animation-delay:.4s"></span>'
            '</div></div></div>')
    return f'<div style="padding:4px 2px">{"".join(rows)}</div>'


def _section(title: str, body: str) -> str:
    """제목은 내용이 있을 때만 붙인다. 첫 화면에 빈 제목이 남지 않게."""
    if not body:
        return ""
    return (f'<div style="font-size:17px;font-weight:700;color:#1e3a8a;'
            f'margin:4px 0 10px">{title}</div>{body}')


# progress_html 은 app.py 에서 가져다 쓴다 (단일 질의 탭과 동일한 표시).


# ---------------------------------------------------------------------------
# 3) 핸들러 — 3단계 체인
# ---------------------------------------------------------------------------
def make_handlers(index, train, embed_model, k: int = 5, retriever=None):
    from qa_index_split import retrieve
    import fuse

    # 파이프라인 단계 이름. 슬라이드의 5단계와 같은 순서로 적는다.
    STEP_TRIAGE = "응급 징후 선별 완료"
    STEP_MERGE = "문진 정보 통합 완료"

    def _retrieve_evidence(query: str):
        """검색만 수행. 생성·판정과 분리해야 단계별로 진행 표시를 낼 수 있다."""
        qa_hits = retrieve(query, embed_model, index, train, k=k)
        if retriever is not None:
            doc_hits = retriever.search(query, top_k=k, mode="hybrid")
            items = fuse.fuse_evidence(query, qa_hits, doc_hits, top_k=8,
                                       qa_weight=0.3, doc_weight=0.7)
            ev_raw = fuse.evidence_html(items)
            context = fuse.build_context(items)
            n_ev = len(items)
        else:
            ev_raw = qa_evidence_html(qa_hits)
            context = qa_build_context(qa_hits)
            n_ev = len(qa_hits)

        # 통합 질의를 근거 패널 위에 작게 표시. 근거 목록은 자체 스크롤.
        ev_html = (
            f'<div style="font-size:12px;color:#64748b;background:#f8fafc;'
            f'border-left:3px solid #1e3a8a;padding:7px 10px;margin-bottom:10px;'
            f'border-radius:4px"><b>통합 질의</b><br>{html.escape(query)}</div>'
            f'<div style="max-height:560px;overflow-y:auto;padding-right:4px">'
            f'{ev_raw}</div>')
        return ev_html, context, n_ev

    # -- 1단계: 입력 즉시 말풍선만 그린다 (LLM 호출 없음) -------------------
    def echo(msg: str, st: dict):
        """반환: (대화, state, 입력창, 근거, 답변, 진행)"""
        st = dict(st or _new_state())
        # 상담이 끝났으면 입력을 받지 않는다. ('새 상담'으로만 재개)
        if st.get("done") or not msg or not msg.strip():
            st["pending"] = False
            return chat_html(st["turns"]), st, "", gr_skip(), gr_skip(), ""

        st["turns"] = st["turns"] + [{"role": "user", "content": msg.strip()}]
        st["pending"] = True
        st["final"] = False
        return (chat_html(st["turns"], thinking=True), st, "", "", "",
                progress_html([], "응급 징후 선별 중"))

    # -- 2단계: 응급 판정 + 정보 충분 판정 (Haiku 1회) ----------------------
    def plan(mode_label: str, st: dict):
        """반환: (대화, 배너, state, 입력창, 전송버튼, 진행)"""
        st = dict(st or _new_state())
        if not st.get("pending"):
            return chat_html(st["turns"]), "", st, *_keep_input(), ""

        turns = list(st["turns"])
        msg = turns[-1]["content"]
        is_patient = "환자" in mode_label

        # ── 안전장치 1: 응급 감지는 매 턴 최우선 ─────────────────────────
        emergency = is_emergency(msg)
        if emergency and is_patient:
            turns.append({"role": "assistant",
                          "content": "응급 상황이 의심됩니다. 상담을 중단합니다."})
            st.update(turns=turns, pending=False, final=False, done=True)
            return (chat_html(turns), EMERGENCY_HTML, st, *_lock_input(),
                    progress_html(["응급 징후 감지 — 상담 중단"]))
        banner = EMERGENCY_HTML if emergency else ""

        # ── 상한 도달 시 판정 호출 없이 곧바로 종료 (안전장치 4) ─────────
        if st["n_clarify"] >= MAX_CLARIFY:
            d = {"status": "ENOUGH", "merged_query": _merged_fallback(turns)}
        else:
            d = decide(turns, st["n_clarify"])

        # ── 되묻기 턴: 검색·생성·판정 전부 하지 않는다 (안전장치 2·3) ────
        if d["status"] == "ASK":
            turns.append({"role": "assistant", "content": d["question"]})
            st.update(turns=turns, n_clarify=st["n_clarify"] + 1,
                      pending=False, final=False, done=False)
            return (chat_html(turns), banner, st, *_keep_input(),
                    progress_html([STEP_TRIAGE, "추가 정보 요청"]))

        # ── 최종 답변 예고. 실제 생성은 3단계에서 ────────────────────────
        # 이 시점에 입력을 잠근다. 답변 생성 동안 추가 입력이 들어오면
        # 대화 순서가 꼬이므로, 예고와 동시에 막는 편이 안전하다.
        turns.append({"role": "assistant", "content": READY_MSG})
        st.update(turns=turns, pending=False, final=True,
                  query=d["merged_query"], done=False)
        return (chat_html(turns), banner, st, *_lock_input(),
                progress_html([STEP_TRIAGE, STEP_MERGE], "근거 검색 중"))

    # -- 3단계: 검색 + 생성 + 근거 판정 -----------------------------------
    #    제너레이터로 만들어 단계마다 화면을 갱신한다. 체크 표시가 하나씩
    #    늘어나면서 파이프라인 구조가 그대로 드러난다.
    def finalize(mode_label: str, st: dict):
        """yield: (근거, 답변, state, 대화, 진행)"""
        st = dict(st or _new_state())
        if not st.get("final"):
            yield gr_skip(), gr_skip(), st, gr_skip(), gr_skip()
            return

        turns = list(st["turns"])
        chat_now = chat_html(turns)
        is_patient = "환자" in mode_label
        done = [STEP_TRIAGE, STEP_MERGE]
        ev_sec, ans_sec = "", ""

        try:
            # (3) 근거 검색
            ev_html, context, n_ev = _retrieve_evidence(st["query"])
            ev_sec = _section("검색된 근거", ev_html)
            done.append(f"근거 검색 완료 — {n_ev}건")
            yield ev_sec, "", st, chat_now, progress_html(done, "답변 생성 중")

            # (4) 답변 생성
            system = _PATIENT_SYSTEM if is_patient else COMBINED_SYSTEM
            r = verify.answer_with_citations(st["query"], context, system=system)
            ans = r["answer"] if is_patient else strip_meta_sections(r["answer"])
            done.append("답변 생성 완료")
            yield ev_sec, "", st, chat_now, progress_html(done, "근거 검증 중")

            # (5) 문장별 근거 판정 — 안전장치 2: 최종 턴에서만
            j = verify.judge_grounding(ans, context)
            done.append("근거 검증 완료")

            if is_patient:
                yield (ev_sec, "", st, chat_now,
                       progress_html(done, "환자 안전 재검증 중"))
                kept = verify.build_verified_sentence_list(j)
                smoothed = verify.regenerate_patient_safe_guarded(kept)
                j2 = verify.judge_grounding(smoothed, context)
                answer_html = verify.render_html(smoothed, j2, patient_mode=True)
                used = j2
                done.append("환자 안전 재검증 완료")
            else:
                answer_html = verify.render_html(ans, j)
                used = j

            ans_sec = _section("답변 (문장별 근거 검증)", answer_html)

            # 문진 판정과 근거 판정은 대상이 다르다. 문진이 끝났다고 해서
            # 코퍼스에 근거가 있다는 뜻은 아니므로, 실제 결과를 그대로 말한다.
            n_used = len(used.get("structure", {}).get("used_evidence", []))
            if n_used == 0:
                closing = ("검색된 자료 중 이 사례를 직접 뒷받침하는 근거를 "
                           "찾지 못했습니다. 단정하지 않고, 확인이 필요한 "
                           "항목만 안내했습니다.")
            else:
                closing = "참고자료에 근거해 답변드리겠습니다."
        except Exception as e:
            ans_sec = (f"<div style='color:#c62828'>생성 실패: "
                       f"{html.escape(str(e))}</div>")
            closing = "답변 생성 중 오류가 발생했습니다."
            done.append("오류로 중단됨")

        turns.append({"role": "assistant", "content": closing})
        st.update(turns=turns, final=False, done=True)
        yield ev_sec, ans_sec, st, chat_html(turns), progress_html(done)

    return echo, plan, finalize


def gr_skip():
    """Gradio 버전에 따라 '이 출력은 갱신하지 않음' 표현이 다르다."""
    import gradio as gr
    try:
        return gr.skip()          # Gradio 4.28+
    except Exception:
        return gr.update()        # 구버전 폴백


def _lock_input():
    """상담 종료 시 입력창·전송 버튼을 잠근다. '새 상담'으로만 풀린다."""
    import gradio as gr
    return (gr.update(value="", interactive=False,
                      placeholder="상담이 종료되었습니다. '새 상담'을 눌러 "
                                  "다시 시작하세요."),
            gr.update(interactive=False))


def _unlock_input():
    import gradio as gr
    return (gr.update(value="", interactive=True,
                      placeholder="증상을 입력하세요"),
            gr.update(interactive=True))


def _keep_input():
    import gradio as gr
    return gr.update(), gr.update()


# ---------------------------------------------------------------------------
# 4) UI 구성 — Blocks 를 만들지 않는다. 호출한 쪽의 컨텍스트에 그려진다.
#    app.py 의 탭 안에서도, 아래 launch() 의 독립 앱에서도 그대로 쓰인다.
# ---------------------------------------------------------------------------
def build_ui(index, train, embed_model, k: int = 5, retriever=None,
             show_header: bool = True):
    """반드시 gr.Blocks() 또는 gr.Tab() 컨텍스트 안에서 호출할 것."""
    import gradio as gr

    _v = str(getattr(gr, "__version__", "4")).split(".")[0]
    _NOPROG = "hidden" if (_v.isdigit() and int(_v) >= 4) else False

    echo, plan, finalize = make_handlers(index, train, embed_model,
                                         k=k, retriever=retriever)

    if show_header:
        gr.Markdown("판단에 필요한 정보가 모일 때까지 **한 번에 하나씩 되묻고**, "
                    "충분해지면 누적된 정보를 합쳐 한 번 검색해 근거와 함께 "
                    "답변합니다.")

    state = gr.State(_new_state())

    # 단일 질의 탭과 같은 배치: 입력이 왼쪽(3), 답변 대상이 오른쪽(1).
    # ★ 컴포넌트에 직접 scale= 을 주면 일부 Gradio 버전에서 Textbox 가
    #   렌더링되지 않는다. Column 으로 감싸고 Column 에 scale 을 줄 것.
    with gr.Row():
        with gr.Column(scale=3):
            msg = gr.Textbox(label="증상 입력", lines=3,
                             placeholder="증상을 입력하세요")
        with gr.Column(scale=1):
            mode = gr.Radio(["의료진 모드", "환자 모드"], value="환자 모드",
                            label="답변 대상")

    with gr.Row():
        with gr.Column(scale=3):
            send = gr.Button("전송", variant="primary")
        with gr.Column(scale=1):
            reset = gr.Button("새 상담")

    chat = gr.HTML()
    progress = gr.HTML()      # 파이프라인 단계 진행 표시
    banner = gr.HTML()

    with gr.Row():
        with gr.Column(scale=2):
            answer = gr.HTML()
        with gr.Column(scale=1):
            evidence = gr.HTML()

    # 3단계 체인. 각 단계가 끝날 때마다 화면이 갱신되므로,
    # 입력 -> 말풍선(즉시) -> 되묻기 또는 예고(1~2초) -> 답변(10~20초).
    # 최종 답변 단계에 들어가면 입력창·전송이 잠기고, '새 상담'으로만 풀린다.
    def _bind(trigger):
        (trigger(echo, [msg, state],
                 [chat, state, msg, evidence, answer, progress],
                 show_progress=_NOPROG)
         .then(plan, [mode, state],
               [chat, banner, state, msg, send, progress],
               show_progress=_NOPROG)
         .then(finalize, [mode, state],
               [evidence, answer, state, chat, progress],
               show_progress=_NOPROG))

    _bind(send.click)
    _bind(msg.submit)

    def _reset():
        return ("", "", "", "", "", _new_state(), *_unlock_input())
    reset.click(_reset, None,
                [chat, banner, evidence, answer, progress, state, msg, send],
                show_progress=_NOPROG)


# ---------------------------------------------------------------------------
# 5) 독립 실행 (app.py 와 합치기 전 단독 테스트용)
# ---------------------------------------------------------------------------
def launch(index, train, embed_model, k: int = 5, share: bool = True,
           retriever=None):
    import gradio as gr

    with gr.Blocks(title="근거있조 — 다중턴 문진", theme=gr.themes.Soft(
        primary_hue="blue", secondary_hue="slate",
        font=[gr.themes.GoogleFont("Noto Sans KR"), "sans-serif"]
    ), css="""
    h2 {color:#1e3a8a !important;}
    button.primary, button.primary:hover {
        background:#1e3a8a !important; border-color:#1e3a8a !important;}
    """) as demo:
        gr.Markdown("## 🩺 근거있조 — 다중턴 문진 모드")
        build_ui(index, train, embed_model, k=k, retriever=retriever)

    demo.launch(share=share, debug=False)
    return demo
