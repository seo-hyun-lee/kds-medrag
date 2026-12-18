"""
파이프라인 단계별 진행 상태 표시.

app.py 옆에 두고 `from progress import StepTracker, CLINICIAN_STEPS, PATIENT_STEPS`.
StepTracker.html()이 gr.HTML에 넣을 문자열을 돌려준다.
단계별 소요 시간도 같이 기록되므로 별도 계측 코드 없이 timings()로 꺼내 쓸 수 있다.
"""

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

PENDING = "pending"
RUNNING = "running"
DONE = "done"
SKIPPED = "skipped"

CLINICIAN_STEPS: List[Tuple[str, str]] = [
    ("emergency", "응급 징후 선별"),
    ("retrieve", "근거 검색"),
    ("generate", "답변 생성"),
    ("judge", "근거 검증"),
]

PATIENT_STEPS: List[Tuple[str, str]] = CLINICIAN_STEPS + [
    ("regenerate", "검증 통과 문장으로 재작성"),
    ("rejudge", "재검증"),
]

_INK = "#0f172a"
_MUTED = "#94a3b8"
_IDLE = "#cbd5e1"
_ACCENT = "#0f766e"

_KEYFRAMES = """
<style>
@keyframes gj-spin { to { transform: rotate(360deg); } }
.gj-spin { display:inline-block; animation: gj-spin 1.1s linear infinite; }
@media (prefers-reduced-motion: reduce) { .gj-spin { animation: none; } }
</style>
"""


@dataclass
class _Step:
    key: str
    label: str
    state: str = PENDING
    note: Optional[str] = None
    started: Optional[float] = None
    elapsed: Optional[float] = None


class StepTracker:
    """단계 상태를 들고 있다가 HTML 문자열로 렌더링한다.

    start/done/skip은 모두 갱신된 HTML을 돌려주므로 그대로 yield하면 된다.

        t = StepTracker(CLINICIAN_STEPS)
        yield t.html()
        yield t.start("retrieve")
        docs = retriever.search(q)
        yield t.done("retrieve", f"{len(docs)}건")
    """

    def __init__(self, steps: List[Tuple[str, str]], show_time: bool = True):
        self.steps = [_Step(k, l) for k, l in steps]
        self.show_time = show_time
        self._by_key = {s.key: s for s in self.steps}

    def start(self, key: str) -> str:
        s = self._by_key[key]
        s.state = RUNNING
        s.started = time.perf_counter()
        return self.html()

    def done(self, key: str, note: Optional[str] = None) -> str:
        s = self._by_key[key]
        s.state = DONE
        s.note = note
        if s.started is not None:
            s.elapsed = time.perf_counter() - s.started
        return self.html()

    def skip(self, key: str, note: Optional[str] = None) -> str:
        s = self._by_key[key]
        s.state = SKIPPED
        s.note = note
        return self.html()

    def timings(self) -> dict:
        """{'retrieve': 1.83, 'generate': 6.20, ...} — 어느 단계가 병목인지 확인용."""
        return {s.key: round(s.elapsed, 2) for s in self.steps if s.elapsed is not None}

    def total(self) -> float:
        return round(sum(s.elapsed for s in self.steps if s.elapsed is not None), 2)

    def html(self) -> str:
        rows = []
        for s in self.steps:
            if s.state == DONE:
                mark = f'<span style="color:{_ACCENT};">&#10003;</span>'
                color, weight = _INK, "500"
            elif s.state == RUNNING:
                mark = f'<span class="gj-spin" style="color:{_ACCENT};">&#8635;</span>'
                color, weight = _ACCENT, "600"
            elif s.state == SKIPPED:
                mark = f'<span style="color:{_MUTED};">&#8722;</span>'
                color, weight = _MUTED, "400"
            else:
                mark = f'<span style="color:{_IDLE};">&#9675;</span>'
                color, weight = _MUTED, "400"

            tail = ""
            if s.note:
                tail += f'<span style="color:{_MUTED};font-size:12px;"> &nbsp;{s.note}</span>'
            if self.show_time and s.elapsed is not None:
                tail += (
                    f'<span style="color:{_IDLE};font-size:12px;'
                    f'font-variant-numeric:tabular-nums;"> &nbsp;{s.elapsed:.1f}s</span>'
                )

            rows.append(
                '<div style="display:flex;align-items:baseline;gap:8px;'
                'padding:3px 0;line-height:1.5;">'
                f'<span style="width:14px;flex:none;text-align:center;">{mark}</span>'
                f'<span style="color:{color};font-weight:{weight};font-size:13px;">'
                f"{s.label}</span>{tail}</div>"
            )

        return (
            _KEYFRAMES
            + '<div style="border:1px solid #e2e8f0;border-radius:8px;'
            'padding:12px 14px;background:#f8fafc;">' + "".join(rows) + "</div>"
        )

    def clear(self) -> str:
        """모든 단계가 끝난 뒤 상태창을 비울 때."""
        return ""
