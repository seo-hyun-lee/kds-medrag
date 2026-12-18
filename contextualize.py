"""
STEP 2.5 (본선 전용, 선택). 청크에 문서 맥락을 부착 — Contextual Retrieval (Batch API 버전).

    python contextualize.py submit --chunks .../chunks_ab.jsonl --limit 200   # 스모크 테스트
    python contextualize.py status --chunks .../chunks_ab.jsonl               # 진행 확인 (몇 분~1시간 간격으로)
    python contextualize.py collect --chunks .../chunks_ab.jsonl              # 끝난 배치 결과 회수

    # 스모크 테스트 결과 확인했으면 전체 제출 (195,109건 예시 — 실제 개수는 스크립트가 출력)
    python contextualize.py submit --chunks .../chunks_ab.jsonl --yes

    # 완료 후 인덱스 재구축 (embed_text가 있으면 build_index.py가 자동으로 그걸 씀):
    python build_index.py --chunks .../chunks_ab_ctx.jsonl --bm25 --dense

왜 Batch API로 바꿨는가:
    A티어만 있을 땐 청크 7,658개라 지난 버전(스레드풀 실시간 호출)으로도 충분했다.
    A+B를 합치니 195,109개로 25배가 됐다. 실시간 방식은 시간이 몇 시간 단위로 걸리고
    요금도 정가다. Message Batches API는:
      - 요금 50% 할인 (Haiku 4.5 기준 대략 input $0.50/M, output $2.50/M — 검색 시점 기준
        추정치이며, 실제 청구 전 https://docs.claude.com/en/docs/about-claude/pricing 로
        한 번 더 확인할 것)
      - 배치 1건 최대 100,000 요청 / 256MB → 이 규모는 최소 2개 배치로 자동 분할됨
      - 대부분 1시간 내 완료, 최대 24시간, 결과는 29일간 보관
      - 실시간 동시성·레이트리밋 관리를 아예 안 해도 됨
    본선(9/9~11)까지 며칠 남았으니, 지금 제출해 두고 기다리는 쪽이 맞다. 급하게 실시간으로
    돌릴 이유가 없다.

무엇을 저장하는가 (지난 버전과 동일):
    각 청크에 두 필드를 추가한다.
      context     : Haiku가 생성한 1~2문장 위치 설명
      embed_text  : context + "\n\n" + 원문(text). build_index.py가 BM25/Dense 인덱싱에
                    이 필드를 우선 사용한다.
    citation에 쓰는 "text" 필드는 절대 건드리지 않는다.

상태 파일 (재시작 안전):
    <chunks 폴더>/contextualize_state.json 에 제출한 배치들의 id와 (청크 순번 -> chunk_id)
    매핑을 기록한다. Colab 세션이 끊겨도 상태 파일만 Drive에 남아 있으면 status/collect로
    이어서 진행할 수 있다. submit을 다시 돌려도 이미 완료됐거나(out 파일에 있음) 아직
    처리 중인(state의 미수거 배치에 있음) 청크는 자동으로 제외되어 중복 제출되지 않는다.

필요 패키지 및 환경변수:
    pip install anthropic --break-system-packages
    ANTHROPIC_API_KEY 환경변수 필요.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from config import CFG

MODEL = "claude-haiku-4-5-20251001"
MAX_REQUESTS_PER_BATCH = 20_000  # 공식 한도는 100,000이지만, 문서 원문까지 실리는 요청이라
                                  # 크기(256MB) 여유를 두려고 보수적으로 잡음.

# 검색 시점(2026-09) 추정 요금. 실제 청구 전 공식 가격표로 확인할 것.
BATCH_PRICE_PER_M = {"input": 0.50, "output": 2.50}

CONTEXT_PROMPT = (
    "다음은 하나의 문서와, 그 문서에서 잘라낸 청크(chunk) 하나입니다.\n"
    "이 청크가 검색에 잘 걸리도록, 문서 전체 맥락에서 이 청크가 무엇에 관한 것인지 "
    "1~2문장으로 간결하게 설명하세요. 문서의 주제/제목, 다루는 질환이나 진료과, "
    "이 청크가 문서의 어느 부분(정의·역학·진단·치료·부작용·예후 등)에 해당하는지를 "
    "포함하세요. 청크 본문을 그대로 반복하지 말고, 검색 시 이 청크를 찾는 데 도움이 "
    "될 맥락 정보만 답하세요. 원문이 영문이더라도 이 설명은 항상 한국어로, 다른 "
    "설명 없이 문장만 출력하세요."
    # ★ 의도적으로 '항상 한국어'를 못박았다. 200건 스모크 테스트에서 영문 소스에도
    #   Haiku가 자연히 한국어로 답한 걸 확인했는데, 이게 B티어(영문 위주) 청크와
    #   한국어 질의 사이의 어휘 불일치(동료가 짚었던 Recall proxy 저평가 원인)를
    #   완화하는 방향과 일치한다. 지시를 명시적으로 고정해 195,109건 전체에서
    #   언어가 들쭉날쭉해지는 걸 막는다.
)

_HANGUL_RE = re.compile(r"[가-힣]")


def _approx_tokens(text: str) -> int:
    """대략치 산정용. 정확한 토큰 수는 build_index.py의 TokenCounter를 쓰지만,
    여기선 배치 제출 전 비용 감을 잡는 용도라 근사로 충분하다."""
    ko = len(_HANGUL_RE.findall(text))
    return int(ko / 1.6 + (len(text) - ko) / 4) + 1


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"batches": []}


def save_state(path: Path, state: dict) -> None:
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _paths(args):
    chunks_path: Path = args.chunks
    docs_path = args.docs or (chunks_path.parent / "docs.jsonl")
    out_path = args.out or chunks_path.with_name(chunks_path.stem + "_ctx.jsonl")
    state_path = chunks_path.with_name(chunks_path.stem + "_ctx_state.json")
    return chunks_path, docs_path, out_path, state_path


def build_request(custom_id: str, doc_text: str, chunk_text: str, max_doc_chars: int) -> dict:
    if len(doc_text) > max_doc_chars:
        doc_text = doc_text[:max_doc_chars]
    return {
        "custom_id": custom_id,
        "params": {
            "model": MODEL,
            "max_tokens": 120,
            "messages": [{
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"<document>\n{doc_text}\n</document>",
                        "cache_control": {"type": "ephemeral"},
                    },
                    {
                        "type": "text",
                        "text": f"<chunk>\n{chunk_text}\n</chunk>\n\n{CONTEXT_PROMPT}",
                    },
                ],
            }],
        },
    }


# ---------------------------------------------------------------------------
def cmd_submit(args):
    chunks_path, docs_path, out_path, state_path = _paths(args)

    if not docs_path.exists():
        raise SystemExit(
            f"[오류] {docs_path} 가 없습니다. chunk.py를 (docs.jsonl 저장하는 버전으로) "
            f"다시 돌리세요."
        )

    chunks = load_jsonl(chunks_path)
    docs = {d["doc_id"]: d for d in load_jsonl(docs_path)}
    state = load_state(state_path)

    done_ids = {r["chunk_id"] for r in load_jsonl(out_path)}
    pending_ids: set[str] = set()
    for b in state["batches"]:
        if not b.get("collected"):
            pending_ids.update(b["chunk_ids"])

    with_doc = [c for c in chunks if c["chunk_id"] not in done_ids
                and c["chunk_id"] not in pending_ids and c["doc_id"] in docs]
    no_doc = [c for c in chunks if c["chunk_id"] not in done_ids
              and c["chunk_id"] not in pending_ids and c["doc_id"] not in docs]

    # 문서 매칭 안 되는 청크는 API 호출 없이 원문 그대로 즉시 통과시킨다.
    append_jsonl(out_path, [{**c, "embed_text": c["text"]} for c in no_doc])
    if no_doc:
        print(f"문서매칭 없어 원문 그대로 통과: {len(no_doc):,}건")

    todo = with_doc[: args.limit] if args.limit else with_doc
    if not todo:
        print("제출할 청크가 없습니다 (이미 전부 완료됐거나 처리 중).")
        return

    # ---- 비용 추정 ----
    est_in = est_out = 0
    for c in todo:
        doc_text = docs[c["doc_id"]]["text"][: args.max_doc_chars]
        est_in += _approx_tokens(doc_text) + _approx_tokens(c["text"]) + 80  # +프롬프트 오버헤드
        est_out += 60  # max_tokens=120이지만 실제 1~2문장은 보통 이 정도
    cost = est_in / 1e6 * BATCH_PRICE_PER_M["input"] + est_out / 1e6 * BATCH_PRICE_PER_M["output"]
    n_batches = (len(todo) + MAX_REQUESTS_PER_BATCH - 1) // MAX_REQUESTS_PER_BATCH
    print(f"제출 대상: {len(todo):,}건 -> 배치 {n_batches}개로 분할")
    print(f"예상 입력 토큰 ~{est_in/1e6:.1f}M / 출력 토큰 ~{est_out/1e6:.1f}M")
    print(f"예상 비용 ~${cost:.2f} (검색 시점 추정 단가 기준, 실제와 다를 수 있음)")

    if not args.yes:
        ans = input("이대로 제출할까요? (y/N): ").strip().lower()
        if ans != "y":
            print("취소했습니다.")
            return

    import anthropic
    client = anthropic.Anthropic()

    for i in range(0, len(todo), MAX_REQUESTS_PER_BATCH):
        group = todo[i:i + MAX_REQUESTS_PER_BATCH]
        requests, chunk_ids = [], []
        for j, c in enumerate(group):
            cid = f"r{j}"
            requests.append(build_request(cid, docs[c["doc_id"]]["text"], c["text"], args.max_doc_chars))
            chunk_ids.append(c["chunk_id"])
        batch = client.messages.batches.create(requests=requests)
        state["batches"].append({
            "batch_id": batch.id,
            "chunk_ids": chunk_ids,          # index j -> chunk_id (custom_id "r{j}")
            "collected": False,
            "submitted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        save_state(state_path, state)
        print(f"배치 제출: {batch.id}  ({len(group):,}건)")

    print(f"\n상태 파일: {state_path}")
    print(f"진행 확인: python contextualize.py status --chunks {chunks_path}")


def cmd_status(args):
    chunks_path, docs_path, out_path, state_path = _paths(args)
    state = load_state(state_path)
    if not state["batches"]:
        print("제출된 배치가 없습니다.")
        return

    import anthropic
    client = anthropic.Anthropic()
    for b in state["batches"]:
        tag = "[수거완료]" if b.get("collected") else ""
        if b.get("collected"):
            print(f"{b['batch_id']}  {tag}  ({len(b['chunk_ids']):,}건, {b['submitted_at']})")
            continue
        info = client.messages.batches.retrieve(b["batch_id"])
        rc = info.request_counts
        print(f"{b['batch_id']}  status={info.processing_status}  "
              f"succeeded={rc.succeeded} errored={rc.errored} processing={rc.processing} "
              f"({b['submitted_at']})")
    print(f"\nended(완료)면: python contextualize.py collect --chunks {chunks_path}")


def cmd_collect(args):
    chunks_path, docs_path, out_path, state_path = _paths(args)
    state = load_state(state_path)
    if not state["batches"]:
        print("제출된 배치가 없습니다.")
        return

    chunk_by_id = {c["chunk_id"]: c for c in load_jsonl(chunks_path)}

    import anthropic
    client = anthropic.Anthropic()

    any_collected = False
    for b in state["batches"]:
        if b.get("collected"):
            continue
        info = client.messages.batches.retrieve(b["batch_id"])
        if info.processing_status != "ended":
            print(f"{b['batch_id']} 아직 진행 중 ({info.processing_status}) — 건너뜀")
            continue

        rows, n_ok, n_err = [], 0, 0
        for res in client.messages.batches.results(b["batch_id"]):
            idx = int(res.custom_id[1:])  # "r{j}" -> j
            chunk_id = b["chunk_ids"][idx]
            c = chunk_by_id.get(chunk_id)
            if c is None:
                continue  # chunks 파일이 그 사이 바뀐 경우 방어
            if res.result.type == "succeeded":
                ctx = "".join(
                    blk.text for blk in res.result.message.content if blk.type == "text"
                ).strip()
                row = dict(c)
                row["context"] = ctx
                row["embed_text"] = f"{ctx}\n\n{c['text']}" if ctx else c["text"]
                rows.append(row)
                n_ok += 1
            else:
                n_err += 1  # 실패분은 out에 안 쓴다 -> 다음 submit 때 자동 재시도 대상

        append_jsonl(out_path, rows)
        b["collected"] = True
        save_state(state_path, state)
        any_collected = True
        print(f"{b['batch_id']}  수거 완료: 성공 {n_ok:,} / 실패(재시도 대상) {n_err:,}")

    if not any_collected:
        print("아직 수거할 완료된 배치가 없습니다. 잠시 후 status로 다시 확인하세요.")
    else:
        print(f"\n저장: {out_path}")
        print(f"다음 단계:\n  python build_index.py --chunks {out_path} --bm25 --dense")
        print(f"실패분이 있었다면 재시도:\n  python contextualize.py submit --chunks {chunks_path} --yes")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    common = dict(type=Path)
    for name in ("submit", "status", "collect"):
        p = sub.add_parser(name)
        p.add_argument("--chunks", type=Path, default=CFG.chunks_path)
        p.add_argument("--docs", type=Path, default=None)
        p.add_argument("--out", type=Path, default=None)
        if name == "submit":
            p.add_argument("--limit", type=int, default=None, help="스모크 테스트용 청크 수 제한")
            p.add_argument("--max-doc-chars", type=int, default=12000)
            p.add_argument("--yes", action="store_true", help="비용 확인 없이 바로 제출")

    args = ap.parse_args()
    {"submit": cmd_submit, "status": cmd_status, "collect": cmd_collect}[args.cmd](args)


if __name__ == "__main__":
    main()
