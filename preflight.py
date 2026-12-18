"""
STEP 0.7. 원천데이터 사전 점검 (Preflight).

★ 청킹·임베딩을 시작하기 전에 반드시 이걸 먼저 돌린다.
  임베딩은 1시간 넘게 걸리는데, 매핑이 틀려 있으면 전부 헛수고가 된다.

확인하는 것:
  1. (source, source_spec) 교차표 — 전수 기준
  2. unknown 으로 빠지는 문서가 몇 %인지, 어떤 spec 때문인지
  3. 티어별 문서 수 / 토큰 / 예상 청크 수 / 예상 임베딩 시간
  4. 매핑에 없는 spec 목록 (그대로 복붙해서 config 에 추가할 수 있는 형태)

    python preflight.py                 # 전수 (11만 건, 3~5분)
    python preflight.py --sample 20000  # 빠른 확인
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from tqdm import tqdm

from config import CFG, SOURCE_CODE_MAP, SOURCE_SPEC_MAP, SOURCE_TRUST, TIERS
from load_data import infer_source_type, is_qa_record, norm_spec

HANGUL_RANGE = ("\uac00", "\ud7a3")


def read_json(p: Path):
    with open(p, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def est_tokens(text: str) -> float:
    """한국어 ≈2.5자/토큰, 영문 ≈4자/토큰."""
    if not text:
        return 0.0
    head = text[:1000]
    ko = sum(1 for c in head if HANGUL_RANGE[0] <= c <= HANGUL_RANGE[1])
    return len(text) / (2.5 if ko / max(len(head), 1) > 0.05 else 4.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=CFG.raw_dir)
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu-chunks-per-min", type=int, default=2200,
                    help="T4 기준 임베딩 처리량. 실측하면 더 정확해진다.")
    args, _ = ap.parse_known_args()

    CFG.ensure_dirs()

    files = [p for p in args.raw.rglob("*.json") if "라벨" not in str(p)]
    if not files:
        raise SystemExit(f"원천데이터를 못 찾았습니다: {args.raw}")
    n_total = len(files)
    if args.sample and args.sample < n_total:
        random.seed(args.seed)
        files = random.sample(files, args.sample)
    scale = n_total / len(files)

    print(f"원천데이터 {n_total:,}건 중 {len(files):,}건 스캔 (배율 ×{scale:.2f})\n")

    pair = Counter()                    # (source, spec_display) -> 문서수
    by_type = Counter()                 # source_type -> 문서수
    tok_by_type = defaultdict(float)
    unknown_spec = Counter()            # unknown 을 유발한 (source, spec)
    listform = 0
    n_bad = 0
    n_qa = 0                            # 라벨링(QA) 파일 — 코퍼스에서 제외됨

    for fp in tqdm(files, desc="스캔"):
        try:
            r = read_json(fp)
        except Exception:
            n_bad += 1
            continue
        if not isinstance(r, dict):
            n_bad += 1
            continue
        # 라벨링데이터(QA)는 코퍼스가 아니다. 세어만 두고 건너뛴다.
        if is_qa_record(r):
            n_qa += 1
            continue

        raw_spec = r.get("source_spec")
        if isinstance(raw_spec, (list, tuple)):
            listform += 1
            disp = f"[리스트] {raw_spec[:1]}..."
        else:
            disp = str(raw_spec)

        src = r.get("source")
        content = r.get("content") or ""
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)

        stype = infer_source_type(fp, r)
        pair[(src, disp)] += 1
        by_type[stype] += 1
        tok_by_type[stype] += est_tokens(content)
        if stype == "unknown":
            unknown_spec[(src, norm_spec(raw_spec) or disp)] += 1

    # ── 1. 교차표 ─────────────────────────────────────────────
    print("\n" + "=" * 74)
    print("1. (source, source_spec) 교차표")
    print("=" * 74)
    print(f"{'source':>7} {'source_spec':<34}{'문서수':>9}{'판정':>16}")
    print("-" * 74)
    for (src, disp), n in pair.most_common(40):
        spec_key = disp.lower().strip()
        if spec_key in SOURCE_SPEC_MAP:
            verdict = SOURCE_SPEC_MAP[spec_key]
        else:
            verdict = SOURCE_CODE_MAP.get(src, "unknown") if src is not None else "unknown"
            verdict += " (코드폴백)" if verdict != "unknown" else ""
        print(f"{str(src):>7} {disp[:33]:<34}{n:>9,}{verdict:>16}")

    # ── 2. unknown 점검 ───────────────────────────────────────
    n_scanned = sum(by_type.values())
    n_unknown = by_type.get("unknown", 0)
    rate = n_unknown / max(n_scanned, 1)
    print("\n" + "=" * 74)
    print("2. unknown 점검")
    print("=" * 74)
    print(f"  라벨링(QA) 파일: {n_qa:,}건 — 코퍼스에서 제외 (지식베이스 누수 방지)")
    print(f"  리스트형 source_spec: {listform:,}건 ({listform/max(n_scanned,1):.1%}) — source 코드로 판정")
    print(f"  파싱 실패: {n_bad:,}건")
    print(f"  unknown: {n_unknown:,} / {n_scanned:,}  ({rate:.1%})")
    if rate > 0.05:
        print("\n  ⛔ unknown 이 5%를 넘습니다. 아래 spec 을 config.py 에 추가하세요:\n")
        print("  SOURCE_SPEC_MAP.update({")
        for (src, spec), n in unknown_spec.most_common(20):
            print(f'      {spec!r:<40}: "???",   # source={src}, {n:,}건')
        print("  })")
        print("\n  또는 SOURCE_CODE_MAP 에 누락된 source 코드를 추가하세요.")
    else:
        print("  ✅ 매핑 충분 — 청킹으로 진행 가능")

    # ── 3. 티어별 규모 ────────────────────────────────────────
    print("\n" + "=" * 74)
    print("3. 티어별 규모와 예상 소요 시간 (전수 환산)")
    print("=" * 74)
    print(f"{'티어':<5}{'구성':<44}{'문서':>9}{'토큰':>11}{'청크':>10}{'임베딩':>9}")
    print("-" * 90)
    grand = {}
    for tier, types in TIERS.items():
        docs = sum(by_type.get(t, 0) for t in types) * scale
        toks = sum(tok_by_type.get(t, 0.0) for t in types) * scale
        chunks = toks / (CFG.chunk_tokens - CFG.chunk_overlap_tokens)
        mins = chunks / args.gpu_chunks_per_min
        grand[tier] = (docs, toks, chunks, mins)
        label = ", ".join(types)
        print(f"{tier:<5}{label[:43]:<44}{docs:>9,.0f}{toks/1e6:>10.1f}M{chunks:>10,.0f}{mins:>8.0f}분")

    ab = tuple(a + b for a, b in zip(grand["A"], grand["B"]))
    print("-" * 90)
    print(f"{'A+B':<5}{'권장 조합 (nedrug 제외)':<44}"
          f"{ab[0]:>9,.0f}{ab[1]/1e6:>10.1f}M{ab[2]:>10,.0f}{ab[3]:>8.0f}분")

    # ── 4. 권고 ───────────────────────────────────────────────
    print("\n" + "=" * 74)
    print("4. 권고")
    print("=" * 74)
    print(f"""
  ① A티어만 먼저 (약 {grand['A'][3]:.0f}분) — 파이프라인이 끝까지 도는지 확인
       python chunk.py --tiers A
       python build_index.py --bm25 --dense

  ② 확인되면 A+B (약 {ab[3]:.0f}분) — 세션 끊겨도 재실행하면 이어서 계산됨
       python chunk.py --tiers A B
       python build_index.py --bm25 --dense

  ③ C티어(nedrug)는 기본 제외. 문서의 31%지만 국시형 임상 문항엔 노이즈.
     ablation 에서 "넣으면 오히려 떨어진다"를 보여주는 용도로만 별도 실행.
""")

    out = CFG.work_dir / "preflight.json"
    out.write_text(json.dumps({
        "n_total": n_total, "scanned": n_scanned, "scale": scale,
        "unknown_rate": rate, "listform": listform, "qa_files_excluded": n_qa,
        "by_type": dict(by_type),
        "tokens_by_type": {k: round(v * scale) for k, v in tok_by_type.items()},
        "unknown_specs": [{"source": s, "spec": sp, "n": n}
                          for (s, sp), n in unknown_spec.most_common(30)],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
