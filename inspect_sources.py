"""
STEP 0.5. 원천데이터의 source / source_spec 코드 실측.

출처 유형이 파일 경로가 아니라 JSON 필드 안에 있다는 게 확인됐으므로,
실제로 어떤 코드가 몇 건씩 있는지 세어보고 매핑을 채운다.
(추측하지 말고 데이터로 확인 — 이 표가 곧 코퍼스 선정 근거가 된다)

    python inspect_sources.py
    python inspect_sources.py --sample 20000     # 빠르게 훑기

출력: 콘솔 + data/work/source_report.md
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from tqdm import tqdm

from config import CFG, DOMAIN_MAP


def read_json(path: Path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=CFG.raw_dir)
    ap.add_argument("--sample", type=int, default=None,
                    help="전수 대신 N개만 확인 (빠른 확인용)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    CFG.ensure_dirs()

    # 원천데이터만 (라벨링 제외)
    files = [p for p in args.raw.rglob("*.json")
             if "원천" in str(p) or ("라벨" not in str(p) and "cid_" in p.name)]
    if not files:
        files = [p for p in args.raw.rglob("*.json") if "라벨" not in str(p)]
    print(f"원천데이터 후보 {len(files):,}개")

    if args.sample and args.sample < len(files):
        random.seed(args.seed)
        files = random.sample(files, args.sample)
        print(f"  -> {len(files):,}개 샘플링")

    pair = Counter()                    # (source, source_spec) -> 문서 수
    chars = Counter()                   # (source, source_spec) -> 총 글자수
    lang = defaultdict(Counter)         # source_spec -> {ko, en}
    dom = defaultdict(Counter)          # source_spec -> domain
    year = defaultdict(Counter)
    example: dict[str, str] = {}

    for fp in tqdm(files, desc="스캔"):
        try:
            r = read_json(fp)
        except Exception:
            continue
        if not isinstance(r, dict):
            continue
        src = r.get("source")
        spec = str(r.get("source_spec", "?"))
        content = r.get("content") or ""
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)

        pair[(src, spec)] += 1
        chars[(src, spec)] += len(content)
        ko = sum(1 for ch in content[:500] if "\uac00" <= ch <= "\ud7a3")
        lang[spec]["ko" if ko > 20 else "en"] += 1
        dom[spec][str(r.get("domain"))] += 1
        year[spec][str(r.get("creation_year"))] += 1
        if spec not in example and len(content) > 200:
            example[spec] = content[:400].replace("\n", " ")

    if not pair:
        raise SystemExit("원천데이터를 못 찾았습니다. --raw 경로를 확인하세요.")

    lines = ["# 원천데이터 source / source_spec 실측", ""]
    total_docs = sum(pair.values())
    total_chars = sum(chars.values())
    lines.append(f"- 문서 {total_docs:,}건 / {total_chars:,}자 "
                 f"(≈{total_chars/2.5:,.0f} 토큰 추정)")
    if args.sample:
        lines.append(f"- ⚠️ 전수가 아닌 {len(files):,}개 샘플 기준")
    lines.append("")
    lines.append("| source | source_spec | 문서수 | 비중 | 총 글자수 | 주 언어 | 주 진료과 |")
    lines.append("|---|---|---:|---:|---:|---|---|")
    for (src, spec), n in pair.most_common():
        c = chars[(src, spec)]
        top_lang = lang[spec].most_common(1)[0][0]
        top_dom = dom[spec].most_common(1)[0][0]
        lines.append(f"| {src} | `{spec}` | {n:,} | {n/total_docs:6.1%} | {c:,} | "
                     f"{top_lang} | {DOMAIN_MAP.get(top_dom, top_dom)} |")

    lines += ["", "## source_spec별 내용 샘플", ""]
    for spec, ex in sorted(example.items()):
        lines += [f"**`{spec}`**", "", f"> {ex}...", ""]

    lines += [
        "## 다음 할 일",
        "",
        "1. 위 표에서 **임상 질의응답에 실제로 쓸 만한 source_spec**을 고른다.",
        "   (의약품 허가정보·동의서처럼 국시형 문제와 무관한 출처는 제외 대상)",
        "2. `config.py` 의 `SOURCE_SPEC_MAP` 에 코드 -> 유형·신뢰도를 채운다.",
        "3. `python chunk.py --source-types <고른 유형들> --lang ko` 로 다시 청킹.",
    ]

    out = CFG.work_dir / "source_report.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines[:40]))
    print(f"\n... 전체 리포트: {out}")


if __name__ == "__main__":
    main()
