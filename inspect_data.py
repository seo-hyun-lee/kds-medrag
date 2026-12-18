"""
STEP 0. 다운로드 받은 데이터의 실제 구조를 확인한다.

AI Hub 데이터는 배포 시점마다 폴더명/스키마가 조금씩 다르다.
load_data.py 를 손보기 전에 반드시 이걸 먼저 돌려서 실제 키 이름을 확인할 것.

    python inspect_data.py
    python inspect_data.py --raw /mnt/d/aihub/71874 --max-files 5

출력: 콘솔 + data/work/data_report.txt
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from config import CFG


def human(n: int) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}PB"


def sniff_json(path: Path, max_depth: int = 3):
    """JSON 파일의 최상위 구조와 첫 레코드의 키를 파악."""
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            obj = json.load(f)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}

    info = {"root_type": type(obj).__name__}

    if isinstance(obj, list):
        info["n_records"] = len(obj)
        first = obj[0] if obj else None
    elif isinstance(obj, dict):
        info["root_keys"] = list(obj.keys())[:20]
        # 레코드 리스트가 들어있는 키 찾기
        list_keys = [k for k, v in obj.items() if isinstance(v, list) and v]
        info["list_keys"] = list_keys
        first = obj[list_keys[0]][0] if list_keys else obj
    else:
        first = obj

    if isinstance(first, dict):
        info["record_keys"] = list(first.keys())
        # BOM 감지 — qa_id 앞에 \ufeff 가 붙어있는 케이스가 실제로 존재한다
        boms = [k for k in first.keys() if k.startswith("\ufeff")]
        if boms:
            info["BOM_WARNING"] = boms
        preview = {}
        for k, v in list(first.items())[:12]:
            s = str(v)
            preview[k] = s[:200] + ("..." if len(s) > 200 else "")
        info["record_preview"] = preview
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=CFG.raw_dir)
    ap.add_argument("--max-files", type=int, default=3, help="폴더별로 열어볼 JSON 개수")
    args = ap.parse_args()

    root: Path = args.raw
    if not root.exists():
        raise SystemExit(f"경로 없음: {root}\n  MEDRAG_RAW 환경변수 또는 --raw 로 지정하세요.")

    CFG.ensure_dirs()
    lines = []

    def out(s=""):
        print(s)
        lines.append(str(s))

    out(f"# 데이터 리포트\nroot = {root}\n")

    # ---- 1. 확장자별 집계 ----
    by_ext = Counter()
    size_by_ext = Counter()
    by_dir = defaultdict(Counter)
    all_files = [p for p in root.rglob("*") if p.is_file()]
    for p in all_files:
        ext = p.suffix.lower() or "(noext)"
        by_ext[ext] += 1
        size_by_ext[ext] += p.stat().st_size
        by_dir[p.parent.relative_to(root)][ext] += 1

    out("## 확장자별 파일 수")
    for ext, n in by_ext.most_common():
        out(f"  {ext:<10} {n:>7,}개   {human(size_by_ext[ext]):>10}")

    # ---- 2. 폴더 트리 (파일이 있는 폴더만) ----
    out("\n## 폴더별 구성")
    for d in sorted(by_dir.keys(), key=lambda x: str(x)):
        counts = ", ".join(f"{e}:{c}" for e, c in by_dir[d].most_common())
        out(f"  {d}/  ->  {counts}")

    # ---- 3. 폴더별 JSON 스키마 샘플링 ----
    out("\n## JSON 스키마 샘플")
    for d in sorted(by_dir.keys(), key=lambda x: str(x)):
        jsons = sorted((root / d).glob("*.json"))[: args.max_files]
        if not jsons:
            continue
        out(f"\n### {d}/   (json {by_dir[d]['.json']}개 중 {len(jsons)}개 확인)")
        for jp in jsons:
            out(f"  - {jp.name}  ({human(jp.stat().st_size)})")
            info = sniff_json(jp)
            for k, v in info.items():
                if k == "record_preview":
                    out("    record_preview:")
                    for pk, pv in v.items():
                        out(f"      {pk!r}: {pv}")
                else:
                    out(f"    {k}: {v}")

    report = CFG.work_dir / "data_report.txt"
    report.write_text("\n".join(lines), encoding="utf-8")
    out(f"\n\n리포트 저장: {report}")
    out("\n다음 단계: 위 record_keys 를 보고 load_data.py 의 TEXT_KEYS / QA 키 매핑을 확인하세요.")


if __name__ == "__main__":
    main()
