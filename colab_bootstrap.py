"""
Colab 전용 부트스트랩.

핵심 전략 — 읽는 것과 쓰는 것의 위치를 다르게 둔다.
  RAW  : Drive -> 로컬 /content 로 복사해서 사용
         (Drive FUSE는 작은 파일 수천 개 읽을 때 초당 수십 개 수준. 청킹/인덱싱에서
          코퍼스를 여러 번 훑기 때문에 로컬 복사 한 번이 압도적으로 빠르다)
  WORK : Drive 에 직접 저장
         (세션이 끊기면 /content 는 통째로 날아간다. 임베딩 shard·FAISS·parquet 는
          비싸게 만든 산출물이므로 반드시 Drive에)

사용:
    from colab_bootstrap import bootstrap
    paths = bootstrap()
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

DRIVE_PROJECT = Path("/content/drive/MyDrive/K_DS_해커톤")
LOCAL_RAW = Path("/content/raw")


# ---------------------------------------------------------------------------
def check_env() -> None:
    print("=" * 60)
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            mem = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"GPU  : {name} ({mem:.1f}GB)")
        else:
            print("GPU  : 없음  ← 런타임 > 런타임 유형 변경 > T4 GPU 로 바꾸세요")
            print("       (CPU로 임베딩하면 3만 청크에 10시간 이상 걸립니다)")
    except ImportError:
        print("GPU  : torch 미설치")

    free = shutil.disk_usage("/content").free / 1e9
    print(f"디스크: /content 여유 {free:.1f}GB")
    print(f"파이썬: {sys.version.split()[0]}")
    print("=" * 60)


# ---------------------------------------------------------------------------
def merge_split_zips(folder: Path) -> list[Path]:
    """AI Hub 분할 압축(.zip.part001 ...)을 병합해 .zip 으로 만든다."""
    made = []
    stems = {p.name.split(".zip.part")[0] for p in folder.rglob("*.zip.part*")}
    for stem in sorted(stems):
        parts = sorted(folder.rglob(f"{stem}.zip.part*"),
                       key=lambda p: int(p.name.split("part")[-1]))
        if not parts:
            continue
        target = parts[0].parent / f"{stem}.zip"
        if target.exists() and target.stat().st_size > 0:
            made.append(target)
            continue
        print(f"  병합: {stem}  ({len(parts)} parts)")
        with open(target, "wb") as out:
            for p in parts:
                with open(p, "rb") as f:
                    shutil.copyfileobj(f, out, length=8 * 1024 * 1024)
        made.append(target)
    return made


def extract_zips(src: Path, dst: Path) -> int:
    """src 하위의 모든 zip 을 dst 로 해제. 이미 해제된 건 건너뜀."""
    import zipfile
    n = 0
    for zp in sorted(src.rglob("*.zip")):
        marker = dst / f".extracted_{zp.stem}"
        if marker.exists():
            continue
        rel = zp.parent.relative_to(src)
        out = dst / rel
        out.mkdir(parents=True, exist_ok=True)
        print(f"  해제: {zp.name} -> {out}")
        try:
            with zipfile.ZipFile(zp) as z:
                z.extractall(out)
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
            n += 1
        except zipfile.BadZipFile:
            print(f"    [!] 손상된 zip: {zp.name} (분할 병합이 덜 됐을 수 있음)")
    return n


def copy_raw(drive_raw: Path, local_raw: Path) -> None:
    """Drive -> 로컬 복사. rsync 로 증분 복사하므로 재실행해도 안전."""
    local_raw.mkdir(parents=True, exist_ok=True)
    print(f"복사: {drive_raw}  ->  {local_raw}")
    r = subprocess.run(
        ["rsync", "-a", "--info=progress2", f"{drive_raw}/", f"{local_raw}/"],
        capture_output=False,
    )
    if r.returncode != 0:
        print("  rsync 실패 -> shutil 로 대체")
        shutil.copytree(drive_raw, local_raw, dirs_exist_ok=True)


def summarize(root: Path, label: str) -> None:
    from collections import Counter
    c, size = Counter(), 0
    for p in root.rglob("*"):
        if p.is_file():
            c[p.suffix.lower() or "(none)"] += 1
            size += p.stat().st_size
    print(f"\n[{label}] {root}  총 {size/1e9:.2f}GB")
    for ext, n in c.most_common(8):
        print(f"   {ext:<12} {n:>8,}")
    tops = sorted({p.relative_to(root).parts[0] for p in root.rglob("*") if p.is_file()})
    print(f"   최상위 폴더: {tops}")


# ---------------------------------------------------------------------------
def bootstrap(project: Path = DRIVE_PROJECT,
              local_raw: Path = LOCAL_RAW,
              copy_to_local: bool = True) -> dict:
    check_env()

    drive_raw = project / "raw"
    work = project / "data" / "work"
    if not drive_raw.exists():
        raise SystemExit(f"raw 폴더 없음: {drive_raw}\n  Drive 마운트 및 경로를 확인하세요.")
    work.mkdir(parents=True, exist_ok=True)

    # 1) 분할 압축 병합 + 해제 (이미 폴더로 풀려 있으면 아무 일도 안 함)
    if list(drive_raw.rglob("*.zip.part*")):
        print("\n분할 압축 감지 — 병합 중")
        merge_split_zips(drive_raw)
    if list(drive_raw.rglob("*.zip")):
        print("\nzip 해제 중 (로컬로 바로 해제)")
        local_raw.mkdir(parents=True, exist_ok=True)
        extract_zips(drive_raw, local_raw)
        raw = local_raw
    elif copy_to_local:
        copy_raw(drive_raw, local_raw)
        raw = local_raw
    else:
        raw = drive_raw

    summarize(raw, "RAW")

    os.environ["MEDRAG_RAW"] = str(raw)
    os.environ["MEDRAG_WORK"] = str(work)
    print(f"\nMEDRAG_RAW  = {raw}")
    print(f"MEDRAG_WORK = {work}   (Drive에 저장 → 세션 끊겨도 유지)")
    return {"raw": raw, "work": work, "project": project}


if __name__ == "__main__":
    bootstrap()
