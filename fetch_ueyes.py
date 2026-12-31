"""Fetch, verify, unpack and inventory the UEyes dataset (Zenodo 8010312).

    uv run fetch_ueyes.py download [--root PATH]
    uv run fetch_ueyes.py verify   [--root PATH]
    uv run fetch_ueyes.py unpack   [--root PATH]
    uv run fetch_ueyes.py summary  [--root PATH]

The archive is 12.9 GB and unpacks to ~20 GB; the default root lives on disk
under ~/.local/share (never /tmp, which is RAM on this host).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

DEFAULT_ROOT = Path.home() / ".local" / "share" / "saliency-ueyes"
ZIP_NAME = "UEyes_dataset.zip"
METADATA_NAMES = ("image_types.csv", "info.csv")
URL = "https://zenodo.org/api/records/8010312/files/UEyes_dataset.zip/content"
EXPECTED_MD5 = "c2d53e6af0a47e1f459416d6839ec2c1"


def md5_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def download(root: Path, url: str = URL, expected_md5: str = EXPECTED_MD5) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    dest = root / ZIP_NAME
    if dest.exists() and md5_file(dest) == expected_md5:
        print(f">> {dest} already present and md5 matches")
        return dest
    target_size = None
    request = urllib.request.Request(url, headers={"User-Agent": "saliency-ueyes-fetch/1.0"})
    if dest.exists():
        offset = dest.stat().st_size
        request.add_header("Range", f"bytes={offset}-")
        print(f">> resuming {dest} at {offset} bytes")
    with urllib.request.urlopen(request, timeout=120) as response:
        if response.status == 200 and dest.exists():
            print(">> server ignored Range, restarting download")
            dest.unlink()
        length = response.headers.get("Content-Length")
        if length is not None:
            target_size = int(length) + (dest.stat().st_size if dest.exists() and response.status == 206 else 0)
        mode = "ab" if response.status == 206 and dest.exists() else "wb"
        written = dest.stat().st_size if mode == "ab" else 0
        next_report = written + 512 * 1024 * 1024
        with dest.open(mode) as handle:
            while True:
                block = response.read(8 * 1024 * 1024)
                if not block:
                    break
                handle.write(block)
                written += len(block)
                if written >= next_report:
                    pct = f" ({100.0 * written / target_size:.1f}%)" if target_size else ""
                    print(f">> {written / 1e9:.2f} GB{pct}", flush=True)
                    next_report += 512 * 1024 * 1024
    print(f">> downloaded {dest} ({dest.stat().st_size / 1e9:.2f} GB)")
    return dest


def verify(root: Path, expected_md5: str = EXPECTED_MD5) -> Path:
    zip_path = root / ZIP_NAME
    if not zip_path.exists():
        raise SystemExit(f"error: {zip_path} does not exist; run `uv run fetch_ueyes.py download`")
    print(f">> md5 {zip_path} ...", flush=True)
    actual = md5_file(zip_path)
    if actual != expected_md5:
        raise SystemExit(f"error: md5 mismatch: expected {expected_md5}, got {actual}")
    print(f">> md5 matches {expected_md5}")
    return zip_path


def find_dataset_dir(root: Path) -> Path:
    for candidate in [root, *[p for p in root.iterdir() if p.is_dir()]]:
        if any((candidate / name).is_file() for name in METADATA_NAMES):
            return candidate
    raise SystemExit(
        f"error: none of {METADATA_NAMES} found under {root}; run `uv run fetch_ueyes.py unpack`"
    )


def unpack(root: Path, expected_md5: str = EXPECTED_MD5) -> Path:
    zip_path = verify(root, expected_md5)
    usage = shutil.disk_usage(root)
    with zipfile.ZipFile(zip_path) as archive:
        uncompressed = sum(info.file_size for info in archive.infolist())
        needed = int(uncompressed * 1.05)
        free = usage.free
        print(f">> archive unpacks to {uncompressed / 1e9:.2f} GB; {free / 1e9:.2f} GB free")
        if free < needed:
            raise SystemExit(f"error: need ~{needed / 1e9:.1f} GB free, have {free / 1e9:.1f} GB")
        entries = archive.infolist()
        total = len(entries)
        skipped = 0
        for index, info in enumerate(entries, 1):
            if info.filename.startswith("__MACOSX/") or info.filename.endswith(".DS_Store"):
                skipped += 1
            else:
                archive.extract(info, root)
            if index % 2000 == 0 or index == total:
                print(f">> extracted {index}/{total} (skipped {skipped} macOS metadata entries)", flush=True)
    dataset_dir = find_dataset_dir(root)
    print(f">> dataset root: {dataset_dir}")
    return dataset_dir


def summary(root: Path, out: Path | None = None) -> dict[str, object]:
    dataset_dir = find_dataset_dir(root)
    top = sorted(p.name for p in dataset_dir.iterdir())
    counts: dict[str, int] = {}
    for name in top:
        path = dataset_dir / name
        if path.is_dir():
            counts[name] = sum(1 for _ in path.rglob("*") if _.is_file())
        else:
            counts[name] = 1

    metadata_path = next(dataset_dir / name for name in METADATA_NAMES if (dataset_dir / name).is_file())
    with metadata_path.open(newline="", encoding="utf-8-sig") as handle:
        header_line = handle.readline()
        delimiter = ";" if ";" in header_line else ","
        handle.seek(0)
        reader = csv.DictReader(handle, delimiter=delimiter)
        columns = list(reader.fieldnames or [])
        rows = list(reader)
    split_column = next(
        (c for c in columns if "train" in c.lower() or "test" in c.lower() or "split" in c.lower()), None
    )
    category_column = next((c for c in columns if "category" in c.lower() or "type" in c.lower()), None)
    filename_column = next((c for c in columns if "name" in c.lower() or "image" in c.lower()), columns[0])
    split_counts: dict[str, Counter[str]] = {}
    if split_column is not None:
        split_counts["by_split"] = Counter(row[split_column] for row in rows)
        if category_column is not None:
            split_counts["by_split_category"] = Counter(
                f"{row[split_column]}/{row[category_column]}" for row in rows
            )
    result: dict[str, object] = {
        "dataset_dir": str(dataset_dir),
        "top_level": top,
        "file_counts": counts,
        "metadata_csv": {
            "path": str(metadata_path),
            "delimiter": delimiter,
            "columns": columns,
            "rows": len(rows),
            "filename_column": filename_column,
            "split_column": split_column,
            "category_column": category_column,
            "counts": {k: dict(v) for k, v in split_counts.items()},
            "first_rows": rows[:3],
        },
        "sample_image_path": (
            str(sorted((dataset_dir / "images").glob("*"))[0])
            if (dataset_dir / "images").is_dir()
            else None
        ),
    }
    text = json.dumps(result, indent=2)
    print(text)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and inventory the UEyes dataset.")
    parser.add_argument("action", choices=["download", "verify", "unpack", "summary"])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--summary-out", type=Path, default=None)
    args = parser.parse_args()
    if args.action == "download":
        download(args.root)
    elif args.action == "verify":
        verify(args.root)
    elif args.action == "unpack":
        unpack(args.root)
    else:
        summary(args.root, args.summary_out)
    os.environ.setdefault("UEYES_ROOT", str(args.root))


if __name__ == "__main__":
    main()
