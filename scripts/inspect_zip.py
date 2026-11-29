"""List the contents of a zip archive WITHOUT extracting it.

Skips macOS metadata (``__MACOSX/``, ``._*``) and writes a CSV inventory.

Usage:
    python scripts/inspect_zip.py DETRAC-Images/DETRAC-Images/videos.zip \
        --out outputs/inventory/videos_zip.csv
"""

from __future__ import annotations

import argparse
import csv
import zipfile
from pathlib import Path


def list_zip(zip_path: Path) -> list[dict[str, object]]:
    """Return one row per real (non-metadata, non-directory) file in the zip."""
    rows: list[dict[str, object]] = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename
            if info.is_dir() or name.startswith("__MACOSX/") or Path(name).name.startswith("._"):
                continue
            rows.append({"name": name, "size_mb": round(info.file_size / 1e6, 2)})
    return sorted(rows, key=lambda r: str(r["name"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("zip_path", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="optional CSV output path")
    args = ap.parse_args()

    rows = list_zip(args.zip_path)
    total = sum(float(r["size_mb"]) for r in rows)
    print(f"{len(rows)} files, {total:.1f} MB total")
    for r in rows[:5]:
        print(f"  {r['name']}  ({r['size_mb']} MB)")
    if len(rows) > 5:
        print("  ...")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["name", "size_mb"])
            w.writeheader()
            w.writerows(rows)
        print(f"inventory written to {args.out}")


if __name__ == "__main__":
    main()
