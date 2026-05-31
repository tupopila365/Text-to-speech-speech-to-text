#!/usr/bin/env python3
"""Show Google Drive sync progress (local files vs Drive total)."""

from __future__ import annotations

import argparse
from pathlib import Path

import gdown
import yaml

DEFAULT_FOLDER_ID = "1Jn4ucRMqL4Eaqw496hxJMENcBtKcwC7E"
DEFAULT_OUTPUT = Path("data/raw/google_drive")
AUDIO_EXT = {".webm", ".wav", ".mp3", ".m4a", ".ogg", ".flac", ".opus"}


def load_config() -> dict:
    cfg_path = Path(__file__).resolve().parents[1] / "config" / "languages.yaml"
    if cfg_path.exists():
        with cfg_path.open(encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def count_drive_files(folder_id: str) -> int:
    url = f"https://drive.google.com/drive/folders/{folder_id}"
    entries = gdown.download_folder(url, skip_download=True, quiet=True, use_cookies=False)
    return len(entries)


def scan_local(output: Path) -> dict:
    files = list(output.rglob("*")) if output.exists() else []
    files = [f for f in files if f.is_file()]
    by_ext: dict[str, int] = {}
    by_folder: dict[str, int] = {}
    total_bytes = 0
    audio = 0
    text = 0
    for f in files:
        total_bytes += f.stat().st_size
        ext = f.suffix.lower() or "(no ext)"
        by_ext[ext] = by_ext.get(ext, 0) + 1
        top = f.relative_to(output).parts[0] if f.relative_to(output).parts else "."
        by_folder[top] = by_folder.get(top, 0) + 1
        if ext in AUDIO_EXT:
            audio += 1
        elif ext == ".txt":
            text += 1
    return {
        "total": len(files),
        "audio": audio,
        "text": text,
        "bytes": total_bytes,
        "by_ext": by_ext,
        "by_folder": by_folder,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Show Google Drive sync progress.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--folder-id", help="Override Drive folder ID")
    parser.add_argument("--skip-drive-count", action="store_true", help="Only scan local disk (faster)")
    args = parser.parse_args()

    cfg = load_config()
    gdrive = cfg.get("google_drive", {})
    folder_id = args.folder_id or gdrive.get("folder_id", DEFAULT_FOLDER_ID)
    output = args.output.resolve()

    local = scan_local(output)
    total = None
    if not args.skip_drive_count:
        print("Counting files on Google Drive (may take ~30s)...")
        total = count_drive_files(folder_id)

    print()
    print("=== Google Drive sync progress ===")
    print(f"Local folder:  {output}")
    print(f"Downloaded:    {local['total']} files", end="")
    if total is not None:
        pct = 100.0 * local["total"] / total if total else 0
        print(f" / {total} on Drive ({pct:.1f}%)")
    else:
        print()
    print(f"  Audio:       {local['audio']}")
    print(f"  Transcripts: {local['text']}")
    print(f"  Size:        {local['bytes'] / (1024 * 1024):.2f} MB")

    if local["by_folder"]:
        print("\nBy subfolder:")
        for name, count in sorted(local["by_folder"].items()):
            print(f"  {name}: {count}")

    if local["by_ext"]:
        print("\nBy type:")
        for ext, count in sorted(local["by_ext"].items(), key=lambda x: -x[1]):
            print(f"  {ext}: {count}")

    if total is not None and local["total"] < total:
        remaining = total - local["total"]
        print(f"\nRemaining: ~{remaining} files")
        print("Resume sync:")
        print(
            f'  python scripts/sync_gdrive.py --url "https://drive.google.com/drive/folders/{folder_id}" '
            f'--output {output.as_posix()}'
        )


if __name__ == "__main__":
    main()
