#!/usr/bin/env python3
"""
Scan audio folders and report total hours, file counts, and format breakdown.
Use this first to see what you already have on disk or after syncing Google Drive.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import soundfile as sf
from tqdm import tqdm

from utils import AUDIO_EXTENSIONS, find_audio_files, load_config, probe_audio


def main() -> None:
    parser = argparse.ArgumentParser(description="Inventory audio files and total hours.")
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Folder to scan (e.g. data/raw or your Google Drive sync folder)",
    )
    parser.add_argument(
        "--language",
        choices=["oshiwambo", "silozi", "thimbukushu", "all"],
        default="all",
        help="Filter by language subfolder name if present",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/inventory.json"),
        help="Save detailed report as JSON",
    )
    args = parser.parse_args()

    config = load_config()
    lang_targets = {
        lang: cfg["target_hours"] for lang, cfg in config["languages"].items()
    }
    default_target = next(iter(lang_targets.values()), 4)

    root = args.input_dir.resolve()
    if not root.exists():
        raise SystemExit(f"Input folder not found: {root}")

    files = find_audio_files(root)
    if args.language != "all":
        files = [f for f in files if args.language.lower() in str(f).lower()]

    if not files:
        print(f"No audio files found under {root}")
        return

    by_ext: dict[str, int] = defaultdict(int)
    by_lang: dict[str, float] = defaultdict(float)
    total_sec = 0.0
    errors = 0
    rows = []

    for path in tqdm(files, desc="Scanning"):
        meta = probe_audio(path)
        if meta is None:
            continue
        rows.append(meta)
        if "error" in meta:
            errors += 1
            continue

        by_ext[path.suffix.lower()] += 1
        total_sec += meta["duration_sec"]

        lang_key = "unknown"
        for lang in config["languages"]:
            if lang in str(path).lower():
                lang_key = lang
                break
        by_lang[lang_key] += meta["duration_sec"]

    total_hours = total_sec / 3600

    print("\n=== Audio Inventory ===")
    print(f"Root:        {root}")
    print(f"Files:       {len(files)} ({errors} unreadable)")
    print(f"Total:       {total_hours:.2f} hours ({total_sec / 60:.1f} minutes)")
    print(f"Target/lang: {default_target} hours (Phase 1 goal)")
    print("\nBy extension:")
    for ext, count in sorted(by_ext.items()):
        print(f"  {ext}: {count}")
    print("\nBy language (from folder name):")
    for lang, sec in sorted(by_lang.items(), key=lambda x: -x[1]):
        hrs = sec / 3600
        target = lang_targets.get(lang, default_target)
        pct = (hrs / target * 100) if target else 0
        print(f"  {lang}: {hrs:.2f} h ({pct:.0f}% of {target}h target)")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "root": str(root),
        "file_count": len(files),
        "errors": errors,
        "total_hours": round(total_hours, 3),
        "by_extension": dict(by_ext),
        "by_language_hours": {k: round(v / 3600, 3) for k, v in by_lang.items()},
        "target_hours_per_language": lang_targets,
        "files": rows,
    }
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDetailed report: {args.output}")


if __name__ == "__main__":
    main()
