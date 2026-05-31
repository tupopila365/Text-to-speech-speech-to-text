#!/usr/bin/env python3
"""
Generate a transcript template CSV from audio files so you can fill in text manually
or paste from JW.org articles.

Example:
  python scripts/create_transcript_template.py data/processed/oshiwambo \\
      --output data/processed/oshiwambo/transcripts.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from utils import find_audio_files, has_segment_siblings


def main() -> None:
    parser = argparse.ArgumentParser(description="Create empty transcripts.csv for manual alignment.")
    parser.add_argument("input_dir", type=Path, help="Folder with WAV files")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output CSV path (default: input_dir/transcripts.csv)",
    )
    parser.add_argument(
        "--source",
        default="",
        help="Default source tag (e.g. jw.org, field_recording, google_drive)",
    )
    parser.add_argument(
        "--include-parents",
        action="store_true",
        help="Include unsplit parent WAVs (default: segments only when present)",
    )
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    output = args.output or (input_dir / "transcripts.csv")
    files = [f for f in find_audio_files(input_dir) if f.suffix.lower() == ".wav"]
    if not args.include_parents:
        files = [f for f in files if not has_segment_siblings(f)]

    if not files:
        raise SystemExit(f"No WAV files in {input_dir}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["file_name", "text", "speaker_id", "source", "verified", "notes"],
        )
        writer.writeheader()
        for path in files:
            writer.writerow({
                "file_name": path.name,
                "text": "",
                "speaker_id": "",
                "source": args.source,
                "verified": "no",
                "notes": "",
            })

    print(f"Created template with {len(files)} rows: {output}")
    print("\nFill in the 'text' column to match each audio clip exactly.")
    print("Set verified=yes after a native speaker confirms alignment.")


if __name__ == "__main__":
    main()
