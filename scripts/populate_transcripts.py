#!/usr/bin/env python3
"""
Fill transcripts.csv from JW.org sidecar .txt files and Google Drive bilingual notes.

Proportional split assigns long JW readings across segment clips by duration.
Short Google Drive clips get their sidecar text directly.

Example:
  python scripts/populate_transcripts.py --language silozi \\
      --processed data/processed/silozi --raw data/raw/silozi
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import soundfile as sf

from utils import (
    assign_text_to_segments,
    extract_language_text,
    find_audio_files,
    has_segment_siblings,
    is_segment_clip,
    slugify,
)


def find_sidecar_txt(raw_dir: Path, wav_stem: str) -> Path | None:
    for txt in raw_dir.rglob("*.txt"):
        if slugify(txt.stem) == wav_stem or txt.stem.lower() == wav_stem.lower():
            return txt
    return None


def collect_rows(processed_dir: Path, raw_dir: Path, language: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen: set[str] = set()

    wav_files = [f for f in find_audio_files(processed_dir) if f.suffix.lower() == ".wav"]
    wav_files = [
        f for f in wav_files if not has_segment_siblings(f) and not is_segment_clip(f)
    ]

    for wav in wav_files:
        if wav.name in seen:
            continue
        seen.add(wav.name)

        sidecar = find_sidecar_txt(raw_dir, wav.stem)
        if not sidecar:
            sidecar = find_sidecar_txt(raw_dir, slugify(wav.stem))

        text = extract_language_text(sidecar, language) if sidecar else ""
        source = "jw.org" if "jw_org" in str(wav).lower() else "google_drive" if sidecar else ""
        notes = "auto from sidecar" if text else "needs manual transcript"

        rows.append({
            "file_name": wav.name,
            "text": text,
            "speaker_id": "",
            "source": source,
            "verified": "no" if text else "no",
            "notes": notes,
        })

    for parent in find_audio_files(processed_dir):
        if parent.suffix.lower() != ".wav" or not has_segment_siblings(parent):
            continue

        segments_dir = parent.parent / "segments"
        segment_files = sorted(segments_dir.glob(f"{parent.stem}_seg*.wav"))
        if not segment_files:
            continue

        sidecar = find_sidecar_txt(raw_dir, parent.stem)
        full_text = extract_language_text(sidecar, language) if sidecar else ""

        seg_meta = []
        for seg in segment_files:
            info = sf.info(str(seg))
            seg_meta.append((seg.name, info.duration))

        mapping = assign_text_to_segments(full_text, seg_meta) if full_text else {}

        for seg in segment_files:
            if seg.name in seen:
                continue
            seen.add(seg.name)
            rows.append({
                "file_name": seg.name,
                "text": mapping.get(seg.name, ""),
                "speaker_id": "",
                "source": "jw.org",
                "verified": "no",
                "notes": "auto proportional split — verify alignment" if mapping.get(seg.name) else "needs manual transcript",
            })

    rows.sort(key=lambda r: r["file_name"])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Populate transcripts.csv from sidecar .txt files.")
    parser.add_argument("--language", required=True, choices=["oshiwambo", "silozi", "thimbukushu"])
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        help="Output CSV (default: processed/transcripts.csv)",
    )
    args = parser.parse_args()

    processed_dir = args.processed.resolve()
    raw_dir = args.raw.resolve()
    output = args.output or (processed_dir / "transcripts.csv")

    rows = collect_rows(processed_dir, raw_dir, args.language)
    if not rows:
        raise SystemExit(f"No WAV files found under {processed_dir}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["file_name", "text", "speaker_id", "source", "verified", "notes"],
        )
        writer.writeheader()
        writer.writerows(rows)

    with_text = sum(1 for r in rows if r["text"].strip())
    print(f"Wrote {len(rows)} rows to {output}")
    print(f"  With text: {with_text}")
    print(f"  Empty:     {len(rows) - with_text}")
    if len(rows) - with_text:
        print("\nFill remaining 'text' cells manually, then set verified=yes.")


if __name__ == "__main__":
    main()
