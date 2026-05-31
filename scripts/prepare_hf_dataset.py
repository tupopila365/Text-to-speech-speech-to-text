#!/usr/bin/env python3
"""
Build Hugging Face AudioFolder dataset from processed audio + transcripts.

Input layout (per language):
  data/processed/oshiwambo/
    clip_001.wav
    clip_002.wav
    transcripts.csv   OR   metadata.jsonl

transcripts.csv columns: file_name, text [, speaker_id, source]

Output:
  data/hf/oshiwambo/
    metadata.jsonl
    audio/
      clip_001.wav
      ...

Example:
  python scripts/prepare_hf_dataset.py --language oshiwambo \\
      --input data/processed/oshiwambo --output data/hf/oshiwambo
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from pathlib import Path

import soundfile as sf
from tqdm import tqdm

from utils import find_audio_files, has_segment_siblings, load_config, read_jsonl, read_reject_list, write_jsonl


def load_transcripts(input_dir: Path) -> dict[str, str]:
    """Load file_name -> text mapping from CSV or JSONL."""
    csv_path = input_dir / "transcripts.csv"
    jsonl_path = input_dir / "metadata.jsonl"

    mapping: dict[str, str] = {}

    if csv_path.exists():
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = row.get("file_name") or row.get("filename") or row.get("audio")
                text = row.get("text") or row.get("transcription") or row.get("sentence")
                if name and text:
                    mapping[Path(name).name] = text.strip()

    elif jsonl_path.exists():
        for row in read_jsonl(jsonl_path):
            name = row.get("file_name") or row.get("audio")
            text = row.get("text") or row.get("transcription")
            if name and text:
                mapping[Path(name).name] = text.strip()

    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description="Package dataset for Hugging Face AudioFolder.")
    parser.add_argument("--language", required=True, choices=["oshiwambo", "silozi", "thimbukushu"])
    parser.add_argument("--input", type=Path, required=True, help="Processed audio + transcripts")
    parser.add_argument("--output", type=Path, required=True, help="HF-ready output folder")
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--require-transcript",
        action="store_true",
        help="Skip clips without a transcript",
    )
    parser.add_argument(
        "--reject-list",
        type=Path,
        default=None,
        help="Skip clips listed in quality-check reject file (default: reports/rejected_<language>.txt)",
    )
    parser.add_argument(
        "--include-parents",
        action="store_true",
        help="Include unsplit parent WAVs (default: skip when segments/ exists)",
    )
    args = parser.parse_args()

    cfg = load_config()
    lang_cfg = cfg["languages"][args.language]
    input_dir = args.input.resolve()
    output_dir = args.output.resolve()
    audio_out = output_dir / "audio"
    audio_out.mkdir(parents=True, exist_ok=True)

    transcripts = load_transcripts(input_dir)
    reject_path = args.reject_list or Path(f"reports/rejected_{args.language}.txt")
    rejected = read_reject_list(reject_path)
    wav_files = find_audio_files(input_dir)
    wav_files = [f for f in wav_files if f.suffix.lower() == ".wav"]
    if not args.include_parents:
        wav_files = [f for f in wav_files if not has_segment_siblings(f)]

    rows = []
    skipped = 0
    skipped_rejected = 0

    for src in tqdm(wav_files, desc="Packaging"):
        if src.name in rejected:
            skipped_rejected += 1
            continue

        text = transcripts.get(src.name, "")
        if args.require_transcript and not text.strip():
            skipped += 1
            continue

        dst = audio_out / src.name
        if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime:
            shutil.copy2(src, dst)

        info = sf.info(str(dst))
        rows.append({
            "file_name": f"audio/{src.name}",
            "text": text,
            "language": args.language,
            "duration_sec": round(info.duration, 3),
        })

    if not rows:
        raise SystemExit(
            "No clips packaged. Add transcripts.csv with columns: file_name, text"
        )

    random.seed(args.seed)
    random.shuffle(rows)
    split_idx = int(len(rows) * args.train_ratio)
    train_rows = rows[:split_idx]
    val_rows = rows[split_idx:]

    write_jsonl(output_dir / "metadata.jsonl", rows)
    write_jsonl(output_dir / "train.jsonl", train_rows)
    write_jsonl(output_dir / "validation.jsonl", val_rows)

    total_hours = sum(r["duration_sec"] for r in rows) / 3600
    with_transcript = sum(1 for r in rows if r["text"].strip())

    readme = f"""---
language:
- {lang_cfg['hf_code']}
task_categories:
- automatic-speech-recognition
size_categories:
- 1K<n<10K
---

# Namibian AI Languages — {args.language.title()}

Speech dataset for Whisper fine-tuning ({args.language}).

## Stats
- Clips: {len(rows)}
- With transcript: {with_transcript}
- Total hours: {total_hours:.2f}
- Train/val: {len(train_rows)}/{len(val_rows)}

## Load
```python
from datasets import load_dataset, Audio

ds = load_dataset("audiofolder", data_dir=".", split="train")
ds = ds.cast_column("audio", Audio(sampling_rate=16000))
```
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")

    print(f"\n=== HF Dataset: {args.language} ===")
    print(f"Clips:        {len(rows)} ({with_transcript} with transcript)")
    print(f"Skipped:      {skipped} (no transcript)")
    if skipped_rejected:
        print(f"Rejected:     {skipped_rejected} (quality gate)")
    print(f"Total hours:  {total_hours:.2f}")
    print(f"Train/val:    {len(train_rows)}/{len(val_rows)}")
    print(f"Output:       {output_dir}")


if __name__ == "__main__":
    main()
