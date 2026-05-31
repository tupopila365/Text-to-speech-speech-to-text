#!/usr/bin/env python3
"""
Split long audio (e.g. JW.org Bible readings) into ~10–30 s segments for ASR training.
Uses silence detection to avoid cutting mid-word when possible.

Example:
  python scripts/split_long_audio.py data/processed/oshiwambo/long_readings \\
      --output data/processed/oshiwambo/segments --max-sec 25
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm

from utils import find_audio_files, is_segment_clip, load_audio, load_config, slugify


def detect_split_points(
    y: np.ndarray,
    sr: int,
    max_sec: float,
    min_sec: float,
    silence_db: float = -35.0,
) -> list[tuple[int, int]]:
    """Return sample ranges [start, end) for each segment."""
    max_samples = int(max_sec * sr)
    min_samples = int(min_sec * sr)
    total = len(y)

    if total <= max_samples:
        return [(0, total)]

    segments: list[tuple[int, int]] = []
    start = 0

    while start < total:
        end_target = min(start + max_samples, total)
        if end_target >= total:
            segments.append((start, total))
            break

        window = y[start:end_target]
        frame = 512
        hop = 256
        frames = librosa.util.frame(window, frame_length=frame, hop_length=hop)
        rms = np.sqrt(np.mean(frames**2, axis=0) + 1e-12)
        db = 20 * np.log10(rms + 1e-12)

        search_from = max(min_samples, int(len(db) * 0.5))
        silence_idx = np.where(db[search_from:] < silence_db)[0]

        if len(silence_idx):
            cut = start + (search_from + silence_idx[0]) * hop
        else:
            cut = end_target

        segments.append((start, cut))
        start = cut

    return segments


def main() -> None:
    parser = argparse.ArgumentParser(description="Split long audio into ASR-sized segments.")
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-sec", type=float, default=25.0)
    parser.add_argument("--min-sec", type=float, default=3.0)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("reports/segments_manifest.jsonl"),
    )
    args = parser.parse_args()

    cfg = load_config()["audio"]
    sr = cfg["sample_rate"]
    files = [
        p
        for p in sorted(args.input_dir.iterdir())
        if p.is_file() and p.suffix.lower() == ".wav" and not is_segment_clip(p)
    ]
    if not files:
        files = [
            f for f in find_audio_files(args.input_dir)
            if f.suffix.lower() == ".wav" and not is_segment_clip(f)
        ]
    manifest = []

    for src in tqdm(files, desc="Splitting"):
        y, file_sr = load_audio(src, sr=sr, mono=True)
        ranges = detect_split_points(y, sr, args.max_sec, args.min_sec)

        for i, (s, e) in enumerate(ranges):
            chunk = y[s:e]
            if len(chunk) < int(cfg["min_duration_sec"] * sr):
                continue

            rel_stem = slugify(src.stem)
            out_name = f"{rel_stem}_seg{i:04d}.wav"
            out_path = args.output / out_name
            out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_path), chunk, sr, subtype="PCM_16")

            manifest.append({
                "file_name": out_name,
                "source_file": str(src),
                "segment_index": i,
                "duration_sec": round(len(chunk) / sr, 3),
                "text": "",  # fill in during transcript alignment
            })

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("w", encoding="utf-8") as f:
        for row in manifest:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    total_sec = sum(m["duration_sec"] for m in manifest)
    print(f"\nCreated {len(manifest)} segments ({total_sec / 3600:.2f} hours)")
    print(f"Output:   {args.output}")
    print(f"Manifest: {args.manifest}")
    print("\nNext: add transcripts to manifest, then run prepare_hf_dataset.py")


if __name__ == "__main__":
    main()
