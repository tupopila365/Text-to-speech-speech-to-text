#!/usr/bin/env python3
"""
Normalize audio to 16 kHz mono WAV (Whisper / Piper standard).

Example:
  python scripts/normalize_audio.py data/raw/oshiwambo data/processed/oshiwambo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm

from utils import find_audio_files, load_audio, load_config, slugify


def normalize_clip(
    src: Path,
    dst: Path,
    sample_rate: int = 16000,
    peak_db: float = -1.0,
) -> dict:
    """Load, mono-mix, peak-normalize, resample, save WAV."""
    y, sr = load_audio(src, sr=None, mono=True)

    if y.size == 0:
        raise ValueError("Empty audio")

    y_trimmed, _ = librosa.effects.trim(y, top_db=35)
    if y_trimmed.size > 0:
        y = y_trimmed

    peak = np.max(np.abs(y))
    if peak > 0:
        target_peak = 10 ** (peak_db / 20)
        y = y * (target_peak / peak)

    if sr != sample_rate:
        y = librosa.resample(y, orig_sr=sr, target_sr=sample_rate)

    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), y, sample_rate, subtype="PCM_16")

    return {
        "source": str(src),
        "output": str(dst),
        "duration_sec": round(len(y) / sample_rate, 3),
        "sample_rate": sample_rate,
        "channels": 1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize audio to 16 kHz mono WAV.")
    parser.add_argument("input_dir", type=Path, help="Source folder with raw audio")
    parser.add_argument("output_dir", type=Path, help="Destination for normalized WAV files")
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/normalize_log.jsonl"),
        help="Log file for processed clips",
    )
    args = parser.parse_args()

    cfg = load_config()["audio"]
    sample_rate = cfg["sample_rate"]

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    files = find_audio_files(input_dir)

    if not files:
        raise SystemExit(f"No audio files in {input_dir}")

    log = []
    failed = []

    for src in tqdm(files, desc="Normalizing"):
        rel = src.relative_to(input_dir)
        stem = slugify(rel.stem)
        dst = output_dir / rel.parent / f"{stem}.wav"

        try:
            entry = normalize_clip(src, dst, sample_rate=sample_rate)
            entry["status"] = "ok"
            log.append(entry)
        except Exception as exc:
            failed.append({"source": str(src), "error": str(exc)})

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", encoding="utf-8") as f:
        for row in log:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    total_sec = sum(r["duration_sec"] for r in log)
    print(f"\nProcessed: {len(log)} files ({total_sec / 3600:.2f} hours)")
    print(f"Failed:    {len(failed)}")
    print(f"Output:    {output_dir}")
    print(f"Log:       {args.report}")

    if failed:
        fail_path = args.report.with_name("normalize_failures.json")
        fail_path.write_text(json.dumps(failed, indent=2), encoding="utf-8")
        print(f"Failures:  {fail_path}")


if __name__ == "__main__":
    main()
