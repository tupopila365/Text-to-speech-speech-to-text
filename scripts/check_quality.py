#!/usr/bin/env python3
"""
Quality-check normalized audio: silence ratio, clipping, approximate SNR.
Flags clips that fail thresholds in config/languages.yaml.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
from tqdm import tqdm

from utils import find_audio_files, has_segment_siblings, load_audio, load_config


def frame_rms(y: np.ndarray, frame_length: int, hop: int) -> np.ndarray:
    frames = librosa.util.frame(y, frame_length=frame_length, hop_length=hop)
    return np.sqrt(np.mean(frames**2, axis=0) + 1e-12)


def estimate_snr_db(y: np.ndarray, sr: int) -> float:
    """Rough SNR: compare loudest 10% frames vs quietest 10%."""
    rms = frame_rms(y, frame_length=2048, hop=512)
    if len(rms) < 10:
        return 0.0
    sorted_rms = np.sort(rms)
    n = max(1, len(sorted_rms) // 10)
    signal = np.mean(sorted_rms[-n:] ** 2)
    noise = np.mean(sorted_rms[:n] ** 2) + 1e-12
    return float(10 * np.log10(signal / noise))


def silence_ratio(y: np.ndarray, threshold_db: float = -40.0) -> float:
    rms = frame_rms(y, frame_length=2048, hop=512)
    db = 20 * np.log10(rms + 1e-12)
    return float(np.mean(db < threshold_db))


def check_file(path: Path, cfg: dict) -> dict:
    y, sr = load_audio(path, sr=cfg["sample_rate"], mono=True)
    duration = len(y) / sr
    clip_pct = float(np.mean(np.abs(y) >= 0.99) * 100)
    sil = silence_ratio(y)
    snr = estimate_snr_db(y, sr)

    issues = []
    if duration < cfg["min_duration_sec"]:
        issues.append("too_short")
    if duration > cfg.get("max_duration_sec", 30) * 3:
        issues.append("very_long")
    if sil > cfg["max_silence_ratio"]:
        issues.append("too_much_silence")
    if snr < cfg["min_snr_db"]:
        issues.append("low_snr")
    if clip_pct > 0.5:
        issues.append("clipping")

    return {
        "file": str(path),
        "duration_sec": round(duration, 2),
        "silence_ratio": round(sil, 3),
        "snr_db": round(snr, 1),
        "clipping_pct": round(clip_pct, 2),
        "pass": len(issues) == 0,
        "issues": issues,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check audio quality against Phase 1 thresholds.")
    parser.add_argument("input_dir", type=Path, help="Folder with normalized WAV files")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Save detailed report as JSON (default: reports/quality_<folder>.json)",
    )
    parser.add_argument(
        "--reject-list",
        type=Path,
        default=None,
        help="List of files that failed quality checks",
    )
    parser.add_argument(
        "--include-parents",
        action="store_true",
        help="Also check unsplit parent WAVs (default: skip when segments/ exists)",
    )
    args = parser.parse_args()

    cfg = load_config()["audio"]
    input_dir = args.input_dir.resolve()
    lang_tag = input_dir.name
    output_path = args.output or Path(f"reports/quality_{lang_tag}.json")
    reject_path = args.reject_list or Path(f"reports/rejected_{lang_tag}.txt")

    files = find_audio_files(input_dir)
    if not args.include_parents:
        files = [f for f in files if not has_segment_siblings(f)]

    results = [check_file(f, cfg) for f in tqdm(files, desc="Checking")]
    passed = [r for r in results if r["pass"]]
    failed = [r for r in results if not r["pass"]]

    summary = {
        "total": len(results),
        "passed": len(passed),
        "failed": len(failed),
        "pass_rate_pct": round(len(passed) / max(len(results), 1) * 100, 1),
        "thresholds": cfg,
        "results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    reject_path.write_text("\n".join(r["file"] for r in failed), encoding="utf-8")

    print("\n=== Quality Report ===")
    print(f"Checked:  {len(results)}")
    print(f"Passed:   {len(passed)} ({summary['pass_rate_pct']}%)")
    print(f"Failed:   {len(failed)}")
    print(f"Report:   {output_path}")
    print(f"Rejected: {reject_path}")

    if failed:
        issue_counts: dict[str, int] = {}
        for r in failed:
            for issue in r["issues"]:
                issue_counts[issue] = issue_counts.get(issue, 0) + 1
        print("\nTop issues:")
        for issue, count in sorted(issue_counts.items(), key=lambda x: -x[1]):
            print(f"  {issue}: {count}")


if __name__ == "__main__":
    main()
