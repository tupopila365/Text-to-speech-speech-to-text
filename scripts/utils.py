"""Shared utilities for Namibian AI Languages Phase 1 pipeline."""

from __future__ import annotations

import io
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "languages.yaml"

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm", ".aac"}


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def slugify(text: str, max_len: int = 80) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    text = re.sub(r"[\s_-]+", "-", text)
    return text[:max_len].strip("-") or "clip"


def find_audio_files(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def get_ffmpeg_exe() -> str:
    """Return ffmpeg binary path (bundled via imageio-ffmpeg, or system PATH)."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def load_audio(path: Path, sr: int | None = None, mono: bool = True) -> tuple[np.ndarray, int]:
    """Load audio via librosa, falling back to ffmpeg for webm and other formats."""
    import librosa

    try:
        y, native_sr = librosa.load(str(path), sr=sr, mono=mono)
        if y.size == 0:
            raise ValueError("Empty audio")
        return y, native_sr
    except Exception:
        pass

    target_sr = sr or 16000
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-f",
        "wav",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(target_sr),
    ]
    if mono:
        cmd.extend(["-ac", "1"])
    cmd.append("pipe:1")

    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(err or f"ffmpeg failed to decode {path.name}")

    y, native_sr = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=False)
    if y.size == 0:
        raise ValueError("Empty audio")
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    return y, native_sr


def probe_audio(path: Path) -> dict[str, Any]:
    """Return duration/sample-rate metadata, using ffmpeg when soundfile cannot read the file."""
    try:
        info = sf.info(str(path))
        return {
            "path": str(path),
            "duration_sec": info.duration,
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "format": info.format,
        }
    except Exception:
        try:
            y, sr = load_audio(path, sr=None, mono=True)
            return {
                "path": str(path),
                "duration_sec": len(y) / sr,
                "sample_rate": sr,
                "channels": 1,
                "format": path.suffix.lstrip(".").upper(),
            }
        except Exception as exc:
            return {"path": str(path), "error": str(exc)}


LANGUAGE_MARKERS: dict[str, str] = {
    "oshiwambo": "Oshiwambo:",
    "silozi": "Silozi:",
    "thimbukushu": "Thimbukushu:",
}


def extract_language_text(txt_path: Path, language: str) -> str:
    """Pull target-language lines from a bilingual sidecar .txt file."""
    marker = LANGUAGE_MARKERS.get(language)
    if not marker:
        return ""

    content = txt_path.read_text(encoding="utf-8-sig", errors="replace")
    idx = content.find(marker)
    if idx == -1:
        return ""

    after = content[idx + len(marker) :]
    stop_headers = {"English:"} | {m for m in LANGUAGE_MARKERS.values() if m != marker}
    lines: list[str] = []
    for line in after.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped in stop_headers:
            break
        lines.append(stripped)

    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def assign_text_to_segments(full_text: str, segments: list[tuple[str, float]]) -> dict[str, str]:
    """Split full transcript across segments proportionally by duration."""
    if not full_text.strip() or not segments:
        return {}

    words = full_text.split()
    if not words:
        return {}

    total_dur = sum(d for _, d in segments)
    if total_dur <= 0:
        return {}

    mapping: dict[str, str] = {}
    word_idx = 0
    for i, (name, dur) in enumerate(segments):
        if i == len(segments) - 1:
            chunk = words[word_idx:]
        else:
            n_words = max(1, round(len(words) * dur / total_dur))
            chunk = words[word_idx : word_idx + n_words]
            word_idx += n_words
        mapping[name] = " ".join(chunk).strip()

    return mapping


def is_segment_clip(wav_path: Path) -> bool:
    """True for clips inside a segments/ folder or with _segNNNN in the name."""
    if "segments" in wav_path.parts:
        return True
    return bool(re.search(r"_seg\d+$", wav_path.stem))


def has_segment_siblings(wav_path: Path) -> bool:
    """True when this file is an unsplit parent and a segments/ folder exists."""
    segments_dir = wav_path.parent / "segments"
    if not segments_dir.is_dir():
        return False
    prefix = wav_path.stem + "_seg"
    return any(p.name.startswith(prefix) for p in segments_dir.glob("*.wav"))


def read_reject_list(path: Path) -> set[str]:
    """Load rejected clip basenames from a quality-check report list."""
    if not path.exists():
        return set()
    names: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            names.add(Path(line).name)
    return names
