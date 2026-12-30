"""Audio I/O: pull a mono track out of any video/audio file with ffmpeg."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


def load_audio(path: str, fs: int = 8000, t0: float | None = None,
               t1: float | None = None) -> tuple[np.ndarray, int]:
    """Decode `path` (video or audio) to mono float32 at sample rate `fs`.

    8 kHz is plenty for propeller tones (fundamentals ~50-300 Hz, useful
    harmonics below ~2 kHz) and keeps the STFT cheap. Raise it for jets.
    ffmpeg does no filtering here beyond downmix + resample: avoid any
    high-pass, it removes exactly the low tones we need.
    """
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH")
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "a.wav")
        cmd = ["ffmpeg", "-v", "error", "-y"]
        if t0 is not None:
            cmd += ["-ss", f"{t0}"]
        cmd += ["-i", path]
        if t1 is not None:
            dur = t1 - (t0 or 0.0)
            cmd += ["-t", f"{dur}"]
        cmd += ["-vn", "-ac", "1", "-ar", str(fs), "-c:a", "pcm_f32le", out]
        subprocess.run(cmd, check=True)
        sr, x = wavfile.read(out)
    x = x.astype(np.float32)
    if sr != fs:  # should not happen, but be safe
        x = resample_poly(x, fs, sr).astype(np.float32)
    return x, fs


def save_wav(path: str, x: np.ndarray, fs: int) -> None:
    x = np.asarray(x, dtype=np.float32)
    peak = np.max(np.abs(x)) or 1.0
    wavfile.write(path, fs, (x / peak * 0.9).astype(np.float32))


def duration(path: str) -> float:
    """Media duration in seconds (ffprobe)."""
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", path],
                         check=True, capture_output=True, text=True).stdout
    return float(out.strip())
