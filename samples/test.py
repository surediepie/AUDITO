"""
Audito model check.

Usage (from the same folder and Python environment as app.py):
    python test_model.py clip1.wav clip2.mp3 my_voice.m4a

For every file it prints the model's raw class scores (whole clip and per 5-second window),
so you can see exactly what the model thinks, independent of the app's verdict logic.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from transformers import pipeline

MODEL_ID = os.getenv("AUDITO_MODEL_ID", "MelodyMachine/Deepfake-audio-detection-V2")
SR = 16000
WINDOW = 5 * SR

print(f"Loading {MODEL_ID} ...")
clf = pipeline("audio-classification", model=MODEL_ID, device=-1)
print("Model class names (id2label):", clf.model.config.id2label)
print()


def load_16k_mono(path):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "x.wav"
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error",
               "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(out)]
        subprocess.run(cmd, check=True)
        audio, _ = sf.read(str(out), dtype="float32")
    return audio


def show(preds):
    return "  ".join(f"{p['label']}={p['score'] * 100:5.1f}%" for p in sorted(preds, key=lambda p: p["label"]))


if len(sys.argv) < 2:
    print("Give at least one audio file, e.g.: python test_model.py sample.wav my_voice.m4a")
    sys.exit(1)

for name in sys.argv[1:]:
    print("=" * 72)
    print(name)
    try:
        audio = load_16k_mono(name)
    except Exception as exc:  # noqa: BLE001
        print("  could not read file:", exc)
        continue
    print(f"  length: {len(audio) / SR:.2f} s   loudness (RMS): {np.sqrt(np.mean(audio ** 2)):.4f}")
    print("  WHOLE CLIP :", show(clf({"raw": audio, "sampling_rate": SR}, top_k=None)))
    if len(audio) > WINDOW * 1.25:
        starts = list(range(0, len(audio) - WINDOW + 1, WINDOW // 2))
        if starts[-1] + WINDOW < len(audio):
            starts.append(len(audio) - WINDOW)
        for s in starts:
            chunk = audio[s:s + WINDOW]
            print(f"  {s / SR:5.1f}-{(s + WINDOW) / SR:5.1f}s :", show(clf({"raw": chunk, "sampling_rate": SR}, top_k=None)))
    print()