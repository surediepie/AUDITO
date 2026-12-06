"""
AUDITO - AI voice-deepfake screening for citizen safety.

Pipeline
  upload / microphone
    -> FFmpeg decode (native + 16 kHz mono)
    -> SHA-256 of the original file
    -> sliding-window inference with one or more pretrained audio classifiers
    -> separate, informational signal indicators (never used to inflate the score)
    -> verdict (Likely AI-generated / Likely genuine / Inconclusive)
    -> result card, waveform + spectrogram + per-window plot, PDF report

Scores are model outputs, not calibrated probabilities, and Audito is a screening aid,
not legal or forensic proof.
"""

import hashlib
import html
import inspect
import os
import re
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

# --- Defensive patch for gradio_client schema parsing on boolean properties ---
import gradio_client.utils as client_utils

_orig_json_schema_to_python_type = client_utils._json_schema_to_python_type
_orig_get_type = client_utils.get_type


def _patched_json_schema_to_python_type(schema, defs):
    if isinstance(schema, bool) or not isinstance(schema, dict):
        return "Any"
    return _orig_json_schema_to_python_type(schema, defs)


def _patched_get_type(schema):
    if isinstance(schema, bool) or not isinstance(schema, dict):
        return "Any"
    return _orig_get_type(schema)


client_utils._json_schema_to_python_type = _patched_json_schema_to_python_type
client_utils.get_type = _patched_get_type
# -------------------------------------------------------------------------------

import gradio as gr
import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from transformers import pipeline  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_ID = os.getenv("AUDITO_MODEL_ID", "garystafford/wav2vec2-deepfake-voice-detector")
# Optional: comma-separated extra audio-classification models (with fake/real style labels).
# Their scores are averaged with the primary model, which usually improves robustness.
EXTRA_MODEL_IDS = [m.strip() for m in os.getenv("AUDITO_EXTRA_MODELS", "").split(",") if m.strip()]

LINKEDIN_URL = os.getenv("AUDITO_LINKEDIN_URL", "https://www.linkedin.com/in/priyam-kumar-7b674b2b4/").strip()
GITHUB_URL = os.getenv("AUDITO_GITHUB_URL", "https://github.com/surediepie").strip()

MAX_BYTES = int(os.getenv("AUDITO_MAX_BYTES", str(15 * 1024 * 1024)))
MAX_SECONDS = int(os.getenv("AUDITO_MAX_SECONDS", "30"))
MIN_SECONDS = float(os.getenv("AUDITO_MIN_SECONDS", "1.0"))
PORT = int(os.getenv("PORT", "7860"))

SR = 16000
WINDOW_SEC = float(os.getenv("AUDITO_WINDOW_SEC", "5.0"))
MAX_WINDOWS = int(os.getenv("AUDITO_MAX_WINDOWS", "12"))

# Decision thresholds on the model's "AI-generated" score (tune on your own test clips).
T_FAKE = float(os.getenv("AUDITO_T_FAKE", "0.75"))   # at/above -> candidate "Likely AI-generated"
T_REAL = float(os.getenv("AUDITO_T_REAL", "0.25"))   # at/below -> candidate "Likely genuine"
MIN_AGREEMENT_FAKE = 0.60   # share of windows that must score > 0.5 for an AI verdict
MAX_AGREEMENT_REAL = 0.25   # share of windows allowed to score > 0.5 for a genuine verdict

REPORT_DIR = Path(tempfile.gettempdir()) / "audito-reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

LOSSY_EXTS = {".mp3", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".amr", ".wma"}

cpu_threads = min(4, os.cpu_count() or 4)
torch.set_num_threads(cpu_threads)

# ---------------------------------------------------------------------------
# Model loading and label resolution
# ---------------------------------------------------------------------------
FAKE_TOKENS = {"fake", "spoof", "spoofed", "synthetic", "deepfake", "ai", "generated", "artificial", "tts"}
REAL_TOKENS = {"real", "bonafide", "genuine", "human", "authentic", "bona", "natural"}


def resolve_labels(id2label):
    """Map a model's raw class names to 'fake' and 'real' groups by word, not substring."""
    fake, real = set(), set()
    for raw in (id2label or {}).values():
        tokens = set(re.split(r"[^a-z0-9]+", str(raw).lower())) - {""}
        if tokens & FAKE_TOKENS:
            fake.add(str(raw))
        elif tokens & REAL_TOKENS:
            real.add(str(raw))
    return fake, real


def load_detector(model_id, required):
    print(f"[AUDITO] Loading classifier ({model_id})...", flush=True)
    try:
        pipe = pipeline("audio-classification", model=model_id, device=-1)
    except Exception as exc:  # noqa: BLE001
        if required:
            raise
        print(f"[AUDITO] Skipping extra model {model_id}: {exc}", flush=True)
        return None
    id2label = getattr(getattr(pipe, "model", None), "config", None)
    id2label = getattr(id2label, "id2label", {}) or {}
    fake, real = resolve_labels(id2label)
    print(f"[AUDITO] {model_id} labels={list(id2label.values())} -> fake={sorted(fake)} real={sorted(real)}", flush=True)
    if not fake and not real:
        print(f"[AUDITO] WARNING: could not interpret labels of {model_id}; it will be ignored.", flush=True)
        return None
    try:  # warm-up so the first user request is fast
        rng = np.random.default_rng(0)
        pipe({"raw": (rng.standard_normal(SR) * 0.01).astype(np.float32), "sampling_rate": SR}, top_k=None)
    except Exception:  # noqa: BLE001
        pass
    return {"id": model_id, "pipe": pipe, "fake": fake, "real": real}


DETECTORS = []
_primary = load_detector(MODEL_ID, required=True)
if _primary:
    DETECTORS.append(_primary)
for _mid in EXTRA_MODEL_IDS:
    _d = load_detector(_mid, required=False)
    if _d:
        DETECTORS.append(_d)
print(f"[AUDITO] Engine ready with {len(DETECTORS)} usable model(s).", flush=True)


def fake_probability(detector, chunk):
    """Model score for 'AI-generated' on one audio chunk, derived from the verified label mapping."""
    preds = detector["pipe"]({"raw": chunk, "sampling_rate": SR}, top_k=None)
    scores = {str(p.get("label", "")): float(p.get("score", 0.0)) for p in preds}
    if detector["fake"]:
        return float(min(1.0, sum(scores.get(lbl, 0.0) for lbl in detector["fake"])))
    return float(max(0.0, 1.0 - sum(scores.get(lbl, 0.0) for lbl in detector["real"])))


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------
def ffmpeg_executable():
    return imageio_ffmpeg.get_ffmpeg_exe()


def decode_to_pcm(input_path, output_path, sample_rate=None, channels=1, codec="pcm_s16le", max_seconds=None):
    """Decode any input audio to a PCM WAV, optionally resampling and capping the length."""
    command = [ffmpeg_executable(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(input_path), "-vn"]
    if max_seconds is not None:
        command += ["-t", str(max_seconds)]
    if channels is not None:
        command += ["-ac", str(channels)]
    if sample_rate is not None:
        command += ["-ar", str(sample_rate)]
    command += ["-c:a", codec, str(output_path)]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=45)
    except subprocess.TimeoutExpired as exc:
        raise gr.Error("Audio processing timed out.") from exc
    if completed.returncode != 0 or not Path(output_path).exists():
        raise gr.Error("Could not decode this audio file. Try WAV, MP3, M4A or OGG.")
    return str(output_path)


def mp3_to_wav(mp3_file):
    if not mp3_file:
        raise gr.Error("Select an MP3 file first.")
    source = Path(mp3_file)
    if not source.exists() or not source.is_file():
        raise gr.Error("File not found.")
    if source.stat().st_size > MAX_BYTES:
        raise gr.Error(f"File exceeds {MAX_BYTES // (1024 * 1024)} MB limit.")
    destination = Path(tempfile.gettempdir()) / f"audito-export-{time.time_ns()}.wav"
    return decode_to_pcm(source, destination, sample_rate=None, channels=1)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def frames_view(x, frame, hop):
    return np.lib.stride_tricks.sliding_window_view(x, frame)[::hop]


# ---------------------------------------------------------------------------
# Signal indicators (informational only - they never change the model score)
# ---------------------------------------------------------------------------
def pitch_stats(a16):
    """Autocorrelation pitch tracker. Returns (voiced_frames, median_f0, std_semitones) or None."""
    frame_len, hop = 640, 160
    if len(a16) < frame_len * 10:
        return None
    fr = frames_view(a16, frame_len, hop).astype(np.float32)
    energy = np.mean(fr ** 2, axis=1)
    fr = fr[energy > np.percentile(energy, 95) * 1e-3]  # frames within 30 dB of the loudest
    if len(fr) < 50:
        return None
    fr = fr - fr.mean(axis=1, keepdims=True)
    spec = np.fft.rfft(fr * np.hanning(frame_len), n=2048, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, axis=1)[:, :260]
    ac0 = ac[:, 0] + 1e-12
    lo, hi = 40, 228  # ~70-400 Hz at 16 kHz
    idx = ac[:, lo:hi].argmax(axis=1) + lo
    rows = np.arange(len(ac))
    voiced = (ac[rows, idx] / ac0) > 0.5
    if voiced.sum() < 50:
        return None
    ac_v, ii = ac[voiced], idx[voiced]
    rr = np.arange(len(ii))
    ym, y0, yp = ac_v[rr, ii - 1], ac_v[rr, ii], ac_v[rr, ii + 1]
    denom = ym - 2 * y0 + yp
    delta = np.where(np.abs(denom) > 1e-12, 0.5 * (ym - yp) / denom, 0.0)
    f0 = SR / (ii + np.clip(delta, -1, 1))
    st = 12 * np.log2(f0 / np.median(f0))
    return int(voiced.sum()), float(np.median(f0)), float(np.std(st))


def analyze_signal(audio_native, sr_native, audio_16k, ext, duration):
    """Compute reliability notes and informational indicators. Never raises."""
    notes, indicators, metrics = [], [], {}
    lossy = ext in LOSSY_EXTS
    try:
        frame, hop = 400, 160
        if len(audio_16k) > frame * 5:
            fr = frames_view(audio_16k, frame, hop)
            rms = np.sqrt(np.mean(np.square(fr), axis=1, dtype=np.float64))
            e_db = 20 * np.log10(rms + 1e-10)
            speech_db, floor_db = float(np.percentile(e_db, 95)), float(np.percentile(e_db, 10))
            metrics["speech_ratio"] = float(np.mean(e_db > speech_db - 35))
            metrics["noise_floor_db"] = floor_db
            metrics["snr_est"] = speech_db - floor_db
            metrics["digital_silence"] = float(np.mean(rms < 1e-4))
            if metrics["speech_ratio"] < 0.30:
                notes.append(f"Only about {metrics['speech_ratio'] * 100:.0f}% of the clip contains clear speech, so the result may be less reliable.")
            if metrics["snr_est"] < 15:
                notes.append("Few quiet pauses or high background noise; noisy audio can confuse detectors.")
            if metrics["digital_silence"] > 0.05:
                indicators.append({
                    "level": "notice",
                    "title": f"Exact digital silence in about {metrics['digital_silence'] * 100:.0f}% of the clip",
                    "detail": "Generated audio often has perfectly silent gaps, but noise-gated or edited real recordings do too.",
                })
        peak_clip = float(np.mean(np.abs(audio_native) >= 0.999))
        if peak_clip > 0.001:
            notes.append("Audio clipping detected; distortion can reduce accuracy.")
        overall_db = 20 * np.log10(float(np.sqrt(np.mean(np.square(audio_16k), dtype=np.float64))) + 1e-10)
        if overall_db < -45:
            notes.append("The recording is very quiet; results may be less reliable.")
    except Exception:  # noqa: BLE001
        pass

    try:
        n_fft = 2048
        nyq = sr_native / 2.0
        if len(audio_native) >= n_fft * 4 and sr_native >= 8000:
            sw = frames_view(audio_native, n_fft, n_fft // 2)
            en = np.mean(np.square(sw), axis=1)
            sel = sw[en > np.percentile(en, 50)][:600]
            power = np.mean(np.abs(np.fft.rfft(sel * np.hanning(n_fft), axis=1)) ** 2, axis=0)
            psd = np.convolve(10 * np.log10(power + 1e-20), np.ones(5) / 5, mode="same")
            freqs = np.fft.rfftfreq(n_fft, 1.0 / sr_native)
            ref = float(np.median(psd[(freqs >= 1000) & (freqs <= 3500)]))
            above = np.where(psd > ref - 55)[0]
            bandwidth = float(freqs[above.max()]) if len(above) else 0.0
            metrics["bandwidth_hz"] = bandwidth
            if sr_native <= 16000:
                notes.append("The original audio is 16 kHz or lower, so high-frequency artifacts cannot be examined.")
            elif bandwidth < 5500:
                notes.append("Narrow-band audio (phone-call quality). Detectors are generally less reliable on telephony audio.")
            if 2000 < bandwidth < nyq - 1500:
                lo_band = psd[(freqs >= bandwidth - 1500) & (freqs < bandwidth - 300)]
                hi_band = psd[(freqs > bandwidth + 300) & (freqs <= min(bandwidth + 1500, nyq))]
                if len(lo_band) and len(hi_band):
                    cliff = float(np.mean(lo_band) - np.mean(hi_band))
                    if cliff >= 35:
                        indicators.append({
                            "level": "info" if lossy else "notice",
                            "title": f"Sharp spectral cutoff near {bandwidth / 1000:.1f} kHz (drop of about {cliff:.0f} dB)",
                            "detail": "Brick-wall cutoffs appear in some synthesized speech, but also in MP3, phone, streaming and chat-app audio.",
                        })
    except Exception:  # noqa: BLE001
        pass

    try:
        ps = pitch_stats(audio_16k)
        if ps:
            voiced, f0_med, std_st = ps
            metrics["pitch_std_st"], metrics["pitch_voiced"] = std_st, voiced
            if voiced >= 100 and std_st < 0.9:
                indicators.append({
                    "level": "notice",
                    "title": f"Very steady pitch (variation of about {std_st:.1f} semitones)",
                    "detail": "Natural speech usually varies more, but monotone reading and some TTS voices both look like this.",
                })
    except Exception:  # noqa: BLE001
        pass

    if duration < 3.0:
        notes.append("Short clip: longer recordings (5-30 seconds of speech) give more reliable results.")
    if lossy:
        notes.append(f"Compressed format ({ext.lstrip('.').upper()}): compression can hide or mimic the traces detectors look for.")
    return {"notes": notes, "indicators": indicators, "metrics": metrics}


# ---------------------------------------------------------------------------
# Windowed neural inference
# ---------------------------------------------------------------------------
def window_layout(n_samples):
    win = int(WINDOW_SEC * SR)
    if n_samples <= int(win * 1.25):
        return [(0, n_samples)]
    hop = win // 2
    starts = list(range(0, n_samples - win + 1, hop))
    if starts[-1] + win < n_samples:
        starts.append(n_samples - win)
    if len(starts) > MAX_WINDOWS:
        starts = sorted(set(np.linspace(0, n_samples - win, MAX_WINDOWS).astype(int).tolist()))
    return [(s, s + win) for s in starts]


def score_windows(audio_16k):
    layout = window_layout(len(audio_16k))
    windows = []
    for start, end in layout:
        chunk = np.ascontiguousarray(audio_16k[start:end], dtype=np.float32)
        per_model = {}
        with torch.inference_mode():
            for det in DETECTORS:
                try:
                    per_model[det["id"]] = fake_probability(det, chunk)
                except Exception:  # noqa: BLE001
                    continue
        rms = float(np.sqrt(np.mean(np.square(chunk), dtype=np.float64))) if len(chunk) else 0.0
        score = float(np.mean(list(per_model.values()))) if per_model else None
        windows.append({
            "start": start / SR, "end": end / SR, "score": score,
            "per_model": per_model, "usable": rms >= 0.003,
        })
    return windows


def decide(windows, notices):
    scored = [w for w in windows if w["score"] is not None]
    if not scored:
        return {
            "status": "INCONCLUSIVE", "label": "Inconclusive", "tag": "REVIEW",
            "headline": "The model output could not be interpreted",
            "explanation": "Audito could not map the model's classes to 'AI-generated' or 'genuine', so no verdict is given.",
            "mean": None, "agreement": None, "max": None, "used": 0,
        }
    pool = [w for w in scored if w["usable"]] or scored
    probs = np.array([w["score"] for w in pool])
    mean_p, agreement, max_p = float(probs.mean()), float(np.mean(probs > 0.5)), float(probs.max())
    base = {"mean": mean_p, "agreement": agreement, "max": max_p, "used": len(pool)}
    if mean_p >= T_FAKE and agreement >= MIN_AGREEMENT_FAKE:
        return {**base, "status": "AI", "label": "Likely AI-generated", "tag": "FLAGGED",
                "headline": "The model finds strong signs of AI-generated speech",
                "explanation": "Most parts of the recording scored high for patterns the model associates with synthetic voices. This is a screening result and can be wrong."}
    if mean_p <= T_REAL and agreement <= MAX_AGREEMENT_REAL:
        if notices >= 2:
            return {**base, "status": "INCONCLUSIVE", "label": "Inconclusive", "tag": "REVIEW",
                    "headline": "The model leans genuine, but several signal indicators deserve a look",
                    "explanation": "The model score is low, yet multiple independent signal indicators were raised. Treat this recording with caution and verify its source."}
        return {**base, "status": "GENUINE", "label": "Likely genuine", "tag": "NO STRONG SIGNS",
                "headline": "No strong signs of AI-generated speech found",
                "explanation": "The model did not find strong signs of synthetic speech. This does not prove the recording is authentic or unedited."}
    return {**base, "status": "INCONCLUSIVE", "label": "Inconclusive", "tag": "REVIEW",
            "headline": "The evidence is mixed",
            "explanation": "The model score sits between the decision thresholds or different parts of the clip disagree. Try a longer or cleaner recording, and verify the source another way."}


# ---------------------------------------------------------------------------
# Visuals
# ---------------------------------------------------------------------------
BG, SURFACE, MUTED, TEXT, ACCENT = "#171b19", "#202622", "#a6afa4", "#edf0e9", "#a8c5a0"
GREEN, AMBER, RED = "#34d399", "#fbbf24", "#f87171"


def score_color(p):
    if p is None:
        return MUTED
    return GREEN if p <= T_REAL else (RED if p >= T_FAKE else AMBER)


def make_figure(a16, windows, duration, out_path):
    fig = Figure(figsize=(10, 6.4), dpi=110, facecolor=BG)
    gs = fig.add_gridspec(3, 1, height_ratios=[2, 2.3, 1.6], hspace=0.55, left=0.08, right=0.98, top=0.95, bottom=0.09)
    axes = [fig.add_subplot(gs[i]) for i in range(3)]
    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.tick_params(colors=MUTED, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color((1, 1, 1, 0.12))
        ax.set_xlim(0, duration)

    n = len(a16)
    step = max(1, n // 1500)
    m = (n // step) * step
    seg = a16[:m].reshape(-1, step)
    t = np.arange(seg.shape[0]) * step / SR
    axes[0].fill_between(t, seg.min(axis=1), seg.max(axis=1), color=ACCENT, linewidth=0)
    axes[0].set_title("Waveform", color=TEXT, fontsize=9, loc="left")
    axes[0].set_ylim(-1.0, 1.0)

    try:
        nf, hop = 512, 128
        spec = np.abs(np.fft.rfft(frames_view(a16, nf, hop) * np.hanning(nf), axis=1)).T
        db = 20 * np.log10(spec + 1e-8)
        vmax = float(db.max())
        axes[1].imshow(db, origin="lower", aspect="auto", extent=[0, n / SR, 0, SR / 2000.0],
                       cmap="magma", vmin=vmax - 80, vmax=vmax)
        axes[1].set_ylabel("kHz", color=MUTED, fontsize=8)
    except Exception:  # noqa: BLE001
        pass
    axes[1].set_title("Spectrogram", color=TEXT, fontsize=9, loc="left")

    ax = axes[2]
    ax.axhspan(0, T_REAL, color=GREEN, alpha=0.10, linewidth=0)
    ax.axhspan(T_FAKE, 1, color=RED, alpha=0.10, linewidth=0)
    ax.axhline(0.5, color=(1, 1, 1, 0.15), linewidth=0.8)
    for w in windows:
        if w["score"] is None:
            continue
        color = score_color(w["score"])
        ax.hlines(w["score"], w["start"], w["end"], colors=color, linewidth=3, alpha=1.0 if w["usable"] else 0.35)
    ax.set_ylim(0, 1)
    ax.set_ylabel("AI score", color=MUTED, fontsize=8)
    ax.set_xlabel("Seconds", color=MUTED, fontsize=8)
    ax.set_title("Model score per analysis window (green = genuine side, red = AI side)", color=TEXT, fontsize=9, loc="left")
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    return str(out_path)


# ---------------------------------------------------------------------------
# HTML rendering
# ---------------------------------------------------------------------------
def esc(value):
    return html.escape(str(value), quote=True)


def status_palette(status):
    if status == "AI":
        return {"bg": "rgba(239,68,68,.12)", "border": "#dc2626", "fg": RED, "bar": "#ef4444"}
    if status == "GENUINE":
        return {"bg": "rgba(16,185,129,.12)", "border": "#059669", "fg": GREEN, "bar": "#10b981"}
    return {"bg": "rgba(245,158,11,.12)", "border": "#d97706", "fg": AMBER, "bar": "#f59e0b"}


def render_card(res):
    pal = status_palette(res["status"])
    v = res["verdict"]
    mean_p = v["mean"]
    pct_txt = f"{mean_p * 100:.1f}" if mean_p is not None else "&mdash;"
    marker_left = f"{(mean_p or 0) * 100:.1f}%"
    agree_txt = "&mdash;"
    if v["agreement"] is not None:
        used = v["used"]
        agree_txt = f"{round(v['agreement'] * used)}/{used} windows"

    strip = "".join(
        f"<div class='win' title='{w['start']:.1f}-{w['end']:.1f}s: "
        f"{'n/a' if w['score'] is None else format(w['score'] * 100, '.0f') + '%'}' "
        f"style='height:{6 + (w['score'] or 0) * 30:.0f}px;background:{score_color(w['score'])};"
        f"opacity:{1 if w['usable'] else .4};'></div>"
        for w in res["windows"]
    )

    indicators_html = ""
    if res["indicators"]:
        items = "".join(
            f"<li><span class='chip {esc(i['level'])}'>{'Notice' if i['level'] == 'notice' else 'Info'}</span>"
            f"<strong>{esc(i['title'])}.</strong> {esc(i['detail'])}</li>"
            for i in res["indicators"]
        )
        indicators_html = (
            "<div class='panel'><div class='panel-title'>Signal indicators "
            "<span class='soft'>(informational, not part of the score)</span></div>"
            f"<ul class='plain'>{items}</ul></div>"
        )

    notes_html = ""
    if res["notes"]:
        items = "".join(f"<li>{esc(n)}</li>" for n in res["notes"])
        notes_html = f"<div class='panel'><div class='panel-title'>Reliability notes</div><ul class='plain'>{items}</ul></div>"

    return f"""
    <div class="dossier-card">
      <div class="dossier-header">
        <div>
          <div class="dossier-tag">ANALYSIS RESULT</div>
          <div class="verdict-label" style="color:{pal['fg']};">{esc(v['label'])}</div>
          <div class="verdict-sub">{esc(v['headline'])}</div>
        </div>
        <div class="dossier-badge" style="background:{pal['bg']};border-color:{pal['border']};color:{pal['fg']};">&#9679; {esc(v['tag'])}</div>
      </div>

      <div class="score-row">
        <div><span class="score-big">{pct_txt}</span><span class="metric-unit">%</span></div>
        <div class="score-cap">Model score for &ldquo;AI-generated&rdquo;<br>(average over the recording)</div>
      </div>
      <div class="meter">
        <div class="zone z-real" style="width:{T_REAL * 100:.0f}%"></div>
        <div class="zone z-mid" style="width:{(T_FAKE - T_REAL) * 100:.0f}%"></div>
        <div class="zone z-fake" style="width:{(1 - T_FAKE) * 100:.0f}%"></div>
        {'' if mean_p is None else f'<div class="needle" style="left:{marker_left};background:{pal["bar"]};"></div>'}
      </div>
      <div class="meter-scale"><span>0% &middot; genuine side</span><span>decision zones: {T_REAL * 100:.0f}% / {T_FAKE * 100:.0f}%</span><span>AI side &middot; 100%</span></div>

      <div class="metrics-grid">
        <div class="metric-box"><div class="metric-label">WINDOWS ABOVE 50%</div><div class="metric-value" style="font-size:15px;">{agree_txt}</div></div>
        <div class="metric-box"><div class="metric-label">HIGHEST WINDOW</div><div class="metric-value">{'&mdash;' if v['max'] is None else format(v['max'] * 100, '.0f') + '<span class="metric-unit">%</span>'}</div></div>
        <div class="metric-box"><div class="metric-label">AUDIO LENGTH</div><div class="metric-value">{res['duration']:.2f}<span class="metric-unit">s</span></div></div>
        <div class="metric-box"><div class="metric-label">PROCESSING TIME</div><div class="metric-value">{res['elapsed']:.2f}<span class="metric-unit">s</span></div></div>
      </div>

      <div class="panel">
        <div class="panel-title">What this means</div>
        <p class="para">{esc(v['explanation'])}</p>
        <div class="strip" aria-label="Score per analysis window">{strip}</div>
        <div class="soft" style="margin-top:6px;">Each bar is one analysis window; taller and redder means a higher AI score.</div>
      </div>

      {indicators_html}
      {notes_html}

      <div class="dossier-notice">
        <strong>Important:</strong> the score is the model&rsquo;s output, not a verified probability that this recording is fake or genuine.
        Audito is a screening aid. It cannot identify a speaker, prove who made a recording, or serve as legal or forensic evidence of fraud or corruption.
      </div>
    </div>
    """


def render_details(rows):
    body = "".join(
        f"<tr><th>{esc(k)}</th><td class='{'mono' if k == 'SHA-256' else ''}'>{esc(v)}</td></tr>" for k, v in rows
    )
    return f"<div class='dossier-card' style='padding:18px;'><div class='dossier-tag'>TECHNICAL DETAILS</div><table class='kv'>{body}</table></div>"


INITIAL_RESULT_HTML = """
<div class="dossier-card" style="opacity:.8;text-align:center;padding:44px 24px;">
  <div class="dossier-tag">AUDIO FORENSICS ENGINE</div>
  <div style="font-size:16px;font-weight:500;color:#94a3b8;margin:8px 0;">Your result will appear here</div>
  <p style="font-size:12px;color:#64748b;margin:0;">Upload a recording or use your microphone, then select &ldquo;Analyze this audio&rdquo;.</p>
</div>
"""

INITIAL_HISTORY_HTML = "<div class='soft' style='padding:6px 2px;'>Select a row in the table to view that result again.</div>"

CITIZEN_STRIP_HTML = """
<div class="citizen-strip">
  <div class="dossier-tag">AUDITO &middot; CITIZEN SAFETY</div>
  <div class="strip-title">Trust the message. Verify the voice.</div>
  <div class="soft">AI-generated voices can be misused to impersonate officials and pressure people into illegal payments.
  Never act on a voice message alone &mdash; verify through an official channel. See the <strong>Citizen safety</strong> tab.</div>
</div>
"""


# ---------------------------------------------------------------------------
# Report (PDF, with plain-text fallback)
# ---------------------------------------------------------------------------
def _latin(text):
    return str(text).encode("latin-1", "replace").decode("latin-1")


def build_pdf(path, res, rows, plot_png):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from xml.sax.saxutils import escape as xml_escape

    def P(text, style):
        return Paragraph(xml_escape(_latin(text)), style)

    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["Normal"], fontSize=9.5, leading=13)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10.5, textColor=colors.HexColor("#555555"))
    bold = ParagraphStyle("bold", parent=body, fontName="Helvetica-Bold")
    mono = ParagraphStyle("mono", parent=body, fontName="Courier", fontSize=7.6, leading=10)
    h1 = ParagraphStyle("h1", parent=styles["Title"], fontSize=19, alignment=0, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=12, spaceBefore=12, spaceAfter=5)

    verdict = res["verdict"]
    accent = {"AI": "#b91c1c", "GENUINE": "#047857"}.get(res["status"], "#b45309")
    tint = {"AI": "#fee2e2", "GENUINE": "#d1fae5"}.get(res["status"], "#fef3c7")

    story = [
        P("AUDITO - Audio Screening Report", h1),
        P(f"Generated {res['timestamp']}", small),
        Spacer(1, 10),
    ]

    score_txt = "n/a" if verdict["mean"] is None else f"{verdict['mean'] * 100:.1f}%"
    big = ParagraphStyle("big", parent=body, fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=colors.HexColor(accent))
    box = Table(
        [[P(verdict["label"], big), P(f"Model score (AI-generated): {score_txt}", bold)],
         [P(verdict["headline"], body), P(f"Zones: genuine <= {T_REAL * 100:.0f}%, AI >= {T_FAKE * 100:.0f}%", small)]],
        colWidths=[10.2 * cm, 6.8 * cm],
    )
    box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(tint)),
        ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor(accent)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story += [box, Spacer(1, 6), P(verdict["explanation"], body)]

    story.append(P("File and technical details", h2))
    table_rows = [[P(k, bold), P(v, mono if k == "SHA-256" else body)] for k, v in rows]
    details = Table(table_rows, colWidths=[4.2 * cm, 12.8 * cm])
    details.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f3f4f6")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(details)

    story.append(P("Analysis windows", h2))
    win_rows = [[P("#", bold), P("Time range", bold), P("AI score", bold), P("Counted", bold)]]
    for i, w in enumerate(res["windows"], 1):
        s = "n/a" if w["score"] is None else f"{w['score'] * 100:.1f}%"
        win_rows.append([P(str(i), body), P(f"{w['start']:.1f}s - {w['end']:.1f}s", body), P(s, body), P("yes" if w["usable"] else "no (very quiet)", body)])
    wt = Table(win_rows, colWidths=[1.5 * cm, 5 * cm, 4 * cm, 6.5 * cm])
    wt.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f3f4f6")),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(wt)

    if res["indicators"] or res["notes"]:
        story.append(P("Signal indicators and reliability notes", h2))
        story.append(P("Indicators are informational and are not part of the model score.", small))
        for i in res["indicators"]:
            story.append(P(f"- {i['title']}. {i['detail']}", body))
        for n in res["notes"]:
            story.append(P(f"- {n}", body))

    if plot_png and Path(plot_png).exists():
        iw, ih = ImageReader(plot_png).getSize()
        width = 17 * cm
        story.append(KeepTogether([P("Waveform, spectrogram and per-window scores", h2), Image(plot_png, width=width, height=width * ih / iw)]))

    story += [
        Spacer(1, 12),
        P("Important notice", h2),
        P("This report contains the output of an automated AI screening model. The score is not a calibrated probability, "
          "and the result can be wrong, particularly for compressed, noisy, edited or unfamiliar recordings. "
          "Audito cannot identify a speaker, authenticate the origin of a recording, or prove fraud or corruption. "
          "The SHA-256 value only lets you check that the analysed file has not changed since this analysis; it does not prove the recording is genuine. "
          "Preserve the original recording and report suspected fraud or bribery through the appropriate official channels.", body),
    ]

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawString(2 * cm, 1.1 * cm, "Audito screening report - not legal or forensic evidence")
        canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title="Audito screening report", author="Audito")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return str(path)


def build_txt(path, res, rows):
    v = res["verdict"]
    lines = ["AUDITO - AUDIO SCREENING REPORT", f"Generated {res['timestamp']}", "",
             f"Result: {v['label']}", f"Model score (AI-generated): {'n/a' if v['mean'] is None else format(v['mean'] * 100, '.1f') + '%'}",
             v["explanation"], "", "DETAILS"]
    lines += [f"{k}: {val}" for k, val in rows]
    lines += ["", "WINDOWS"] + [f"{w['start']:.1f}-{w['end']:.1f}s: {'n/a' if w['score'] is None else format(w['score'] * 100, '.1f') + '%'}" for w in res["windows"]]
    lines += ["", "INDICATORS / NOTES"] + [f"- {i['title']}" for i in res["indicators"]] + [f"- {n}" for n in res["notes"]]
    lines += ["", "This is an AI screening result, not legal or forensic evidence."]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    return str(path)


def write_report(res, rows, plot_png, stem):
    try:
        return build_pdf(REPORT_DIR / f"{stem}.pdf", res, rows, plot_png)
    except Exception as exc:  # noqa: BLE001
        print(f"[AUDITO] PDF generation failed ({exc}); writing a text report instead.", flush=True)
        return build_txt(REPORT_DIR / f"{stem}.txt", res, rows)


def purge_old_reports(max_age=3600):
    now = time.time()
    for f in REPORT_DIR.glob("*"):
        try:
            if now - f.stat().st_mtime > max_age:
                f.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------
def analyze(audio_file, history=None, progress=gr.Progress()):
    if not audio_file:
        raise gr.Error("Add a recording or use the microphone first.")
    source = Path(audio_file)
    if not source.exists() or not source.is_file():
        raise gr.Error("Could not read the selected file.")
    size = source.stat().st_size
    if size > MAX_BYTES:
        raise gr.Error(f"File exceeds the {MAX_BYTES // (1024 * 1024)} MB limit.")
    if not DETECTORS:
        raise gr.Error("No usable detection model is loaded. Check the server log.")

    started = time.perf_counter()
    purge_old_reports()

    progress(0.05, desc="Fingerprinting file")
    sha = sha256_file(source)

    progress(0.15, desc="Decoding audio")
    try:
        with tempfile.TemporaryDirectory(prefix="audito-engine-") as work_dir:
            native_wav = Path(work_dir) / "native.wav"
            decode_to_pcm(source, native_wav, sample_rate=None, channels=None, codec="pcm_f32le", max_seconds=MAX_SECONDS + 1)
            native_channels = sf.info(str(native_wav)).channels
            audio_native, sr_native = sf.read(str(native_wav), dtype="float32", always_2d=False)
            wav16 = Path(work_dir) / "16k.wav"
            decode_to_pcm(source, wav16, sample_rate=SR, channels=1, max_seconds=MAX_SECONDS + 1)
            audio_16k, _ = sf.read(str(wav16), dtype="float32", always_2d=False)
    except gr.Error:
        raise
    except Exception as exc:  # noqa: BLE001
        raise gr.Error("Could not decode this audio file.") from exc

    if audio_16k.size == 0:
        raise gr.Error("The audio file is empty.")
    if audio_native.ndim > 1:
        audio_native = audio_native.mean(axis=1)
    if audio_16k.ndim > 1:
        audio_16k = audio_16k.mean(axis=1)
    audio_native = np.ascontiguousarray(audio_native, dtype=np.float32)
    audio_16k = np.ascontiguousarray(audio_16k, dtype=np.float32)

    duration = len(audio_16k) / float(SR)
    if duration > MAX_SECONDS:
        raise gr.Error(f"Recording is longer than the {MAX_SECONDS}-second limit. Please trim it.")
    if duration < MIN_SECONDS:
        raise gr.Error(f"Recording is too short. Please use at least {MIN_SECONDS:.0f} second(s) of speech.")
    if float(np.sqrt(np.mean(np.square(audio_16k), dtype=np.float64))) < 1e-5:
        raise gr.Error("The recording is silent.")

    ext = source.suffix.lower()

    progress(0.35, desc="Checking signal properties")
    signal = analyze_signal(audio_native, sr_native, audio_16k, ext, duration)

    progress(0.55, desc="Running detection model")
    windows = score_windows(audio_16k)
    notices = sum(1 for i in signal["indicators"] if i["level"] == "notice")
    verdict = decide(windows, notices)

    notes = list(signal["notes"])
    if verdict["status"] != "INCONCLUSIVE" and duration < 3.0:
        notes.append("Because the clip is very short, treat this verdict as tentative.")

    elapsed = time.perf_counter() - started
    now = datetime.now(timezone.utc)
    timestamp = now.strftime("%Y-%m-%d %H:%M:%S UTC")

    progress(0.8, desc="Drawing charts")
    stem = f"audito-report-{sha[:8]}-{now.strftime('%Y%m%d-%H%M%S')}"
    plot_path = str(REPORT_DIR / f"{stem}.png")
    try:
        make_figure(audio_16k, windows, duration, plot_path)
    except Exception as exc:  # noqa: BLE001
        print(f"[AUDITO] Plot failed: {exc}", flush=True)
        plot_path = None

    m = signal["metrics"]
    model_means = []
    for det in DETECTORS:
        vals = [w["per_model"][det["id"]] for w in windows if det["id"] in w["per_model"]]
        if vals:
            model_means.append(f"{det['id']}: {np.mean(vals) * 100:.1f}%")
    rows = [
        ("File name", source.name[:80]),
        ("Format", ext.lstrip(".").upper() if ext else "Unknown"),
        ("File size", f"{size / 1024:.1f} KB"),
        ("Duration", f"{duration:.2f} s"),
        ("Original sample rate", f"{sr_native / 1000:.2f} kHz"),
        ("Channels", str(native_channels)),
        ("Analysis windows", f"{len(windows)} x {WINDOW_SEC:g} s" if len(windows) > 1 else "1 (whole clip)"),
        ("Model(s) and mean score", "; ".join(model_means) if model_means else "n/a"),
    ]
    if "bandwidth_hz" in m:
        rows.append(("Effective bandwidth", f"{m['bandwidth_hz'] / 1000:.1f} kHz"))
    if "snr_est" in m:
        rows.append(("Estimated signal-to-noise", f"{m['snr_est']:.0f} dB"))
    if "pitch_std_st" in m:
        rows.append(("Pitch variation", f"{m['pitch_std_st']:.1f} semitones ({m['pitch_voiced']} voiced frames)"))
    rows += [
        ("Processing time", f"{elapsed:.2f} s"),
        ("Analyzed at", timestamp),
        ("Analysis status", "Completed"),
        ("SHA-256", sha),
    ]

    res = {
        "status": verdict["status"], "verdict": verdict, "windows": windows,
        "indicators": signal["indicators"], "notes": notes,
        "duration": duration, "elapsed": elapsed, "timestamp": timestamp,
    }

    progress(0.92, desc="Building report")
    report_path = write_report(res, rows, plot_path, stem)
    card_html = render_card(res)
    details_html = render_details(rows)

    score_txt = "n/a" if verdict["mean"] is None else f"{verdict['mean'] * 100:.1f}%"
    entry = {
        "time": now.strftime("%d %b %H:%M:%S"),
        "file": source.name[:45],
        "result": verdict["label"],
        "score": score_txt,
        "duration": f"{duration:.1f}s",
        "sha": sha[:12] + "...",
        "html": card_html + details_html,
        "report": report_path,
        "plot": plot_path,
    }
    session_history = [entry] + list(history or [])
    for stale in session_history[50:]:
        _remove_files(stale)
    session_history = session_history[:50]

    return card_html, report_path, plot_path, details_html, history_rows(session_history), session_history


def history_rows(entries):
    return [[e["time"], e["file"], e["result"], e["score"], e["duration"], e["sha"]] for e in entries]


def _remove_files(entry):
    for key in ("report", "plot"):
        p = entry.get(key)
        if p:
            try:
                Path(p).unlink()
            except OSError:
                pass


def view_history(history, evt: gr.SelectData):
    try:
        row = evt.index[0] if isinstance(evt.index, (list, tuple)) else int(evt.index)
        entry = (history or [])[row]
    except Exception:  # noqa: BLE001
        return INITIAL_HISTORY_HTML, None
    report = entry.get("report")
    return entry["html"], (report if report and Path(report).exists() else None)


def clear_history(history=None):
    for entry in history or []:
        _remove_files(entry)
    return [], [], INITIAL_HISTORY_HTML, None


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
CSS = """
:root {
  --bg-dark:#171b19; --surface-1:#202622; --surface-2:#292f2a;
  --border-subtle:rgba(231,237,228,.10); --border-strong:rgba(231,237,228,.18);
  --accent:#a8c5a0; --accent-strong:#bfd6b6; --text-main:#edf0e9; --text-muted:#a6afa4;
  --font-mono:'SFMono-Regular',Menlo,Consolas,monospace;
}
body, .gradio-container { background:var(--bg-dark) !important; color:var(--text-main) !important;
  font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif !important; letter-spacing:0; }
.gradio-container .main { max-width:1180px !important; margin:0 auto !important; padding:30px 22px !important; }
#inst-header { border-bottom:1px solid var(--border-subtle); padding:8px 0 24px; margin-bottom:26px; }
.inst-meta { display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; font-size:11px; color:var(--text-muted); letter-spacing:.04em; }
.inst-title { font-size:30px; line-height:1.2; font-weight:650; color:var(--text-main); letter-spacing:-.035em; margin:18px 0 8px; }
.inst-desc { font-size:14px; color:var(--text-muted); max-width:720px; line-height:1.65; }
.social-links { display:flex; gap:10px; flex-wrap:wrap; margin-top:16px; }
.social-links a { display:inline-block; padding:8px 12px; border:1px solid var(--border-strong); border-radius:8px; color:var(--text-main) !important; text-decoration:none !important; font-size:12px; background:rgba(255,255,255,.025); }
.social-links a:hover { background:rgba(168,197,160,.10); border-color:rgba(168,197,160,.45); }
.gradio-container .block, .gradio-container .panel { background:var(--surface-1) !important; border:1px solid var(--border-subtle) !important; border-radius:12px !important; box-shadow:none !important; }
.gradio-container button.primary { background:var(--accent) !important; color:#182019 !important; border:1px solid var(--accent) !important; border-radius:8px !important; font-weight:650 !important; font-size:13px !important; transition:background .15s ease; }
.gradio-container button.primary:hover { background:var(--accent-strong) !important; }
.gradio-container button:not(.primary) { background:var(--surface-2) !important; color:var(--text-main) !important; border:1px solid var(--border-subtle) !important; border-radius:8px !important; font-size:13px !important; }
.gradio-container input, .gradio-container textarea, .gradio-container select { background:var(--surface-2) !important; color:var(--text-main) !important; border-color:var(--border-subtle) !important; }
.gradio-container table { background:var(--surface-1) !important; border-collapse:collapse !important; font-size:13px !important; }
.gradio-container th { background:var(--surface-2) !important; color:var(--text-muted) !important; font-size:11px !important; font-weight:600 !important; border-bottom:1px solid var(--border-subtle) !important; }
.gradio-container td { border-bottom:1px solid var(--border-subtle) !important; color:var(--text-main) !important; }

.dossier-card { background:var(--surface-1); border:1px solid var(--border-subtle); border-radius:12px; padding:24px; }
.dossier-header { display:flex; justify-content:space-between; align-items:flex-start; gap:14px; margin-bottom:18px; }
.dossier-tag { font-size:11px; color:var(--text-muted); letter-spacing:.06em; margin-bottom:7px; }
.verdict-label { font-size:30px; line-height:1.15; font-weight:700; letter-spacing:-.03em; }
.verdict-sub { font-size:13px; color:var(--text-muted); margin-top:6px; line-height:1.5; }
.dossier-badge { font-size:11px; font-weight:650; padding:5px 10px; border-radius:7px; border:1px solid; white-space:nowrap; }
.score-row { display:flex; align-items:flex-end; gap:16px; margin-bottom:12px; }
.score-big { font-size:44px; font-weight:700; line-height:1; letter-spacing:-.04em; }
.score-cap { font-size:12px; color:var(--text-muted); line-height:1.45; padding-bottom:4px; }
.meter { position:relative; display:flex; height:12px; border-radius:8px; overflow:hidden; background:rgba(255,255,255,.06); }
.zone.z-real { background:rgba(16,185,129,.45); } .zone.z-mid { background:rgba(245,158,11,.38); } .zone.z-fake { background:rgba(239,68,68,.5); }
.needle { position:absolute; top:-3px; width:4px; height:18px; border-radius:3px; transform:translateX(-2px); box-shadow:0 0 0 2px var(--surface-1); }
.meter-scale { display:flex; justify-content:space-between; gap:8px; font-size:10px; color:var(--text-muted); margin:6px 0 20px; flex-wrap:wrap; }
.metrics-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px; margin-bottom:16px; }
.metric-box { background:var(--surface-2); border:1px solid var(--border-subtle); border-radius:9px; padding:13px; min-width:0; }
.metric-label { font-size:10px; line-height:1.5; color:var(--text-muted); margin-bottom:7px; letter-spacing:.04em; }
.metric-value { font-size:17px; line-height:1.35; font-weight:600; color:var(--text-main); overflow-wrap:anywhere; }
.metric-unit { font-size:11px; color:var(--text-muted); margin-left:2px; }
.panel { background:rgba(255,255,255,.025); border:1px solid var(--border-subtle); border-radius:9px; padding:13px 15px; margin-bottom:12px; }
.panel-title { font-size:12px; font-weight:650; color:var(--text-main); margin-bottom:8px; }
.soft { font-size:11px; color:var(--text-muted); font-weight:400; line-height:1.55; }
.para { font-size:13px; color:var(--text-main); line-height:1.65; margin:0 0 12px; }
.plain { list-style:none; padding:0; margin:0; font-size:12px; color:var(--text-muted); line-height:1.6; }
.plain li { margin-bottom:7px; }
.chip { display:inline-block; font-size:10px; font-weight:650; padding:1px 7px; border-radius:6px; margin-right:7px; }
.chip.notice { background:rgba(245,158,11,.15); color:#fbbf24; } .chip.info { background:rgba(148,163,184,.15); color:#cbd5e1; }
.strip { display:flex; align-items:flex-end; gap:3px; height:38px; }
.strip .win { flex:1; border-radius:3px 3px 0 0; min-width:4px; }
.dossier-notice { font-size:12px; color:var(--text-muted); border-top:1px solid var(--border-subtle); padding-top:15px; line-height:1.65; }
.kv { width:100%; margin-top:10px; table-layout:fixed; }
.kv th { width:36%; text-align:left; padding:9px 10px; vertical-align:top; }
.kv td { padding:9px 10px; overflow-wrap:anywhere; word-break:break-word; }
.kv td.mono { font-family:var(--font-mono); font-size:11px; }
.citizen-strip { background:linear-gradient(135deg,rgba(168,197,160,.10),rgba(168,197,160,.03)); border:1px solid rgba(168,197,160,.30); border-radius:12px; padding:18px 22px; margin-top:18px; }
.strip-title { font-size:19px; font-weight:650; margin:2px 0 6px; letter-spacing:-.02em; }
@media (max-width:760px) {
  .gradio-container .main { padding:18px 12px !important; } .inst-title { font-size:25px; }
  .metrics-grid { grid-template-columns:repeat(2,minmax(0,1fr)); } .dossier-card { padding:17px; }
  .verdict-label { font-size:24px; } .score-big { font-size:36px; }
}
"""

HELP_RESOURCES = os.getenv(
    "AUDITO_HELP_RESOURCES",
    "Report suspected fraud to your national cybercrime helpline or portal, and suspected bribery or corruption to your country's anti-corruption agency or vigilance authority.",
)

blocks_kwargs = dict(title="Audito | Voice Check", theme=gr.themes.Base(), css=CSS)
if "delete_cache" in inspect.signature(gr.Blocks.__init__).parameters:
    blocks_kwargs["delete_cache"] = (3600, 3600)  # let Gradio delete cached uploads hourly

with gr.Blocks(**blocks_kwargs) as demo:
    gr.HTML(f"""
    <div id="inst-header">
      <div class="inst-meta">
        <span>AUDITO  /  VOICE DEEPFAKE SCREENING</span>
        <span>Anti-corruption &amp; citizen safety toolkit</span>
      </div>
      <div class="inst-title">Check whether a voice sounds AI-generated</div>
      <div class="inst-desc">
        Upload a short recording or speak into your microphone. Audito analyses it in overlapping windows with a pretrained
        deepfake-audio model, reports a clear verdict, and gives you a file fingerprint and a downloadable report.
        Results are screening estimates, not proof.
      </div>
      <div class="social-links">
        <a href="{esc(LINKEDIN_URL)}" target="_blank" rel="noopener noreferrer">LinkedIn &#8599;</a>
        <a href="{esc(GITHUB_URL)}" target="_blank" rel="noopener noreferrer">GitHub &#8599;</a>
      </div>
    </div>
    """)

    history_state = gr.State(value=[])

    with gr.Tabs():
        with gr.Tab("Check audio"):
            with gr.Row():
                with gr.Column(scale=5):
                    gr.Markdown("#### Your audio")
                    audio_input = gr.Audio(
                        label="Upload audio or record with microphone",
                        sources=["upload", "microphone"],
                        type="filepath",
                        format=None,
                    )
                    gr.Markdown(
                        f"<div style='font-size:11px;color:#8492a6;font-family:monospace;'>"
                        f"Limit: {MAX_SECONDS} seconds &middot; {MAX_BYTES // (1024 * 1024)} MB per file. "
                        f"Clear speech of 5&ndash;30 seconds works best.</div>"
                    )
                    analyze_button = gr.Button("Analyze this audio", variant="primary", size="lg")
                    gr.Markdown(
                        "<div style='font-size:11px;color:#8492a6;line-height:1.6;'>"
                        "Privacy: Audito does not keep your recording. The app only retains a short summary and the report "
                        "in this session, and you can delete them from <em>Recent checks</em>.</div>"
                    )

                with gr.Column(scale=7):
                    gr.Markdown("#### Analysis result")
                    report_display = gr.HTML(INITIAL_RESULT_HTML)
                    report_file = gr.File(label="Download analysis report (PDF)", interactive=False)
                    plot_image = gr.Image(
                        label="Waveform, spectrogram and per-window scores",
                        type="filepath",
                        interactive=False,
                    )
                    details_display = gr.HTML()

            gr.HTML(CITIZEN_STRIP_HTML)

            with gr.Accordion("Audio tools: MP3 to WAV", open=False):
                with gr.Row():
                    mp3_input = gr.File(label="MP3 file", file_types=[".mp3"], type="filepath")
                    wav_output = gr.File(label="Converted WAV file")
                convert_button = gr.Button("Convert to WAV")
                convert_button.click(fn=mp3_to_wav, inputs=mp3_input, outputs=wav_output, api_name=False)

        with gr.Tab("Recent checks"):
            gr.Markdown("#### Checks in this session")
            history_table = gr.Dataframe(
                headers=["Time (UTC)", "File", "Result", "Score", "Length", "SHA-256"],
                datatype=["str"] * 6,
                label="Session history (cleared when the session ends). Click a row to view it again.",
                interactive=False,
                wrap=True,
            )
            history_detail = gr.HTML(INITIAL_HISTORY_HTML)
            history_report = gr.File(label="Report for the selected check", interactive=False)
            clear_btn = gr.Button("Clear history and delete reports")
            history_table.select(view_history, inputs=[history_state], outputs=[history_detail, history_report], api_name=False)
            clear_btn.click(
                fn=clear_history,
                inputs=[history_state],
                outputs=[history_table, history_state, history_detail, history_report],
                api_name=False,
            )

        with gr.Tab("Citizen safety"):
            gr.Markdown(f"""
            ## Trust the message. Verify the voice.

            AI-generated voices can be misused to impersonate government officials, employees,
            relatives or other trusted people, to demand illegal payments, or to pressure citizens.

            **If a voice message asks you to transfer money or act urgently:**

            - Verify the request through an official phone number or website you found yourself.
            - Do not rely on caller ID or a familiar-sounding voice alone.
            - Never transfer money based only on a voice message or a voice call.
            - Preserve the original recording, the sender's number and the message context if you suspect fraud.
            - {HELP_RESOURCES}
            - Avoid publicly accusing a person based only on an AI screening result.

            **How to use Audito responsibly:** treat the result as one clue. A *Likely genuine* result does not
            prove a recording is authentic, and a *Likely AI-generated* result does not prove wrongdoing.

            Audito is an audio-screening aid. It does not detect corruption, identify speakers,
            authenticate the source of a recording or provide legal or forensic proof.
            """)

        with gr.Tab("About Audito"):
            gr.Markdown(f"""
            ## About this project

            **Audito** is a prototype for AI-assisted voice-deepfake screening, built for citizen safety and anti-corruption use cases.

            **How it works**

            1. The file is fingerprinted with SHA-256, then decoded with FFmpeg to 16 kHz mono (the original is also kept for spectrum checks).
            2. The recording is split into overlapping {WINDOW_SEC:g}-second windows. Each window is scored by the pretrained model, so the verdict reflects the whole clip, not one slice.
            3. The verdict comes from the model score and how consistently the windows agree. A score of {T_FAKE * 100:.0f}% or more across most windows is *Likely AI-generated*; {T_REAL * 100:.0f}% or less is *Likely genuine*; anything in between is *Inconclusive*.
            4. Separate signal indicators (spectral cutoff, silence, pitch steadiness) and reliability notes are shown for context. They never inflate the model score.

            **Technology:** Python &middot; PyTorch &middot; Hugging Face Transformers &middot; Gradio &middot; FFmpeg

            **Model(s):** {", ".join(f"`{d['id']}`" for d in DETECTORS)}

            **Important limitations:** performance varies across languages, microphones, codecs, recording conditions and
            voice-generation systems, and new generators can evade older detectors. Scores are model outputs and are not calibrated
            probabilities. The SHA-256 value shows whether a file changed after analysis; it does not show the file is genuine.
            An AI screening result cannot establish identity, intent, corruption, or whether a recording is genuine.

            **Built by Team HeisenBugs**  
            [LinkedIn]({https://www.linkedin.com/in/priyam-kumar-7b674b2b4?utm_source=share_via&utm_content=profile&utm_medium=member_android}) &middot; [GitHub]({https://github.com/surediepie/AUDITO})
            """)

    analyze_button.click(
        fn=analyze,
        inputs=[audio_input, history_state],
        outputs=[report_display, report_file, plot_image, details_display, history_table, history_state],
        concurrency_limit=1,
        api_name=False,
    )

if __name__ == "__main__":
    is_docker = os.path.exists("/.dockerenv")
    host = "0.0.0.0" if is_docker else "127.0.0.1"

    demo.queue(default_concurrency_limit=1, max_size=5).launch(
        server_name=host,
        server_port=PORT,
        show_api=False,
        ssr_mode=False,
    )