import os
import re
import time
import hashlib
import subprocess
import tempfile
from pathlib import Path
from datetime import datetime

import gradio as gr
import numpy as np
import soundfile as sf
import imageio_ffmpeg
import torch
from transformers import pipeline

# ---------------------------------------------------------------------
# AUDITO configuration
# ---------------------------------------------------------------------
MODEL_ID = os.getenv(
    "AUDITO_MODEL_ID",
    "MelodyMachine/Deepfake-audio-detection-V2"
)
LINKEDIN_URL = os.getenv(
    "AUDITO_LINKEDIN_URL",
    "https://www.linkedin.com/in/priyam-kumar-7b674b2b4/"
).strip()
GITHUB_URL = os.getenv(
    "AUDITO_GITHUB_URL",
    "https://github.com/surediepie/AUDITO"
).strip()

MAX_BYTES = int(os.getenv("AUDITO_MAX_BYTES", str(15 * 1024 * 1024)))
MAX_SECONDS = int(os.getenv("AUDITO_MAX_SECONDS", "30"))
MODEL_SECONDS = float(os.getenv("AUDITO_MODEL_SECONDS", "8"))
PORT = int(os.getenv("PORT", "7860"))
TARGET_SAMPLE_RATE = 16000

torch.set_num_threads(min(4, os.cpu_count() or 4))

print(f"[AUDITO] Loading model: {MODEL_ID}", flush=True)
_classifier = pipeline(
    "audio-classification",
    model=MODEL_ID,
    device=-1,  # CPU
)
print("[AUDITO] Model loaded.", flush=True)


# ---------------------------------------------------------------------
# Audio utilities
# ---------------------------------------------------------------------
def ffmpeg_executable():
    return imageio_ffmpeg.get_ffmpeg_exe()


def decode_to_pcm(input_path, output_path, sample_rate=TARGET_SAMPLE_RATE):
    command = [
        ffmpeg_executable(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
    ]
    if sample_rate:
        command += ["-ar", str(sample_rate)]
    command += ["-c:a", "pcm_s16le", str(output_path)]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired as exc:
        raise gr.Error("Audio processing timed out. Try a shorter recording.") from exc

    if result.returncode != 0 or not Path(output_path).is_file():
        detail = (result.stderr or "").strip()[-500:]
        raise gr.Error("Could not decode this audio file. " + detail)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mp3_to_wav(mp3_file):
    if not mp3_file:
        raise gr.Error("Select an MP3 file first.")

    source = Path(mp3_file)
    if not source.is_file():
        raise gr.Error("The selected file could not be found.")
    if source.stat().st_size > MAX_BYTES:
        raise gr.Error(f"File exceeds the {MAX_BYTES // (1024 * 1024)} MB limit.")

    destination = Path(tempfile.gettempdir()) / f"audito-converted-{time.time_ns()}.wav"
    decode_to_pcm(source, destination, sample_rate=None)
    return str(destination)


# ---------------------------------------------------------------------
# Model label interpretation
# Do not guess LABEL_0 / LABEL_1 mappings. If labels are unfamiliar,
# show the raw model output and mark the result as inconclusive.
# ---------------------------------------------------------------------
def normalize_label(label):
    return re.sub(r"[^a-z0-9]+", " ", str(label).lower()).strip()


def label_kind(label):
    value = normalize_label(label)

    fake_terms = (
        "fake", "spoof", "synthetic", "deepfake",
        "generated", "artificial", "tts"
    )
    real_terms = (
        "real", "human", "bonafide", "bona fide",
        "genuine", "authentic", "natural"
    )

    if any(term in value for term in fake_terms):
        return "fake"
    if any(term in value for term in real_terms):
        return "real"
    return "unknown"


def interpret_predictions(predictions):
    predictions = sorted(
        predictions,
        key=lambda item: float(item.get("score", 0.0)),
        reverse=True
    )

    fake_score = None
    real_score = None

    for item in predictions:
        kind = label_kind(item.get("label", ""))
        score = float(item.get("score", 0.0))
        if kind == "fake":
            fake_score = score if fake_score is None else max(fake_score, score)
        elif kind == "real":
            real_score = score if real_score is None else max(real_score, score)

    top = predictions[0] if predictions else {"label": "Unknown", "score": 0.0}
    top_label = str(top.get("label", "Unknown"))
    top_score = float(top.get("score", 0.0))
    top_kind = label_kind(top_label)

    if top_kind == "fake":
        verdict = "LIKELY AI-GENERATED"
        status = "FLAGGED"
        explanation = (
            "The model's highest-scoring class is associated with synthetic "
            "or spoofed speech."
        )
        display_score = top_score
    elif top_kind == "real":
        verdict = "LIKELY HUMAN / REAL"
        status = "NO STRONG AI SIGNAL"
        explanation = (
            "The model's highest-scoring class is associated with genuine "
            "or human speech. This does not prove the recording is authentic."
        )
        display_score = top_score
    else:
        verdict = "INCONCLUSIVE MODEL LABEL"
        status = "REVIEW REQUIRED"
        explanation = (
            "The model returned a label that Audito cannot safely map to "
            "real or synthetic speech. Review the raw model output."
        )
        display_score = top_score

    return {
        "verdict": verdict,
        "status": status,
        "explanation": explanation,
        "display_score": display_score,
        "top_label": top_label,
        "top_score": top_score,
        "fake_score": fake_score,
        "real_score": real_score,
        "predictions": predictions,
    }


# ---------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------
def safe_html(value):
    value = str(value)
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#x27;")
    )


def format_result_html(result, filename, duration, processing_time, file_hash):
    status = result["status"]
    if status == "FLAGGED":
        color = "#f87171"
        bg = "rgba(239,68,68,.10)"
    elif status == "NO STRONG AI SIGNAL":
        color = "#6ee7b7"
        bg = "rgba(16,185,129,.10)"
    else:
        color = "#fbbf24"
        bg = "rgba(245,158,11,.10)"

    score = result["display_score"] * 100
    prediction_rows = "".join(
        "<tr><td>{}</td><td>{:.2f}%</td></tr>".format(
            safe_html(item.get("label", "Unknown")),
            float(item.get("score", 0.0)) * 100
        )
        for item in result["predictions"][:5]
    )

    return f"""
    <div class="result-card">
      <div class="result-kicker">AUDITO · ANALYSIS RESULT</div>
      <div class="result-status" style="color:{color};background:{bg};border-color:{color}55;">
        {safe_html(status)}
      </div>
      <h2 style="margin:16px 0 8px;color:{color};">{safe_html(result["verdict"])}</h2>
      <p class="result-explanation">{safe_html(result["explanation"])}</p>

      <div class="score-row">
        <span>Top model score</span>
        <strong>{score:.2f}%</strong>
      </div>
      <div class="score-track">
        <div style="width:{max(0,min(100,score)):.2f}%;background:{color};"></div>
      </div>

      <div class="result-metrics">
        <div><small>FILE</small><strong>{safe_html(filename)}</strong></div>
        <div><small>DURATION</small><strong>{duration:.2f}s</strong></div>
        <div><small>PROCESSING</small><strong>{processing_time:.2f}s</strong></div>
        <div><small>MODEL</small><strong>Deepfake Audio Detection V2</strong></div>
      </div>

      <div class="model-output">
        <strong>Model output</strong>
        <div class="model-label">{safe_html(result["top_label"])} · {result["top_score"] * 100:.2f}%</div>
        <table>
          <thead><tr><th>Returned class</th><th>Score</th></tr></thead>
          <tbody>{prediction_rows}</tbody>
        </table>
      </div>

      <div class="hash-box">
        <small>SHA-256 FILE FINGERPRINT</small>
        <code>{file_hash}</code>
      </div>

      <p class="disclaimer">
        Screening result only. Model scores are not calibrated probabilities or
        forensic proof. A result cannot establish a speaker's identity, intent,
        corruption, or whether a recording has been manipulated.
      </p>
    </div>
    """


def create_text_report(result, filename, file_size, duration, sample_rate,
                       processing_time, file_hash, analyzed_at):
    lines = [
        "AUDITO - AUDIO SCREENING REPORT",
        "=" * 42,
        f"Analysis time: {analyzed_at}",
        f"File name: {filename}",
        f"File size: {file_size} bytes",
        f"Duration: {duration:.3f} seconds",
        f"Processed sample rate: {sample_rate} Hz",
        f"Model: {MODEL_ID}",
        "",
        f"Result: {result['verdict']}",
        f"Status: {result['status']}",
        f"Top model label: {result['top_label']}",
        f"Top model score: {result['top_score'] * 100:.2f}%",
        "",
        "Returned model scores:",
    ]
    for item in result["predictions"]:
        lines.append(
            f"- {item.get('label', 'Unknown')}: "
            f"{float(item.get('score', 0.0)) * 100:.2f}%"
        )
    lines += [
        "",
        f"Processing time: {processing_time:.3f} seconds",
        f"SHA-256: {file_hash}",
        "",
        "IMPORTANT LIMITATIONS",
        "This is an AI screening result, not forensic proof.",
        "Model scores are not necessarily calibrated probabilities.",
        "The result does not establish speaker identity, intent, corruption,",
        "or whether a recording has been manipulated.",
        "Verify suspicious requests through official channels.",
    ]

    report_path = (
        Path(tempfile.gettempdir())
        / f"audito-report-{time.time_ns()}.txt"
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return str(report_path)


# ---------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------
def analyze(audio_file, history=None):
    if not audio_file:
        raise gr.Error("Upload an audio file or record audio first.")

    source = Path(audio_file)
    if not source.is_file():
        raise gr.Error("The selected audio file could not be found.")

    file_size = source.stat().st_size
    if file_size <= 0:
        raise gr.Error("The selected file is empty.")
    if file_size > MAX_BYTES:
        raise gr.Error(f"File exceeds the {MAX_BYTES // (1024 * 1024)} MB limit.")

    started = time.perf_counter()
    file_hash = sha256_file(source)

    with tempfile.TemporaryDirectory(prefix="audito-") as work_dir:
        wav_path = Path(work_dir) / "audio-16k-mono.wav"
        decode_to_pcm(source, wav_path, sample_rate=TARGET_SAMPLE_RATE)

        audio, sample_rate = sf.read(
            str(wav_path),
            dtype="float32",
            always_2d=False
        )

    if audio.size == 0:
        raise gr.Error("No audio samples were found in this file.")

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if not np.all(np.isfinite(audio)):
        raise gr.Error("Audio contains invalid numeric samples.")

    duration = len(audio) / float(sample_rate)
    if duration < 0.25:
        raise gr.Error("Audio is too short. Use a recording of at least 0.25 seconds.")
    if duration > MAX_SECONDS:
        raise gr.Error(f"Audio is {duration:.1f}s. The current limit is {MAX_SECONDS}s.")

    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(np.square(audio), dtype=np.float64)))
    if peak < 1e-5 or rms < 1e-6:
        raise gr.Error("The recording appears silent or nearly silent.")

    # Use a centered segment for predictable inference duration.
    target_samples = min(len(audio), int(MODEL_SECONDS * sample_rate))
    center = len(audio) // 2
    start_index = max(0, center - target_samples // 2)
    model_audio = audio[start_index:start_index + target_samples]

    try:
        with torch.inference_mode():
            predictions = _classifier(
                {"raw": model_audio, "sampling_rate": sample_rate},
                top_k=None
            )
    except Exception as exc:
        raise gr.Error(f"Model inference failed: {exc}") from exc

    if isinstance(predictions, dict):
        predictions = [predictions]
    if not predictions:
        raise gr.Error("The model returned no predictions.")

    result = interpret_predictions(predictions)
    processing_time = time.perf_counter() - started
    analyzed_at = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")

    report_html = format_result_html(
        result, source.name, duration, processing_time, file_hash
    )

    table = [
        ["File name", source.name],
        ["File size", f"{file_size:,} bytes"],
        ["Duration", f"{duration:.2f} seconds"],
        ["Sample rate", f"{sample_rate} Hz"],
        ["Model", MODEL_ID],
        ["Top model label", result["top_label"]],
        ["Top model score", f"{result['top_score'] * 100:.2f}%"],
        ["SHA-256", file_hash],
    ]

    report_file = create_text_report(
        result=result,
        filename=source.name,
        file_size=file_size,
        duration=duration,
        sample_rate=sample_rate,
        processing_time=processing_time,
        file_hash=file_hash,
        analyzed_at=analyzed_at,
    )

    entry = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "file": source.name[:45],
        "verdict": result["status"],
        "score": f"{result['top_score'] * 100:.2f}%",
        "duration": f"{duration:.2f}s",
    }
    session_history = list(history or [])
    session_history.insert(0, entry)
    session_history = session_history[:50]

    history_rows = [
        [
            row["time"],
            row["file"],
            row["verdict"],
            row["score"],
            row["duration"],
        ]
        for row in session_history
    ]

    return report_html, table, history_rows, session_history, report_file


def clear_history():
    return [], []


# ---------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------
INITIAL_RESULT_HTML = """
<div class="result-card empty-result">
  <div class="result-kicker">AUDITO · AUDIO SCREENING</div>
  <h3>Your analysis will appear here</h3>
  <p>Upload a recording or use your microphone, then select “Check this audio”.</p>
</div>
"""

CSS = """
:root {
  --bg-dark:#171b19; --surface-1:#202622; --surface-2:#292f2a;
  --border-subtle:rgba(231,237,228,.10); --border-strong:rgba(231,237,228,.18);
  --accent:#a8c5a0; --text-main:#edf0e9; --text-muted:#a6afa4;
}
body,.gradio-container {
  background:var(--bg-dark)!important;color:var(--text-main)!important;
  font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif!important;
}
.gradio-container .main {max-width:1240px!important;margin:0 auto!important;padding:26px 22px!important;}
#inst-header {border:1px solid var(--border-subtle);border-radius:14px;padding:22px 24px;margin-bottom:22px;background:var(--surface-1);}
.inst-meta {display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;font-size:11px;color:var(--text-muted);letter-spacing:.05em;}
.inst-title {font-size:30px;line-height:1.2;font-weight:700;color:var(--text-main);letter-spacing:-.035em;margin:18px 0 8px;}
.inst-desc {font-size:14px;color:var(--text-muted);max-width:760px;line-height:1.65;}
.social-links {display:flex;gap:10px;flex-wrap:wrap;margin-top:16px;}
.social-links a {padding:8px 12px;border:1px solid var(--border-strong);border-radius:8px;color:var(--text-main)!important;text-decoration:none!important;font-size:12px;}
.gradio-container .block,.gradio-container .panel {background:var(--surface-1)!important;border:1px solid var(--border-subtle)!important;border-radius:12px!important;box-shadow:none!important;}
.gradio-container button.primary {background:var(--accent)!important;color:#182019!important;border:1px solid var(--accent)!important;font-weight:700!important;border-radius:8px!important;}
.gradio-container button:not(.primary) {background:var(--surface-2)!important;color:var(--text-main)!important;border:1px solid var(--border-subtle)!important;border-radius:8px!important;}
.gradio-container input,.gradio-container textarea,.gradio-container select {background:var(--surface-2)!important;color:var(--text-main)!important;border-color:var(--border-subtle)!important;}
.result-card {background:var(--surface-1);border:1px solid var(--border-subtle);border-radius:12px;padding:22px;color:var(--text-main);}
.empty-result {text-align:center;padding:48px 22px;opacity:.85;}
.result-kicker {font-size:10px;letter-spacing:.09em;color:var(--text-muted);font-weight:700;}
.result-status {display:inline-block;margin-top:14px;padding:6px 10px;border:1px solid;border-radius:7px;font-size:11px;font-weight:700;letter-spacing:.04em;}
.result-explanation {font-size:13px;line-height:1.6;color:var(--text-muted);}
.score-row {display:flex;justify-content:space-between;margin:22px 0 8px;font-size:12px;color:var(--text-muted);}
.score-row strong {font-size:17px;color:var(--text-main);}
.score-track {height:7px;background:rgba(255,255,255,.08);border-radius:99px;overflow:hidden;}
.score-track div {height:100%;border-radius:99px;}
.result-metrics {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-top:20px;}
.result-metrics div {background:var(--surface-2);padding:12px;border:1px solid var(--border-subtle);border-radius:9px;min-width:0;}
.result-metrics small,.hash-box small {display:block;color:var(--text-muted);font-size:9px;letter-spacing:.07em;margin-bottom:6px;}
.result-metrics strong {display:block;font-size:12px;overflow-wrap:anywhere;}
.model-output {margin-top:20px;}
.model-output table {width:100%;border-collapse:collapse;margin-top:8px;font-size:12px;}
.model-output th,.model-output td {padding:8px;text-align:left;border-bottom:1px solid var(--border-subtle);}
.model-output th {color:var(--text-muted);}
.model-label {font-size:12px;color:var(--text-muted);margin-top:8px;}
.hash-box {margin-top:18px;padding:12px;background:var(--surface-2);border:1px solid var(--border-subtle);border-radius:9px;}
.hash-box code {font-size:10px;overflow-wrap:anywhere;color:var(--text-main);}
.disclaimer {border-top:1px solid var(--border-subtle);padding-top:14px;margin:18px 0 0;color:var(--text-muted);font-size:11px;line-height:1.6;}
@media(max-width:760px) {
  .gradio-container .main {padding:16px 10px!important;}
  .inst-title {font-size:24px;}
  .result-metrics {grid-template-columns:repeat(2,minmax(0,1fr));}
  .result-card {padding:16px;}
}
"""

with gr.Blocks(title="Audito | Voice Deepfake Screening", theme=gr.themes.Base(), css=CSS) as demo:
    gr.HTML(f"""
    <div id="inst-header">
      <div class="inst-meta">
        <span>AUDITO / AUDIO SCREENING</span>
        <span>AI-assisted voice authenticity screening</span>
      </div>
      <div class="inst-title">Check whether a voice sounds AI-generated</div>
      <div class="inst-desc">
        Screen a short recording for patterns associated with AI-generated speech.
        Results are estimates, not proof. Verify suspicious requests independently.
      </div>
      <div class="social-links">
        <a href="{safe_html(LINKEDIN_URL)}" target="_blank" rel="noopener noreferrer">LinkedIn ↗</a>
        <a href="{safe_html(GITHUB_URL)}" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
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
                        f"Limit: {MAX_SECONDS} seconds · {MAX_BYTES // (1024 * 1024)} MB per file"
                        f"</div>"
                    )
                    analyze_button = gr.Button(
                        "Analyze this audio", variant="primary", size="lg"
                    )
                    report_file = gr.File(
                        label="Download analysis report",
                        interactive=False,
                    )

                with gr.Column(scale=7):
                    gr.Markdown("#### Analysis result")
                    report_display = gr.HTML(INITIAL_RESULT_HTML)
                    scores_table = gr.Dataframe(
                        headers=["Property", "Value"],
                        datatype=["str", "str"],
                        label="Technical details",
                        interactive=False,
                        wrap=True,
                    )

            with gr.Accordion("Audio tools: MP3 to WAV", open=False):
                with gr.Row():
                    mp3_input = gr.File(
                        label="MP3 file",
                        file_types=[".mp3"],
                        type="filepath",
                    )
                    wav_output = gr.File(label="Converted WAV file")
                convert_button = gr.Button("Convert to WAV")
                convert_button.click(
                    fn=mp3_to_wav,
                    inputs=mp3_input,
                    outputs=wav_output,
                    api_name=False,
                )

        with gr.Tab("Recent checks"):
            gr.Markdown("#### Checks in this session")
            history_table = gr.Dataframe(
                headers=["Time", "File", "Result", "Top score", "Length"],
                datatype=["str", "str", "str", "str", "str"],
                label="Session history (cleared when the session ends)",
                interactive=False,
                wrap=True,
            )
            clear_btn = gr.Button("Clear history")
            clear_btn.click(
                fn=clear_history,
                outputs=[history_table, history_state],
                api_name=False,
            )

        with gr.Tab("Citizen safety"):
            gr.Markdown("""
            ## Verify before you trust a voice

            AI-generated voices can be misused to impersonate officials,
            employees, relatives or other trusted people.

            **If a voice message asks you to transfer money or take urgent action:**

            - Verify the request using an independently obtained official phone number.
            - Do not rely on caller ID or a familiar-sounding voice alone.
            - Preserve the original recording and message context if you suspect fraud.
            - Report suspected bribery or fraud through the appropriate official channel.
            - Avoid publicly accusing a person based only on an AI screening result.

            Audito is an audio-screening aid. It does not detect corruption,
            identify speakers, authenticate the source of a recording or provide
            legal/forensic proof.
            """)

        with gr.Tab("About Audito"):
            gr.Markdown(f"""
            ## About this project

            **Audito** is a prototype for AI-assisted voice deepfake screening.
            It uses a pretrained audio-classification model to analyze uploaded
            recordings and display the model's returned class scores.

            **Technology:** Python · PyTorch · Hugging Face Transformers · Gradio

            **Model:** `{MODEL_ID}`

            **Important limitations:** Performance can vary across languages,
            microphones, codecs, recording conditions and voice-generation systems.
            Scores are model outputs and are not necessarily calibrated probabilities.
            An AI screening result cannot establish identity, intent, corruption,
            or whether a recording is genuine.

            **Built by Priyam Kumar**  
            [LinkedIn]({LINKEDIN_URL}) · [GitHub]({GITHUB_URL})
            """)

    analyze_button.click(
        fn=analyze,
        inputs=[audio_input, history_state],
        outputs=[
            report_display,
            scores_table,
            history_table,
            history_state,
            report_file,
        ],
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
