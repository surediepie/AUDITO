
# 🎙️ Audito: Audit the Audio 

**Audito** is an AI voice-deepfake screening tool built for citizen safety and anti-corruption use cases.
AI-generated voices can be used to impersonate government officials, demand illegal payments and pressure
citizens. Audito lets anyone check a suspicious voice message in seconds, and gives them a file fingerprint
and a report they can keep.

> **Audito is a screening aid, not legal or forensic proof.** Scores are model outputs, not calibrated
> probabilities. Audito cannot identify a speaker, authenticate where a recording came from, or prove fraud or corruption.

---

## ✨ Features

| Feature | What it does |
|---|---|
| **Upload or microphone input** | Check a recording (WAV, MP3, M4A, OGG and more) or record live in the browser. |
| **Windowed deepfake detection** | Scores overlapping 5-second windows across the whole clip, so one odd moment does not decide the result. |
| **Clear three-way verdict** | *Likely AI-generated*, *Likely genuine* or *Inconclusive*, with a score meter and per-window bars. |
| **Waveform and spectrogram** | A visual breakdown of the audio, plus the model score over time. |
| **SHA-256 file fingerprint** | Lets you check later whether the analysed file has changed. |
| **Downloadable PDF report** | Verdict, score, file details, hash, window scores, indicators and a disclaimer. |
| **Signal indicators and reliability notes** | Spectral cutoff, digital silence and pitch steadiness, plus warnings for short, noisy, clipped, phone-quality or compressed audio. These never inflate the model score. |
| **Session history** | Review earlier results and delete them (and their reports) with one click. |
| **Citizen safety guidance** | Practical advice for voice impersonation, bribery requests and fraudulent calls. |
| **MP3 to WAV tool** | A small built-in converter. |

---

## 🧠 How it works

```
Upload / microphone
        │
        ▼
SHA-256 fingerprint of the original file
        │
        ▼
FFmpeg decode ──► native audio (for spectrum checks)
        └──────► 16 kHz mono (for the model)
        │
        ▼
Overlapping 5 s windows ──► pretrained wav2vec2 deepfake classifier
        │
        ├──► Signal indicators + reliability notes (informational only)
        ▼
Verdict from the average model score and window agreement
        │
        ▼
Result card · waveform + spectrogram · technical details · PDF report
```

**Decision rules** (thresholds can be changed, see Configuration):

- **Likely AI-generated:** average model score of 75% or more, and most windows score above 50%.
- **Likely genuine:** average model score of 25% or less, and few windows score above 50%.
- **Inconclusive:** everything in between, or a low score together with several raised signal indicators.

The signal indicators are shown for context only. They never change the model score.

---

## 🧰 Tech stack

| Area | Technology |
|---|---|
| Language | Python 3 |
| Web interface | [Gradio](https://www.gradio.app/) with custom CSS (dark theme) |
| Detection model | A pretrained **wav2vec2** audio classifier from Hugging Face (`garystafford/wav2vec2-deepfake-voice-detector`) |
| Model runtime | [Hugging Face Transformers](https://huggingface.co/docs/transformers) + [PyTorch](https://pytorch.org/) (CPU) |
| Audio decoding | FFmpeg via `imageio-ffmpeg`, `soundfile` |
| Signal analysis | NumPy (spectrum, silence and autocorrelation pitch checks) |
| Charts | Matplotlib (waveform, spectrogram, per-window scores) |
| Reports | ReportLab (PDF), with a plain-text fallback |
| File integrity | `hashlib` (SHA-256) |
| Hosting | Hugging Face Spaces (CPU) |

---

## 🚀 Run it locally

**Requirements:** Python 3.10 or newer.

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows (PowerShell: .\venv\Scripts\Activate.ps1)
# source venv/bin/activate     # macOS / Linux

# 2. Install dependencies
pip install gradio
pip install -r requirements.txt

# 3. Start the app
python app.py
```

Then open `http://127.0.0.1:7860`. The first start downloads the model, so it takes a little longer.

### Test the model on your own clips

```bash
python test_model.py clip1.wav my_voice.m4a tts_voice.mp3
```

This prints the model's raw class scores for the whole clip and for each window. It is the quickest way to check that the
detector behaves sensibly on real and fake recordings before you rely on it.

---

## ⚙️ Configuration

All settings are optional environment variables.

| Variable | Default | Purpose |
|---|---|---|
| `AUDITO_MODEL_ID` | `garystafford/wav2vec2-deepfake-voice-detector` | Hugging Face model to use |
| `AUDITO_EXTRA_MODELS` | *(empty)* | Comma-separated extra models whose scores are averaged in |
| `AUDITO_T_FAKE` | `0.75` | Average score at or above which a clip can be flagged as AI-generated |
| `AUDITO_T_REAL` | `0.25` | Average score at or below which a clip can be called likely genuine |
| `AUDITO_MAX_SECONDS` | `30` | Longest recording accepted |
| `AUDITO_MIN_SECONDS` | `1.0` | Shortest recording accepted |
| `AUDITO_MAX_BYTES` | `15728640` | Largest file accepted (15 MB) |
| `AUDITO_WINDOW_SEC` | `5.0` | Length of each analysis window |
| `AUDITO_HELP_RESOURCES` | generic text | Local reporting channels shown on the Citizen safety tab |
| `PORT` | `7860` | Server port |

> Averaging several models only helps when they agree on what a fake looks like. Test any extra model with `test_model.py` first.

---

## ☁️ Deploy on Hugging Face Spaces

1. Create a new **Gradio** Space (CPU basic, public).
2. Set `sdk_version` in the header of this file to the Gradio version you tested with (`pip show gradio`).
3. Upload `app.py`, `requirements.txt` and `README.md`. Do not upload your virtual environment or audio samples.
4. Wait for the build to finish, then test the live link with a real and a fake clip.

Free Spaces go to sleep when idle, so open the link a few minutes before a demo.

---

## 📁 Project structure

```
.
├── app.py              # Gradio app, detection pipeline, charts and report builder
├── test_model.py       # Command-line check of the model on your own audio files
├── requirements.txt    # Python dependencies
├── README.md           # This file (also the Hugging Face Space configuration)
└── .gitignore
```

---

## 🔒 Privacy

- Audito does not store your recordings. Files are processed in temporary storage and cleaned up automatically.
- Only a short summary and the report for each check are kept for the current session. You can delete them from the **Recent checks** tab.
- The SHA-256 value shows whether a file changed after analysis. It does not show that the recording is genuine.

---

## ⚠️ Limitations

- Detectors are tied to the voice generators they were trained on. New or unfamiliar generators, other languages, phone-call audio,
  heavy compression and background noise can all produce wrong results in either direction.
- A *Likely genuine* result does not prove a recording is authentic. A *Likely AI-generated* result does not prove wrongdoing.
- Audio at 16 kHz or lower does not allow high-frequency checks.
- Do not use Audito alone to make high-impact decisions about a person or a recording.

---

## 🛡️ If you receive a suspicious voice message

- Verify the request through an official phone number or website you found yourself.
- Never transfer money based only on a voice message or call.
- Keep the original recording, the sender's number and the message context.
- Report suspected fraud or bribery through the appropriate official channel.
- Avoid publicly accusing anyone based only on an AI screening result.

---

## 🗺️ Roadmap

- Combine more than one detector, after testing each on diverse real and fake clips
- Language-specific testing, including Indian languages
- Batch checking of several recordings
- Optional report translation

---

## 👤 Author

**Priyam Kumar**
[LinkedIn](https://www.linkedin.com/in/priyam-kumar-7b674b2b4/) · [GitHub](https://github.com/surediepie)
