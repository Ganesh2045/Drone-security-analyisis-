# FlytBase Drone Security Analyst Agent

An end-to-end prototype for autonomous drone patrol video analysis combining motion-gated keyframe extraction, synchronized telemetry, Vision-Language Model (VLM) scene understanding (local **Ollama** or **Gemini**), a stateful **LangGraph** security rule engine, **Qdrant** hybrid frame indexing, local-LLM follow-up Q&A synthesis, and an interactive **Streamlit** operations dashboard.

---

## 1. Project Overview & Architecture Summary

### Key Capabilities
- **Motion-Gated Keyframe Extraction & Telemetry Sync** (`src/vision/extractor.py`):
  - Scans a user-selected `[start_sec, end_sec]` time window at `1.0 FPS`, computes frame-to-frame motion percentages, filters by `motion_threshold_pct`, selects the top `max_keyframes` highest-motion frames across the full window (sorted chronologically), and synchronizes per-second telemetry (`clock_time`, `zone`, `altitude_m`, `battery_pct`, `status`)—synthesizing missing seconds automatically for uploaded clips.
- **Security-Focused VLM Analysis** (`src/vision/vlm_client.py`):
  - Unified wrapper supporting **Ollama** (`qwen2.5vl:7b`) and **Google Gemini** (`gemini-2.5-flash`).
  - Explicitly instructs models to focus on security-relevant entities (people/pedestrians, vehicles with color/type/make/plate, unattended bags/packages, entry/exit/loitering actions) while ignoring non-security scenery filler (greenery, trees, bushes, weather/sky, road markings, fences, streetlights), backed by a deterministic post-filter in `_parse_vlm_json`.
- **LangGraph Stateful Temporal Rule Engine** (`src/agent/graph.py`, `src/agent/state.py`):
  - Canonicalizes varying VLM object descriptions (e.g., `"man bending over..."` → `"person"`, `"silver car on the right..."` → `"silver car"`) into stable entity keys.
  - Tracks `sighting_count`, `consecutive_frames`, `first_seen_sec`, and `last_seen_sec` per entity across frames.
  - Evaluates temporal security rules with per-entity/per-zone alert cooldowns:
    - **LOITERING**: Triggers when a person is observed across `>= loitering_frame_threshold` consecutive frames (escalated to `HIGH` during after-hours `22:00–05:59`).
    - **REPEAT_VEHICLE**: Triggers when a vehicle reappears after a gap (`> 8s`) or across zones (`>= repeat_entry_threshold`).
- **Qdrant Vector + Metadata Frame Indexing & Local LLM Q&A** (`src/indexing/vector_store.py`, `src/agent/summarizer.py`):
  - Indexes analyzed keyframes in Qdrant (`:memory:`) with zone metadata and object text for hybrid semantic + metadata retrieval.
  - Generates a 1-sentence executive patrol summary (`generate_one_sentence_summary`) and synthesizes grounded follow-up Q&A answers via local Ollama (`qwen2.5:7b` / `qwen2.5:7b-instruct`) with a structured markdown fallback if Ollama is offline.
- **Interactive Streamlit Dashboard** (`app.py`):
  - Supports uploading any `.mp4` via `st.file_uploader("Upload Patrol MP4")` (disabling local path inputs while active) or selecting a local clip path, choosing `[start_sec, end_sec]`, watching the full patrol video (`st.video`), stepping through individual analyzed frames with `motion_score_pct`, inspecting formatted **Analyzed Keyframes** and **Tracked Entities** tables, and querying indexed frames via Q&A.

### Architecture Diagram

```mermaid
flowchart LR
    V["Patrol MP4 + Telemetry JSON"] --> EX["Motion-Gated Extractor\n[start_sec, end_sec]\n(src/vision/extractor.py)"]
    EX -->|"Top-K Motion Keyframes"| VLM["VLM Client\nOllama (qwen2.5vl:7b) / Gemini / Cached\n(src/vision/vlm_client.py)"]
    VLM -->|"Security Entities & Captions"| LG["LangGraph Rule Engine\nLoitering · Repeat Vehicle · Cooldowns\n(src/agent/graph.py)"]
    LG -->|"Events & Alerts"| UI["Streamlit Dashboard\nFull Video · Frame Inspector · Tables\n(app.py)"]
    VLM -->|"Indexed Frames"| QD["Qdrant Vector Store\nSemantic + Metadata Filter\n(src/indexing/vector_store.py)"]
    LG --> SUM["1-Sentence Summary & Follow-Up Q&A\nLocal Ollama LLM + Fallback\n(src/agent/summarizer.py)"]
    QD --> SUM
    SUM --> UI
```

### Folder Structure

```text
flytbase-drone-security-agent/
├── app.py                        # Streamlit security analyst dashboard
├── requirements.txt              # Pinned Python dependencies
├── .env.example                  # Environment variable template
├── .gitignore                    # Excludes .env, .venv, caches, and >100MB media
├── data/
│   └── telemetry.json            # Sample per-second midnight patrol telemetry
├── docs/
│   ├── TESTING.md                # Comprehensive testing, alert & scalability guide
│   └── vlm_bakeoff_results.json  # Cached Ollama vs. Gemini benchmark output
├── scripts/
│   ├── stitch_clip.py            # Stitches raw image frames -> MP4 + telemetry.json
│   └── vlm_bakeoff.py            # Side-by-side Ollama vs. Gemini keyframe benchmark
├── src/
│   ├── agent/
│   │   ├── graph.py              # LangGraph stateful entity tracker & alert rules
│   │   ├── state.py              # AgentState, EntityRecord, AlertEvent TypedDicts
│   │   └── summarizer.py         # Executive summary & Ollama-synthesized Q&A
│   ├── indexing/
│   │   └── vector_store.py       # Qdrant in-memory frame index & hybrid search
│   └── vision/
│       ├── extractor.py          # Video metadata, [start_sec, end_sec] motion gating
│       └── vlm_client.py         # Unified Ollama / Gemini VLM client & JSON filter
└── tests/
    ├── test_agent.py             # Loitering, cooldown, repeat vehicle & Q&A tests
    └── test_scalability.py       # 100-frame agent & Qdrant throughput test
```

---

## 2. System & Model Prerequisites

Ensure the following tools are installed on your machine:

1. **Python 3.10+** (`python3 --version`)
2. **FFmpeg** (`ffmpeg -version`, optional for `app.py`, required if regenerating `data/sample_patrol.mp4` via `scripts/stitch_clip.py` without `imageio-ffmpeg`)
3. **Ollama** ([ollama.com](https://ollama.com))

Start Ollama and pull the required local vision and text models:

```bash
# Start the Ollama background server (if the Ollama desktop app is not already running)
ollama serve
```

In a new terminal tab, pull both models:

```bash
# Local Vision-Language Model for frame analysis
ollama pull qwen2.5vl:7b

# Local LLM for Follow-Up Q&A synthesis
ollama pull qwen2.5:7b
```

> **Note:** If you already have a variant such as `qwen2.5:7b-instruct` pulled locally, `src/agent/summarizer.py` automatically resolves `qwen2.5:7b` to the matching local text model via `/api/tags`, and falls back to a clean structured summary if Ollama is offline.

---

## 3. Environment Setup & Dependencies

Clone or enter the repository directory, create a virtual environment, install dependencies, and configure `.env`:

```bash
cd flytbase-drone-security-agent

# 1. Create and activate the virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install Python dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Create .env from template
cp .env.example .env
```

Edit `.env` and add your own Gemini API key if you plan to run **Gemini** mode or `scripts/vlm_bakeoff.py`:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_VLM_MODEL=qwen2.5vl:7b
OLLAMA_QA_MODEL=qwen2.5:7b
```

Export variables into your shell session before running CLI scripts or Streamlit:

```bash
set -a
source .env
set +a
```

> **Mode Notes:**
> - **`cached_bakeoff`** (default in UI): Runs immediately using `docs/vlm_bakeoff_results.json`—no API key required.
> - **`ollama`**: Runs 100% locally via `qwen2.5vl:7b` and `qwen2.5:7b`—no Gemini API key required.
> - **`gemini`**: Requires a valid `GEMINI_API_KEY` supplied by the evaluator.
> - **Video Input:** Large media assets (`raw_clips/` and `data/sample_patrol.mp4`, >100 MB) are excluded from Git via `.gitignore`. You can either upload any `.mp4` directly in the Streamlit sidebar (`Upload Patrol MP4`), or place raw frames in `raw_clips/uav0000268_05773_v` and run `python scripts/stitch_clip.py` to generate `data/sample_patrol.mp4` and `data/telemetry.json`.

---

## 4. Exact Commands to Run Everything

With `.venv` activated (`source .venv/bin/activate`):

### Run the QA & 100-Frame Scalability Suite

```bash
python -m pytest -s
```

*(Note: running via `python -m pytest -s` or `PYTHONPATH=. pytest -s` ensures `src` resolves cleanly from the project root.)*

### Run the VLM Bake-Off (Ollama vs. Gemini)

Requires `data/sample_patrol.mp4`, a running Ollama server (`qwen2.5vl:7b`), and `GEMINI_API_KEY` exported:

```bash
python scripts/vlm_bakeoff.py
```

### Launch the Streamlit Dashboard

```bash
python -m streamlit run app.py
```

Then open the URL printed in the terminal (typically `http://localhost:8501`).

---

## 5. Testing & Validation

Full validation details—including test suite coverage, security/emergency alert scenarios (`LOITERING`, `REPEAT_VEHICLE`, after-hours escalation, cooldown suppression), dynamic `.mp4` upload & `[start_sec, end_sec]` edge cases, service resilience, and 100-frame scalability methodology—are documented in **[docs/TESTING.md](docs/TESTING.md)**.

Quick verification commands (with `.venv` activated):

```bash
source .venv/bin/activate
python -m pytest -s
```

- **Observed Baseline (`tests/test_agent.py` + `tests/test_scalability.py`)**: `3 passed` — 100-frame stress test achieved `total=0.061s`, `throughput=1644.7 frames/s`, `p95_agent_latency=0.56ms` (threshold `< 250.0ms`).

---

## 6. AI Tooling & Engineering Notes

- **AI Tooling Used**: Built and iterated with **Antigravity (`agy`)** for rapid prototyping, code refactoring, and automated verification alongside **`gemini-2.5-flash`** (cloud VLM baseline) and local **Ollama** models (`qwen2.5vl:7b` for vision captioning and `qwen2.5:7b` / `qwen2.5:7b-instruct` for Q&A synthesis).
- **Key Debugging & Engineering Fixes**:
  - **Virtual Environment Isolation (`cv2`)**: Verified `opencv-python`, `langgraph`, `qdrant-client`, and `streamlit` run inside `.venv` (`python -m ...`) rather than the global Python interpreter.
  - **Gemini `v1beta` & Rate-Limit Resilience**: Configured `google-genai` with `HttpOptions(api_version="v1beta")`, `response_mime_type="application/json"`, and exponential backoff retries on HTTP `429` responses.
  - **Ollama Context Window, Latency & JSON Mode**: Raw 4K (`3840x2160`) frames expanded to `4,251` prompt tokens and failed Ollama's default `4096` context with HTTP `400 exceed_context_size_error` (or took `60–85s/frame`). Fixed by downscaling oversized frames to max `1280px` before encoding, setting `"num_ctx": 8192`, `"temperature": 0.1`, and `"format": "json"`, and hardening `_parse_vlm_json` against malformed JSON/empty responses.
  - **Full-Window Motion Selection (`[start_sec, end_sec]`)**: Fixed `extract_keyframes` so it scans the entire requested time window instead of breaking on the first `max_keyframes` frames, skips static frame 0 by default (`include_first_frame=False`), selects the top-K highest-motion frames, and displays `motion_score_pct` in the frame inspector.
  - **Canonical Entity Tracking for Loitering Alerts**: Fixed `_normalize_entity` and rule matching in `src/agent/graph.py` so varied VLM person descriptions across consecutive frames (`"man wearing sunglasses..."`, `"man carrying a box"`, `"person wearing dark clothing..."`) collapse to a canonical `"person"` tracking key, triggering `LOITERING` alerts reliably while preserving descriptive labels in the UI.
  - **Secret & Asset Hygiene**: `.env`, `.venv/`, `__pycache__/`, local DB/cache files, and large `.mp4` / raw frame datasets (`>100 MB`) are excluded via `.gitignore` so no API keys or oversized binaries are committed to Git.
