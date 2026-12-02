# FlytBase Drone Security Analyst Agent — Technical Report

**Project Repository:** `flytbase-drone-security-agent`  
**Demo Video & Artifacts (Google Drive — View Access):** [https://drive.google.com/drive/folders/1ongO32WjU0YYd_O5NOzd61tuzcx6tKuo?usp=sharing](https://drive.google.com/drive/folders/1ongO32WjU0YYd_O5NOzd61tuzcx6tKuo?usp=sharing)  
**Date:** December 3, 2026

---

## 1. Executive Summary & Problem Approach

Autonomous perimeter patrol drones capture continuous, high-resolution video streams over large properties, yet raw footage alone creates severe operator fatigue: security teams cannot review hours of low-activity patrol video to spot brief intrusions, loitering individuals, or repeat vehicle appearances. The **FlytBase Drone Security Analyst Agent** prototype addresses this by transforming raw drone patrol `.mp4` streams and synchronized telemetry into structured security intelligence, real-time stateful alerts, executive summaries, and natural-language post-patrol Q&A.

### Property-Owner & Operator Value
- **Immediate Triage Instead of Manual Scrubbing:** Motion-gated keyframe selection filters static frames and prioritizes the highest-motion moments inside any operator-selected `[start_sec, end_sec]` window.
- **Zero-Spam Stateful Security Alerts:** Rather than firing noisy per-frame detections, a LangGraph temporal rule engine tracks entities across frames and enforces cooldowns (`alert_cooldown_sec`) while escalating after-hours (`22:00–05:59`) loitering to `HIGH` severity.
- **Offline-Capable & Cloud-Flexible Inference:** Supports cached benchmark replay (`cached_bakeoff`), cloud VLM (`gemini-2.5-flash`), and 100% local privacy-preserving VLM + Q&A inference via Ollama (`qwen2.5vl:7b` + `qwen2.5:7b` / `qwen2.5:7b-instruct`).
- **Searchable Patrol Memory:** Every analyzed frame is embedded and indexed in Qdrant (`FrameIndexStore`) with zone and object metadata, enabling instant natural-language Q&A over patrol history alongside a 1-sentence executive summary.

### End-to-End Architecture & Dataflow

1. **Video & Telemetry Ingestion (`scripts/stitch_clip.py`, `src/vision/extractor.py`):** Loads either `data/sample_patrol.mp4` (`3840x2160`, `15.00 FPS`, `30.00s`) or any user-uploaded `.mp4` in Streamlit, computes clip metadata via `get_video_info`, and aligns per-second telemetry across `Main Gate`, `Perimeter North`, and `Garage` (`sync_telemetry_for_duration`).
2. **Motion-Gated Keyframe Extraction (`extract_keyframes`):** Scans the full `[start_sec, end_sec]` window at `1.0 FPS`, computes Gaussian-blurred frame-difference `motion_score_pct`, retains top `max_keyframes` candidates above `motion_threshold_pct` (skipping static frame `0` by default), and sorts results chronologically.
3. **Security-Focused VLM Scene Analysis (`src/vision/vlm_client.py`):** Sends each keyframe and telemetry context to `gemini-2.5-flash` or local `qwen2.5vl:7b`, enforcing structured JSON output (`objects`, `activity`, `caption`, `confidence`) and stripping non-security environmental filler.
4. **Stateful Temporal Reasoning (`src/agent/graph.py`, `src/agent/state.py`):** A two-node compiled LangGraph workflow (`update_context` → `evaluate_rules`) canonicalizes entity labels, updates `consecutive_frames` and `sighting_count` in `entity_tracker`, evaluates `LOITERING` and `REPEAT_VEHICLE` rules, and suppresses duplicates via `last_alert_times`.
5. **Vector Indexing & Local LLM Synthesis (`src/indexing/vector_store.py`, `src/agent/summarizer.py`):** Indexes analyzed events in Qdrant (`:memory:`), produces a 1-sentence executive summary (`generate_one_sentence_summary`), and answers operator questions (`answer_followup_question`) via Qdrant hybrid search + local Ollama LLM synthesis (with deterministic markdown fallback).
6. **Interactive Operations Dashboard (`app.py`):** Provides sidebar controls, `.mp4` upload (`st.file_uploader`), `[start_sec, end_sec]` windowing, full video playback (`st.video`), individual keyframe inspection with `motion_score_pct`, formatted **Analyzed Keyframes Overview** and **Tracked Entities** tables, **Security Alerts**, and **Follow-Up Q&A**.

```mermaid
flowchart LR
    IN["Patrol MP4 + Telemetry JSON\n(sample_patrol.mp4 / Uploaded MP4)"] --> EX["Motion-Gated Extractor\n[start_sec, end_sec] · Top-K Motion\n(src/vision/extractor.py)"]
    EX --> VLM["Security-Focused VLM Client\nGemini 2.5 Flash / Ollama qwen2.5vl:7b\n(src/vision/vlm_client.py)"]
    VLM -->|"Canonical Security Entities"| LG["LangGraph Rule Engine\nupdate_context -> evaluate_rules\n(src/agent/graph.py)"]
    LG -->|"Alerts + Tracked Entities"| UI["Streamlit Dashboard\nFull Video · Frame Inspector · Tables\n(app.py)"]
    VLM -->|"Captions + Metadata"| QD["Qdrant FrameIndexStore\n128-d Vector + Zone/Object Filter\n(src/indexing/vector_store.py)"]
    LG --> SUM["Summarizer & Follow-Up Q&A\nLocal Ollama qwen2.5:7b + Fallback\n(src/agent/summarizer.py)"]
    QD --> SUM
    SUM --> UI
```

---

## 2. Assumptions Made

### Dataset & Telemetry Synchronization
- **Aerial Sequence Stitching (`scripts/stitch_clip.py`):** Real VisDrone aerial frames (`raw_clips/uav0000268_05773_v`, 978 frames at `3840x2160`) were stitched into a browser- and Streamlit-compatible H.264 clip (`data/sample_patrol.mp4`, first `450` frames at `15.00 FPS`, `30.00 s`, `170.56 MB`) using `ffmpeg` (`-c:v libx264 -pix_fmt yuv420p -crf 23 -movflags +faststart`, with automatic fallback to `imageio_ffmpeg` when `ffmpeg` is not on `PATH`).
- **Synthetic Multi-Zone Midnight Telemetry (`data/telemetry.json`):** Because public aerial datasets omit drone flight telemetry, `stitch_clip.py` generates 30 synchronized per-second telemetry records starting at `00:01:00` (after-hours window) and cycling through `Main Gate` (`0–9s`), `Perimeter North` (`10–19s`), and `Garage` (`20–29s`) with smooth `altitude_m` (`~27.5–32.5 m`), draining `battery_pct` (`88.0%` downward), and `status: "PATROLLING"`.
- **Arbitrary `.mp4` Upload Fallback (`app.py`, `src/vision/extractor.py`):** When a user uploads a custom `.mp4` (persisted to `data/uploaded_patrol.mp4`), local **Video Path** and **Telemetry Path** inputs are disabled in the UI and `sync_telemetry_for_duration` automatically generates matching per-second telemetry (`data/uploaded_telemetry.json`) covering `[0, ceil(duration_sec))`.

### VLM Selection & Hybrid Cloud/Local Design
- **Why VLMs Over Lightweight Captioners (BLIP / CLIP):** Lightweight encoders such as CLIP or BLIP-1 produce generic global captions or fixed-label scores that miss fine-grained security context—such as distinguishing a stationary sedan from a moving minivan, reading partial license plates, or describing clothing and package-carrying behavior.
- **Hybrid `gemini-2.5-flash` + Ollama `qwen2.5vl:7b` Architecture:**
  - **`gemini-2.5-flash`** (`google-genai`, `HttpOptions(api_version="v1beta")`, `response_mime_type="application/json"`, `temperature=0.1`) serves as the high-detail cloud baseline capable of fine object/plate recognition on 4K frames.
  - **`qwen2.5vl:7b`** via local Ollama (`/api/chat`, `num_ctx: 8192`, `format: "json"`, `temperature: 0.1`, max edge downscaled to `1280px`) enables 100% offline, zero-API-cost operation suitable for air-gapped or privacy-sensitive deployments.

### Security-Focused Entity Filtering
- Early benchmark outputs from general prompts included heavy non-security clutter (`"extensive green trees and bushes"`, `"multiple street lights"`, `"road markings"`, `"overcast sky"`, `"metal fences"`), inflating `Tracked Entities` to 45+ spurious entries in `cached_bakeoff` runs.
- `SYSTEM_PROMPT`, `user_prompt`, and `_is_filler_object` in `src/vision/vlm_client.py` explicitly instruct both VLMs to ignore scenery/weather/infrastructure unless directly involved in a security event, and deterministically filter residual filler labels using word-boundary entity protection (`_SECURITY_ENTITY_RE`, ensuring `"bus"` never whitelists `"bushes"`).

---

## 3. Justification of Tools & Configurations

| Component | Tool / Configuration | Engineering Justification |
| :--- | :--- | :--- |
| **Motion Gating & Windowing** (`src/vision/extractor.py`) | OpenCV `absdiff` + `GaussianBlur((5,5))` + `threshold(25)`, `sample_fps=1.0`, default `motion_threshold_pct=1.5%`, `include_first_frame=False`, `[start_sec, end_sec]` | Eliminates redundant static frames before expensive VLM inference; scanning the entire `[start_sec, end_sec]` window and keeping top-K frames via a bounded min-heap prevents wasting the entire budget on the first 5–6 seconds of a clip. |
| **VLM Client** (`src/vision/vlm_client.py`) | `gemini-2.5-flash` (`v1beta`, `429` exponential backoff `15s/30s`) & Ollama `qwen2.5vl:7b` (`1280px` resize, `num_ctx=8192`, `format="json"`, `timeout=180s`) | Downscaling 4K frames to `1280px` cuts Ollama prompt tokens from `4,251` (which crashed `4096`-token defaults with HTTP 400) to `~1,367` tokens and speeds inference from `~60–85s` down to `~5–27s` per frame; `format="json"` eliminates markdown/prose parse failures. |
| **Stateful Agent** (`src/agent/graph.py`) | LangGraph `StateGraph(AgentState)` (`update_context` → `evaluate_rules`), `loitering_frame_threshold=3`, `repeat_entry_threshold=2`, `alert_cooldown_sec=60`, `gap_sec <= 5` consecutive window, `gap_sec > 8` repeat-visit window | Converts noisy per-frame captions into temporal security state; canonicalizing `_PERSON_RE` phrases to `"person"` ensures varied VLM wording across frames accumulates `consecutive_frames`, while `(rule, entity_key, zone)` cooldowns prevent alert flooding. |
| **Indexing & Q&A** (`src/indexing/vector_store.py`, `src/agent/summarizer.py`) | Qdrant `:memory:` (`Distance.COSINE`, `128-d` deterministic n-gram hash vectors + `zone`/`object_keyword` filters) + local Ollama `qwen2.5:7b` (`qwen2.5:7b-instruct` auto-resolution) | Zero-download, deterministic embedding avoids heavyweight local embedding model startup while supporting semantic + metadata filtering; local LLM synthesis converts retrieved frames into concise answers with fallback markdown bullets if Ollama is offline. |
| **Dashboard & QA** (`app.py`, `tests/`) | Streamlit `1.67.0` inside isolated `.venv` + `pytest` (`tests/test_agent.py`, `tests/test_scalability.py`) | Delivers `.mp4` upload, `st.video` full playback, individual keyframe inspection with `motion_score_pct`, `column_config`-formatted tables, and fast CI-ready behavioral + 100-frame scalability verification. |

---

## 4. Experimental Results, Concrete Examples & Demo Video Reference

**Narrated Demo Video & Artifacts (Google Drive — View Access):**  
[https://drive.google.com/drive/folders/1ongO32WjU0YYd_O5NOzd61tuzcx6tKuo?usp=sharing](https://drive.google.com/drive/folders/1ongO32WjU0YYd_O5NOzd61tuzcx6tKuo?usp=sharing)

### VLM Bake-Off Results (`docs/vlm_bakeoff_results.json`)
Running `scripts/vlm_bakeoff.py` on 8 motion-gated keyframes (`t=0s` to `t=7s`, `00:01:00`–`00:01:07`, `Main Gate`, altitude `30.0m–32.5m`) from `data/sample_patrol.mp4` produced the following side-by-side results:

| Time (`t`) | Motion (%) | Ollama `qwen2.5vl:7b` (ms) | Gemini `gemini-2.5-flash` (ms) | Ollama Caption (Excerpt) | Gemini Caption (Excerpt) |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `00:01:00` (`0s`) | `100.00%` | `4709.8` | `8572.3` | Road with directional markings, no visible vehicles/people | Multi-lane road with two cars (`white sedan`, `silver sedan`), elevated bridge |
| `00:01:01` (`1s`) | `25.82%` | `19776.6` | `7218.7` | Silver car drives on multi-lane road under bridge | Silver sedan stationary in left lane; silver minivan moving (`AN EL859`) |
| `00:01:02` (`2s`) | `21.82%` | `22606.2` | `7283.1` | Silver car and white car driving on road | Silver minivan driving and silver car stationary near Main Gate |
| `00:01:03` (`3s`) | `17.22%` | `22236.0` | `7000.9` | White car driving on road | Multi-lane road with three vehicles (`silver sedan`, `white sedan`, `silver minivan`) |
| `00:01:04` (`4s`) | `18.49%` | `23204.4` | `7128.5` | Cars driving on multi-lane road | Three cars on multi-lane road at 32.1m altitude |
| `00:01:05` (`5s`) | `24.40%` | `6259.6` | `7314.4` | Cars moving on road in Main Gate zone | Multi-lane road with `Silver sedan (license plate 沪 Z 6519)`, `White van`, `White sedan` |
| `00:01:06` (`6s`) | `16.11%` | `27128.2` | `6163.2` | Silver car driving with white car further down | Silver sedan, white van, and white car at 32.5m altitude |
| `00:01:07` (`7s`) | `24.32%` | `25597.1` | `55368.2` *(429 retry)* | Cars moving on road in Main Gate zone | Silver sedan (`Citroen C4`, plate `沪G 28530`) and white van |

- **Latency Summary:**
  - **`gemini-2.5-flash`:** `7,240.2 ms` mean latency across the 7 unthrottled frames (`6,163.2–8,572.3 ms`); `13,256.2 ms` mean across all 8 frames including the HTTP `429` retry/backoff on `t=7s` (`55,368.2 ms`).
  - **`qwen2.5vl:7b` (Ollama local, `1280px`):** `18,939.7 ms` mean latency across all 8 frames (`4,709.8–27,128.2 ms`) with 100% JSON completion after resolving the `4,096`-token context error.
- **Perceptual Observations:**
  - At `30–32.5 m` aerial altitude, `gemini-2.5-flash` detected smaller/distant vehicles earlier (`t=0s`) and attempted fine-grained OCR (`AN EL859` at `t=1s`, `沪 Z 6519` at `t=5s`, `沪G 28530` at `t=7s`), illustrating real-world plate OCR variance across motion frames and confirming why downstream tracking (`_normalize_entity`) strips parenthetical plate text before entity matching.
  - Local `qwen2.5vl:7b` reliably tracked foreground moving vehicles (`t=1s–7s`) and, when tested on a surveillance clip with a person approaching a gate (`t=5s–9s`), identified human actions (`man wearing sunglasses...`, `man bending over...`, `man carrying a package`, `man carrying a box`, `person wearing dark clothing walking`).

### Concrete Agent Alert, Summary & Q&A Outputs
- **`LOITERING` + Cooldown Suppression (`tests/test_agent.py` & Ollama Surveillance Validation):**
  - Feeding 4 consecutive `"person"` frames (`00:01:00`–`00:01:03` at `Main Gate`) emits **1** alert on frame `2` (`severity: "HIGH"`, `rule: "LOITERING"`) and suppresses frame `3` under the `60s` cooldown.
  - Replaying the 5 real Ollama detections (`t=5s..9s` at `Main Gate`) increments `entity_tracker["person"]["consecutive_frames"]` to `5` and emits:  
    `[HIGH] LOITERING @ 00:01:07 (Main Gate): Person loitering at Main Gate (3 consecutive observations during after-hours window) at 00:01:07.`
- **`REPEAT_VEHICLE` (`tests/test_agent.py`):**
  - Observing `"blue Ford F150"` at `t=1s` (`Main Gate`) and `t=16s` (`Garage`, `gap_sec = 15 > 8` and zone change) increments `sighting_count` to `2` and emits **1** `REPEAT_VEHICLE` alert.
- **1-Sentence Executive Patrol Summary (`generate_one_sentence_summary`):**
  - Example output on the 5-frame surveillance replay:  
    `"Between 00:01:05 and 00:01:09 across Main Gate, the drone analyzed 5 keyframes—observing vehicle activity in 0 frame(s) and person activity in 5 frame(s)—triggering 1 security alert(s) (LOITERING)."`
- **Follow-Up Q&A (`answer_followup_question`):**
  - Query: `"What vehicles were seen at Main Gate?"` → Synthesized via `ollama:qwen2.5:7b-instruct`: `"- A silver sedan was seen at Main Gate at 00:01:05."` (or clean structured markdown bullets when `synthesis_source == "fallback"`).

### Automated Test & Scalability Suite (`python -m pytest -s`)
Running `.venv/bin/python -m pytest -s` passes **3 / 3** tests:
- `tests/test_agent.py::test_loitering_alert_and_cooldown_suppression` — **PASSED**
- `tests/test_agent.py::test_repeat_vehicle_sighting_and_hybrid_search` — **PASSED**
- `tests/test_scalability.py::test_100_frame_agent_and_indexing_throughput` — **PASSED**:
  - `100-frame stress test -> total=0.056s, throughput=1776.5 frames/s, p95_agent_latency=0.42ms` (well under the `< 250.0 ms` threshold).

---

## 5. Future Work (Without Time Constraints)

1. **Tiered Edge / Dock / Cloud Pipeline:** Run lightweight onboard or dock-side detection and multi-object tracking (e.g., **YOLOv8/YOLO11 + ByteTrack** + Re-ID embeddings) at full frame rate (`15–30 FPS`), escalating only cropped regions of interest or anomalous tracks to cloud/ground VLMs (`gemini-2.5-flash` / `qwen2.5vl`) for semantic reasoning.
2. **Native Multi-Frame Temporal VLM Reasoning:** Pass short 3–5 frame sequences or optical-flow composites into video-capable VLMs so direction of travel, dwell duration, and handoff/loitering intent are inferred natively rather than reconstructed across isolated single-frame captions.
3. **Persistent Vector & Relational Storage:** Replace in-memory Qdrant (`:memory:`) with persistent on-disk/clustered Qdrant + PostgreSQL/TimescaleDB to retain multi-week patrol history, cross-flight entity re-identification, and auditable alert trails.
4. **Live MAVLink / FlytBase Cloud Integration:** Subscribe to live drone telemetry streams (RTMP/WebRTC video + MAVLink GPS/gimbal yaw/pitch) and push `HIGH`-severity alerts to FlytBase Cloud webhooks, Slack, or PagerDuty with annotated frame snapshots.
5. **Automated Evaluation & Red-Team Benchmark Suite:** Build an annotated ground-truth patrol dataset covering nighttime IR, occlusion, and multi-person/multi-vehicle handoffs to score precision/recall, false-alert rate, and VLM prompt regressions in CI.

---

## 6. AI Tools Usage & Workflow Impact

### Antigravity (`agy`) & AI Coding Assistance
- **Accelerated Prototyping & Refactoring:** Used Antigravity (`agy`) to scaffold project modules (`scripts/stitch_clip.py`, `src/vision/`, `src/agent/`, `src/indexing/`, `app.py`), implement Streamlit UI enhancements (`.mp4` upload, `[start_sec, end_sec]` controls, `st.video` + frame-by-frame inspector, `column_config` tables), and generate `tests/` + `docs/`.
- **Where Manual Engineering & Debugging Were Essential:**
  - **Virtual Environment Isolation (`cv2`):** Resolved global vs. `.venv` interpreter mismatches so `opencv-python`, `langgraph`, `qdrant-client`, and `streamlit` execute consistently under `.venv`.
  - **Gemini `v1beta` & `429` Rate-Limit Handling:** Configured `google-genai` with `HttpOptions(api_version="v1beta")`, structured `response_mime_type="application/json"`, and `15s/30s` exponential backoff on `429` quota errors.
  - **Ollama Context Overflow (`4251 > 4096` tokens) & Performance:** Diagnosed why unresized 4K (`3840x2160`) frames triggered HTTP `400 exceed_context_size_error` in `qwen2.5vl:7b`; resolved by resizing frames to `1280px` max edge, setting `num_ctx: 8192`, enabling `"format": "json"`, and hardening `_parse_vlm_json`.
  - **Full-Window Motion Selection & Entity Canonicalization:** Fixed early loop exit in `extract_keyframes` so all `[start_sec, end_sec]` frames are evaluated, and canonicalized person/vehicle descriptions in `src/agent/graph.py` so varied VLM phrasing still triggers `LOITERING` alerts reliably.
  - **Git & Secret Hygiene:** Kept `.env`, `.venv/`, local caches, and `>100 MB` media files (`raw_clips/`, `data/sample_patrol.mp4`) excluded via `.gitignore`.

### Multimodal & Local Models (`gemini-2.5-flash` & Ollama)
- **`gemini-2.5-flash`** provided rich aerial scene understanding and baseline benchmarks (`docs/vlm_bakeoff_results.json`), while **`qwen2.5vl:7b`** and **`qwen2.5:7b` / `qwen2.5:7b-instruct`** delivered offline vision captioning and grounded Q&A synthesis.
- Custom prompt engineering and regex-based post-filtering (`_is_filler_object`) were required to suppress environmental scenery noise and keep downstream LangGraph tracking focused strictly on security-relevant entities.
